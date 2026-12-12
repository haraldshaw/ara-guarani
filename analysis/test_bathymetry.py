"""Unit, physical-validation, and adversarial tests for bathymetry.py and sonar_plan.py."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, shape

from bathymetry import (
    BathymetryGrid,
    load_gmrt,
    multibeam_coverage_report,
    scan_multibeam_anomalies,
)
from geodesy import build_archival_positions, project_fix, verified_declination_table
from sonar_plan import (
    AUV_EFFECTIVE_SWATH_M,
    _build_local_aeqd_transformers,
    compute_optimal_search_curve,
    design_priority_sonar_boxes,
    detection_probability_grid,
    survey_rate_km2_per_hr,
)


@pytest.fixture(scope="module")
def gmrt_regional() -> BathymetryGrid:
    return load_gmrt("regional")


@pytest.fixture(scope="module")
def gmrt_priority() -> BathymetryGrid:
    return load_gmrt("priority")


@pytest.fixture(scope="module")
def gmrt_wide() -> BathymetryGrid:
    return load_gmrt("wide")


@pytest.fixture(scope="module")
def archival_positions():
    decl_df = verified_declination_table()
    return build_archival_positions(decl_df)


def _synthetic_gaussian_posterior(bathy: BathymetryGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bimodal synthetic posterior on a ~250 m grid over the Cabo Hall–CBS corridor."""
    lats = np.linspace(-55.25, -54.94, 140)
    lons = np.linspace(-65.90, -65.08, 210)
    la2d, lo2d = np.meshgrid(lats, lons, indexing="ij")
    ch_lat, ch_lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0)
    bnp_lat, bnp_lon, _ = project_fix("cabo_buen_suceso", 161.0, 6.5, 0.0)

    def norm_gauss(lat0: float, lon0: float, sig_km: float) -> np.ndarray:
        dy = (la2d - lat0) * 111.32
        dx = (lo2d - lon0) * 111.32 * np.cos(np.deg2rad(lat0))
        g = np.where(~bathy.is_land(la2d, lo2d), np.exp(-0.5 * (dx * dx + dy * dy) / (sig_km**2)), 0.0)
        return g / g.sum()

    prob = 0.65 * norm_gauss(ch_lat, ch_lon, 3.2) + 0.35 * norm_gauss(bnp_lat, bnp_lon, 2.8)
    prob /= prob.sum()
    return lats, lons, prob


# ---------------------------------------------------------------------------
# 1. GMRT Orientation, Loading & Physical Sanity Checks
# ---------------------------------------------------------------------------


def test_gmrt_grids_structure_and_orientation(gmrt_regional, gmrt_priority, gmrt_wide):
    """All cached GMRT grids load cleanly via scipy with strictly ascending coordinates and finite terrain."""
    for grid, expected_res_range in (
        (gmrt_priority, (25.0, 50.0)),
        (gmrt_regional, (200.0, 350.0)),
        (gmrt_wide, (900.0, 1400.0)),
    ):
        assert np.all(np.diff(grid.lats) > 0)
        assert np.all(np.diff(grid.lons) > 0)
        assert grid.z_m.shape == (len(grid.lats), len(grid.lons))
        assert np.all(np.isfinite(grid.z_m))
        assert np.all(np.isfinite(grid.slope_deg))
        assert np.all(np.isfinite(grid.tri_m))
        assert expected_res_range[0] <= grid.dx_m <= expected_res_range[1]
        assert expected_res_range[0] <= grid.dy_m <= expected_res_range[1]

    assert gmrt_priority.multibeam_mask is not None
    assert gmrt_regional.multibeam_mask is not None
    assert gmrt_wide.multibeam_mask is None
    assert bool(gmrt_wide.has_multibeam(-55.0635, -65.5559)) is False

    with pytest.raises(ValueError):
        load_gmrt("nonexistent_region")


def test_real_physical_depth_and_land_sanity_checks(gmrt_regional, gmrt_priority, gmrt_wide):
    """Verify vertical flip orientation against known land and archival ocean depths."""
    # Inland Península Mitre / Tierra del Fuego MUST be land (> 0 m)
    for g in (gmrt_regional, gmrt_wide):
        elev_land = float(g.elevation(-54.75, -66.2))
        assert elev_land > 100.0, f"Expected inland Península Mitre >100 m, got {elev_land}"
        assert bool(g.is_land(-54.75, -66.2)) is True
        assert float(g.depth_m(-54.75, -66.2)) == 0.0

    # Key archival fixes MUST match true ocean bathymetry across priority, regional, and wide grids
    for g in (gmrt_priority, gmrt_regional, gmrt_wide):
        z_ch = float(g.elevation(-55.0635, -65.5559))
        z_oil = float(g.elevation(-55.0345, -65.5569))
        z_bnp = float(g.elevation(-55.0427, -65.3323))
        assert -260.0 <= z_ch <= -215.0, f"{g.name}: 7 nm S Cabo Hall z={z_ch}"
        assert -200.0 <= z_oil <= -150.0, f"{g.name}: 8 nm SW CBS z={z_oil}"
        assert -650.0 <= z_bnp <= -500.0, f"{g.name}: 6.5 nm Mv 161 CBS z={z_bnp}"
        assert bool(g.is_land(-55.0635, -65.5559)) is False
        assert np.isclose(float(g.depth_m(-55.0635, -65.5559)), -z_ch)


def test_vectorized_interpolation_and_oob_handling(gmrt_priority):
    """Interpolation handles scalars, 1D arrays, 2D grids, and out-of-bounds coordinates safely."""
    lats_1d = np.array([-55.0635, -55.0345, -55.0427, -50.0])  # last point out of bounds
    lons_1d = np.array([-65.5559, -65.5569, -65.3323, -60.0])
    elevs = gmrt_priority.elevation(lats_1d, lons_1d)
    depths = gmrt_priority.depth_m(lats_1d, lons_1d)
    land = gmrt_priority.is_land(lats_1d, lons_1d)
    slopes = gmrt_priority.slope_at(lats_1d, lons_1d)
    mb = gmrt_priority.has_multibeam(lats_1d, lons_1d)

    assert elevs.shape == (4,)
    assert np.all(np.isfinite(elevs[:3]))
    assert np.isnan(elevs[3])
    assert np.isnan(depths[3])
    assert np.isnan(slopes[3])
    assert bool(land[3]) is False
    assert bool(mb[3]) is False

    # 2D meshgrid broadcasting
    la2d, lo2d = np.meshgrid(np.linspace(-55.10, -55.02, 5), np.linspace(-65.60, -65.40, 6), indexing="ij")
    assert gmrt_priority.elevation(la2d, lo2d).shape == (5, 6)
    assert gmrt_priority.depth_m(la2d, lo2d).shape == (5, 6)


# ---------------------------------------------------------------------------
# 2. Multibeam Coverage & Seabed Anomaly Audit
# ---------------------------------------------------------------------------


def test_multibeam_coverage_report_real_gmrt(gmrt_priority, archival_positions):
    """Verify exact priority corridor multibeam coverage and unmapped status of all archival fixes."""
    summary, fixes_df = multibeam_coverage_report(gmrt_priority, archival_positions)

    # Priority corridor Cabo Hall -> CBS is sparsely mapped (~11.76% overall, <1% on shelf/upper slope)
    assert 10.5 <= summary["corridor_multibeam_pct"] <= 13.0
    assert summary["shelf_0_200m_pct"] == 0.0
    assert summary["shelf_upper_slope_0_500m_pct"] < 1.0
    assert summary["deep_gt_1000m_pct"] > 40.0
    assert summary["fixes_in_priority_grid"] == 7
    assert summary["fixes_mapped_count"] == 0

    required_cols = {
        "fix_key",
        "convention",
        "lat",
        "lon",
        "depth_m",
        "slope_deg",
        "tri_m",
        "has_multibeam",
    }
    assert required_cols.issubset(set(fixes_df.columns))
    in_grid = fixes_df[fixes_df["in_priority_grid"]]
    assert len(in_grid) == 7
    assert (~in_grid["has_multibeam"]).all()
    assert np.all(np.isfinite(in_grid["depth_m"]))
    assert np.all(np.isfinite(in_grid["slope_deg"]))
    assert np.all(np.isfinite(in_grid["tri_m"]))


def test_scan_multibeam_anomalies_real_gmrt(gmrt_priority):
    """Real GMRT priority multibeam audit returns candid geological classifications and zero near-fix wreck targets."""
    anom_df = scan_multibeam_anomalies(gmrt_priority, min_relief_m=3.5, max_slope_deg=10.0)
    required_cols = [
        "lat",
        "lon",
        "depth_m",
        "peak_relief_m",
        "local_slope_deg",
        "footprint_m2",
        "dist_to_cabo_hall_fix_km",
        "interpretation",
    ]
    for col in required_cols:
        assert col in anom_df.columns

    assert len(anom_df) > 0
    assert (anom_df["peak_relief_m"] >= 3.5).all()
    assert (anom_df["local_slope_deg"] <= 10.0).all()
    assert (anom_df["depth_m"] > 30.0).all() and (anom_df["depth_m"] < 1200.0).all()
    # Because public multibeam does not cover within 15 km of Cabo Hall, all detected features are >19 km away
    assert anom_df["dist_to_cabo_hall_fix_km"].min() > 18.0
    assert not anom_df["interpretation"].str.startswith("Wreck-scale seabed anomaly").any()


def test_scan_multibeam_anomalies_synthetic_wreck_and_edge_rejection():
    """Detector recovers an injected 6.5 m wreck mound while rejecting swath edges and steep canyon walls."""
    ch_lat, ch_lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0)
    # Build a 120x120 grid at ~35 m spacing centered on Cabo Hall fix
    dlat = 35.0 / 111320.0
    dlon = 35.0 / (111320.0 * np.cos(np.deg2rad(ch_lat)))
    lats = ch_lat + (np.arange(120) - 60) * dlat
    lons = ch_lon + (np.arange(120) - 60) * dlon
    la2d, lo2d = np.meshgrid(lats, lons, indexing="ij")

    # Smooth gently sloping shelf (1.0 deg downward to South, depth ~240 m)
    y_m = (la2d - ch_lat) * 111320.0
    x_m = (lo2d - ch_lon) * 111320.0 * np.cos(np.deg2rad(ch_lat))
    z = -240.0 + np.tan(np.deg2rad(1.0)) * y_m

    # Multibeam swath covers cols 20..100, rows 15..105
    mb = np.zeros_like(z, dtype=bool)
    mb[15:105, 20:100] = True

    # 1. Inject huge 40 m unmapped cliff right outside swath edge (col < 20) — MUST NOT trigger edge false positive!
    z[:, :20] -= 40.0

    # 2. Inject steep 25-deg canyon wall with bump along rows 85..104 — MUST be rejected by max_slope_deg=10!
    canyon_rows = np.arange(85, 105)
    for idx, r in enumerate(canyon_rows):
        z[r, :] -= idx * 35.0 * np.tan(np.deg2rad(25.0))
    z[94, 50] += 8.0

    # 3. Inject realistic ARA Guaraní-scale steel tug mound (6.5 m tall, ~50 m footprint) at (row=55, col=58)
    r_w, c_w = 55, 58
    dist_w = np.hypot(x_m - x_m[r_w, c_w], y_m - y_m[r_w, c_w])
    z += 6.5 * np.exp(-0.5 * (dist_w / 28.0) ** 2)

    synth = BathymetryGrid(name="synth_wreck", lats=lats, lons=lons, z_m=z, multibeam_mask=mb)
    anom_df = scan_multibeam_anomalies(synth, min_relief_m=3.5, max_slope_deg=10.0)

    assert len(anom_df) == 1, f"Expected exactly 1 anomaly (no edge/canyon false positives), got:\n{anom_df}"
    row = anom_df.iloc[0]
    assert abs(row["lat"] - lats[r_w]) < 1.5 * dlat
    assert abs(row["lon"] - lons[c_w]) < 1.5 * dlon
    assert 5.5 <= row["peak_relief_m"] <= 7.0
    assert row["interpretation"].startswith("Wreck-scale seabed anomaly")


# ---------------------------------------------------------------------------
# 3. Acoustic Detection Model (POD) & Koopman/Stone Optimal Search Curve
# ---------------------------------------------------------------------------


def test_detection_probability_grid_physics_and_sensor_contrast():
    """POD obeys land/depth cutoffs, smooth-shelf baseline (0.90), monotonicity, and AUV vs MBES contrast."""
    lats = np.linspace(-55.10, -55.00, 30)
    lons = np.linspace(-65.60, -65.50, 30)

    # Smooth shelf at 240 m depth
    z_smooth = np.full((30, 30), -240.0)
    g_smooth = BathymetryGrid(name="smooth_240", lats=lats, lons=lons, z_m=z_smooth)
    pod_auv = detection_probability_grid(g_smooth, "auv_sss_300m")
    pod_mbes = detection_probability_grid(g_smooth, "ship_mbes")
    assert np.allclose(pod_auv, 0.90, atol=1e-6)
    assert np.all((pod_mbes > 0.65) & (pod_mbes < 0.85))

    # Land, shallow (<15 m), and abyssal (>3000 m) MUST have POD == 0
    z_mix = np.full((30, 30), -240.0)
    z_mix[:5, :] = 50.0       # land
    z_mix[5:10, :] = -10.0    # too shallow (<15 m)
    z_mix[10:15, :] = -3500.0 # too deep (>3000 m)
    g_mix = BathymetryGrid(name="mix", lats=lats, lons=lons, z_m=z_mix)
    for sensor in ("auv_sss_300m", "ship_mbes"):
        p = detection_probability_grid(g_mix, sensor)
        assert np.all((p >= 0.0) & (p <= 1.0))
        assert np.all(p[:15, :] == 0.0)
        assert np.all(p[17:, :] > 0.0)

    # Deep water (>600 m): AUV SSS retains much higher hull-detail POD than hull-mounted MBES
    g_deep = BathymetryGrid(name="deep_900", lats=lats, lons=lons, z_m=np.full((30, 30), -900.0))
    pod_auv_900 = float(np.median(detection_probability_grid(g_deep, "auv_sss_300m")))
    pod_mbes_900 = float(np.median(detection_probability_grid(g_deep, "ship_mbes")))
    assert pod_auv_900 > 0.70
    assert pod_mbes_900 < 0.25
    assert pod_auv_900 > pod_mbes_900 + 0.45
    # Meanwhile MBES sweeps far faster than AUV in deep water
    assert float(survey_rate_km2_per_hr(900.0, "ship_mbes")) > 5.0 * float(
        survey_rate_km2_per_hr(900.0, "auv_sss_300m")
    )

    # Steep & rugged terrain degrades POD monotonically
    g_steep = BathymetryGrid(
        name="steep",
        lats=lats,
        lons=lons,
        z_m=np.full((30, 30), -240.0),
        slope_deg=np.full((30, 30), 18.0),
        tri_m=np.full((30, 30), 10.0),
    )
    assert float(np.median(detection_probability_grid(g_steep, "auv_sss_300m"))) < 0.25

    with pytest.raises(ValueError):
        detection_probability_grid(g_smooth, "invalid_sensor")


def test_optimal_search_curve_monotonicity_and_concavity(gmrt_priority):
    """Koopman/Stone optimal search curve is strictly monotonic, bounded, and mathematically concave."""
    lats, lons, prob = _synthetic_gaussian_posterior(gmrt_priority)
    curve_auv = compute_optimal_search_curve(lats, lons, prob, gmrt_priority, sensor="auv_sss_300m")
    curve_mbes = compute_optimal_search_curve(lats, lons, prob, gmrt_priority, sensor="ship_mbes")

    expected_cols = ["area_km2", "effort_hours", "cumulative_poc", "cumulative_pos", "mean_pod_searched"]
    assert list(curve_auv.columns) == expected_cols
    assert len(curve_auv) > 20

    # Origin row
    assert curve_auv["area_km2"].iloc[0] == 0.0
    assert curve_auv["effort_hours"].iloc[0] == 0.0
    assert curve_auv["cumulative_poc"].iloc[0] == 0.0
    assert curve_auv["cumulative_pos"].iloc[0] == 0.0

    # Strict monotonicity & probability bounds
    assert (np.diff(curve_auv["area_km2"]) >= 0.0).all()
    assert (np.diff(curve_auv["effort_hours"]) >= 0.0).all()
    assert (np.diff(curve_auv["cumulative_poc"]) >= -1e-12).all()
    assert (np.diff(curve_auv["cumulative_pos"]) >= -1e-12).all()
    assert (curve_auv["cumulative_pos"] <= curve_auv["cumulative_poc"] + 1e-9).all()
    assert curve_auv["cumulative_poc"].iloc[-1] <= 1.0 + 1e-9

    # Concavity of cumulative_pos(effort_hours): marginal dPOS / dEffort must be non-increasing
    de = np.diff(curve_auv["effort_hours"].to_numpy())
    dpos = np.diff(curve_auv["cumulative_pos"].to_numpy())
    pos_mask = de > 1e-9
    slopes = dpos[pos_mask] / de[pos_mask]
    assert np.all(np.diff(slopes) <= 1e-9), "Optimal Koopman search curve must be concave"

    # AUV achieves higher total POS than hull-mounted MBES on this shelf+slope posterior
    assert curve_auv["cumulative_pos"].iloc[-1] > curve_mbes["cumulative_pos"].iloc[-1]


# ---------------------------------------------------------------------------
# 4. Priority Sonar Boxes, RFC 7946 GeoJSON, Contour-Parallel Tracks & GPX 1.1
# ---------------------------------------------------------------------------


def test_design_priority_sonar_boxes_geojson_tracks_and_gpx(gmrt_priority):
    """End-to-end validation of 4 non-overlapping ocean boxes, contour-parallel lines, GeoJSON & GPX 1.1."""
    lats, lons, prob = _synthetic_gaussian_posterior(gmrt_priority)
    boxes_df, boxes_gj, tracks_gj, gpx_xml = design_priority_sonar_boxes(
        lats, lons, prob, gmrt_priority, sensor="auv_sss_300m", n_boxes=4
    )

    required_cols = [
        "tier",
        "name",
        "lat_min",
        "lat_max",
        "lon_min",
        "lon_max",
        "center_lat",
        "center_lon",
        "ocean_area_km2",
        "depth_min_m",
        "depth_median_m",
        "depth_max_m",
        "slope_median_deg",
        "multibeam_mapped_pct",
        "poc",
        "mean_pod",
        "pos",
        "trackline_km",
        "auv_survey_hours",
        "ship_mbes_hours",
        "rationale",
    ]
    for col in required_cols:
        assert col in boxes_df.columns

    assert len(boxes_df) == 4
    assert list(boxes_df["tier"]) == ["Tier 1A", "Tier 1B", "Tier 2", "Tier 3"]
    # Practical 18–45 km² ocean blocks (~10–30 hr AUV mission)
    assert ((boxes_df["ocean_area_km2"] >= 18.0) & (boxes_df["ocean_area_km2"] <= 45.0)).all()
    assert ((boxes_df["auv_survey_hours"] >= 10.0) & (boxes_df["auv_survey_hours"] <= 30.0)).all()
    assert (boxes_df["pos"] > 0.0).all()
    assert (boxes_df["pos"] <= boxes_df["poc"] + 1e-9).all()
    assert (boxes_df["depth_min_m"] <= boxes_df["depth_median_m"]).all()
    assert (boxes_df["depth_median_m"] <= boxes_df["depth_max_m"]).all()

    # Strictly descending greedy POS / effort_hours efficiency
    efficiency = (boxes_df["pos"] / boxes_df["auv_survey_hours"]).to_numpy()
    assert np.all(np.diff(efficiency) <= 1e-9)

    # RFC 7946 GeoJSON boxes: JSON-serializable, valid CCW polygons, strictly non-overlapping, ocean-only
    assert boxes_gj["type"] == "FeatureCollection"
    assert len(boxes_gj["features"]) == 4
    json.loads(json.dumps(boxes_gj))
    json.loads(json.dumps(tracks_gj))

    polys: list[Polygon] = []
    for feat in boxes_gj["features"]:
        ring = feat["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1], "GeoJSON polygon ring must be closed"
        poly = shape(feat["geometry"])
        assert poly.is_valid and poly.area > 0.0
        # Counter-clockwise exterior ring (RFC 7946 right-hand rule)
        assert poly.exterior.is_ccw
        polys.append(poly)

        # Verify interior sample grid is strictly ocean on high-res bathymetry
        minx, miny, maxx, maxy = poly.bounds
        s_la, s_lo = np.meshgrid(np.linspace(miny, maxy, 12), np.linspace(minx, maxx, 12), indexing="ij")
        assert not gmrt_priority.is_land(s_la, s_lo).any(), f"Box {feat['properties']['tier']} touches land"

    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area < 1e-10, f"Boxes {i} and {j} overlap!"

    # Contour-parallel lawnmower tracks for Tier 1A & Tier 1B
    assert tracks_gj["type"] == "FeatureCollection"
    tiers_in_tracks = {f["properties"]["tier"] for f in tracks_gj["features"]}
    assert tiers_in_tracks == {"Tier 1A", "Tier 1B"}

    for tier in ("Tier 1A", "Tier 1B"):
        t_feats = [f for f in tracks_gj["features"] if f["properties"]["tier"] == tier]
        assert len(t_feats) >= 10
        row = boxes_df[boxes_df["tier"] == tier].iloc[0]

        # Alternating forward/reverse lawnmower pattern
        dirs = [f["properties"]["direction"] for f in t_feats]
        assert all(dirs[k] != dirs[k - 1] for k in range(1, len(dirs)))

        # Perpendicular to bathymetric gradient
        hdg = t_feats[0]["properties"]["contour_heading_deg"]
        grad_az = t_feats[0]["properties"]["bathymetric_gradient_az_deg"]
        perp_err = abs(((hdg - grad_az + 180.0) % 180.0) - 90.0)
        assert perp_err < 0.5, f"{tier}: track heading not perpendicular to gradient (err={perp_err}°)"

        # Effective swath spacing == 240 m
        to_m, _ = _build_local_aeqd_transformers(float(row["center_lat"]), float(row["center_lon"]))
        n_hat = np.array([np.sin(np.deg2rad(grad_az)), np.cos(np.deg2rad(grad_az))])
        n_offs = [float(np.dot(to_m.transform(*f["geometry"]["coordinates"][0]), n_hat)) for f in t_feats]
        spacings = np.abs(np.diff(n_offs))
        assert np.isclose(float(np.mean(spacings)), AUV_EFFECTIVE_SWATH_M, atol=2.0)

        # Total trackline length matches ocean_area / 0.240 within 8%
        tot_len_km = sum(f["properties"]["length_km"] for f in t_feats)
        assert np.isclose(tot_len_km, float(row["trackline_km"]), rtol=0.08)

        # Every trackline endpoint lies over navigable ocean (>= 15 m depth)
        for f in t_feats:
            for lo, la in f["geometry"]["coordinates"]:
                assert float(gmrt_priority.depth_m(la, lo)) >= 15.0

    # Valid GPX 1.1 XML with Tier 1A/1B corners + route waypoints
    root = ET.fromstring(gpx_xml)
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    assert root.tag == "{http://www.topografix.com/GPX/1/1}gpx"
    assert root.attrib.get("version") == "1.1"
    assert root.find("g:metadata/g:bounds", ns) is not None
    wpts = root.findall("g:wpt", ns)
    rtes = root.findall("g:rte", ns)
    assert len(wpts) == 10  # 4 corners + center for Tier 1A & Tier 1B
    assert len(rtes) == 2
    total_rtepts = sum(len(r.findall("g:rtept", ns)) for r in rtes)
    assert total_rtepts == 2 * len(tracks_gj["features"])


def test_contour_parallel_tracks_exact_sloped_planes():
    """On pure mathematical planes sloping due South or due East, tracks align strictly E-W or N-S."""
    lats = np.linspace(-55.15, -54.95, 80)
    lons = np.linspace(-65.70, -65.35, 80)
    la2d, lo2d = np.meshgrid(lats, lons, indexing="ij")
    mid_lat = float(np.mean(lats))
    y_m = (la2d - mid_lat) * 111320.0
    x_m = (lo2d - float(np.mean(lons))) * 111320.0 * np.cos(np.deg2rad(mid_lat))

    prob = np.exp(-0.5 * (x_m**2 + y_m**2) / (4000.0**2))
    prob /= prob.sum()

    # Case 1: seabed rises strictly North (gradient = 0 deg) -> contours run strictly East-West (90 deg)
    z_ns = -300.0 + np.tan(np.deg2rad(3.0)) * y_m
    b_ns = BathymetryGrid(name="plane_ns", lats=lats, lons=lons, z_m=z_ns)
    _, _, tracks_ns, _ = design_priority_sonar_boxes(lats, lons, prob, b_ns, n_boxes=1)
    hdg_ns = tracks_ns["features"][0]["properties"]["contour_heading_deg"]
    assert np.isclose(hdg_ns, 90.0, atol=0.5), f"Expected 90° E-W contours, got {hdg_ns}°"

    # Case 2: seabed rises strictly East (gradient = 90 deg) -> contours run strictly North-South (0 deg)
    z_ew = -300.0 + np.tan(np.deg2rad(3.0)) * x_m
    b_ew = BathymetryGrid(name="plane_ew", lats=lats, lons=lons, z_m=z_ew)
    _, _, tracks_ew, _ = design_priority_sonar_boxes(lats, lons, prob, b_ew, n_boxes=1)
    hdg_ew = tracks_ew["features"][0]["properties"]["contour_heading_deg"]
    assert min(hdg_ew, abs(180.0 - hdg_ew)) < 0.5, f"Expected 0° N-S contours, got {hdg_ew}°"


def test_bathymetry_grid_rejects_singleton_dimension():
    """1x1 grids must fail cleanly with ValueError instead of crashing inside np.gradient."""
    with pytest.raises(ValueError, match="at least 2"):
        BathymetryGrid("tiny", np.array([-55.0]), np.array([-65.0]), np.array([[-100.0]]))


def test_geotiff_pixel_is_area_floor_convention():
    """Regression test (Audit Finding #1): RasterPixelIsArea must use floor(), not round()."""
    from bathymetry import _geotiff_latlon_to_rc

    # Pixel (0, 0) spans lon [-180.0, -179.0) and lat (-51.0, -50.0]
    # Point at (-50.85, -179.23) is frac (0.85, 0.77) -> floor=(0, 0), whereas buggy round() would give (1, 1)!
    r_area, c_area = _geotiff_latlon_to_rc(-50.85, -179.23, lat0=-50.0, lon0=-180.0, dlat=1.0, dlon=1.0, raster_type=1)
    assert (r_area, c_area) == (0, 0)
    # Under PixelIsPoint (raster_type=2), same point rounds to (1, 1)
    r_pt, c_pt = _geotiff_latlon_to_rc(-50.85, -179.23, lat0=-50.0, lon0=-180.0, dlat=1.0, dlon=1.0, raster_type=2)
    assert (r_pt, c_pt) == (1, 1)


def test_ibcso_v2_coverage_audit_cross_check():
    """IBCSO v2 (true RasterPixelIsArea) evaluates on exact PRIORITY_CORRIDOR matching GMRT v4.3."""
    from bathymetry import PRIORITY_CORRIDOR, ibcso_coverage_audit
    from geodesy import build_archival_positions, verified_declination_table

    b_pri = load_gmrt("priority")
    pos_df = build_archival_positions(verified_declination_table())
    summary, fix_df, box_df = ibcso_coverage_audit(b_pri, pos_df)

    assert summary["geotiff_raster_type"] == 1
    assert summary["geotiff_pixel_convention"] == "RasterPixelIsArea"
    assert summary["corridor_bbox"] == [
        PRIORITY_CORRIDOR["lat_min"],
        PRIORITY_CORRIDOR["lat_max"],
        PRIORITY_CORRIDOR["lon_min"],
        PRIORITY_CORRIDOR["lon_max"],
    ]
    assert summary["shelf_0_200m"]["n_px"] > 500
    assert summary["shelf_0_200m"]["olex_pct"] > 55.0
    assert 1.5 < summary["shelf_0_200m"]["multibeam_pct"] < 3.0
    assert summary["upper_slope_200_500m"]["multibeam_pct"] > 14.0
    assert summary["shelf_upper_slope_0_500m"]["multibeam_pct"] > 7.0
    assert summary["polarstern_ps97_px"] > 50
    by_fix = fix_df.set_index("fix_key")
    # Under true PixelIsArea (floor): Cabo Hall & B.N.P. 62/919 are TID=41; 8nm SW CBS is Olex (17); 220° is SB (10)
    assert by_fix.loc["cabo_hall_last_contact", "ibcso_tid"] == 41
    assert by_fix.loc["bnp_62_919_honors", "ibcso_tid"] == 41
    assert by_fix.loc["oil_slick_cbs_sw", "ibcso_tid"] == 17
    assert by_fix.loc["oil_slick_cbs_220", "ibcso_tid"] == 10
    assert len(box_df) == 0


def test_ibcso_v2_per_box_bounds_and_ordering_guards():
    """Regression test (Audit R3 MEDIUM): inverted boxes raise ValueError; OOB boxes never wrap GeoTIFF pixels."""
    from bathymetry import ibcso_coverage_audit
    from geodesy import build_archival_positions, verified_declination_table

    b_pri = load_gmrt("priority")
    pos_df = build_archival_positions(verified_declination_table())

    inverted = pd.DataFrame(
        [
            {
                "tier": "BadBox",
                "lat_min": -55.02,
                "lat_max": -55.07,
                "lon_min": -65.58,
                "lon_max": -65.50,
                "center_lat": -55.045,
                "center_lon": -65.54,
            }
        ]
    )
    with pytest.raises(ValueError, match="lat_min < lat_max"):
        ibcso_coverage_audit(b_pri, pos_df, boxes_df=inverted)

    oob_north = pd.DataFrame(
        [
            {
                "tier": "NorthOf50S",
                "lat_min": -49.50,
                "lat_max": -49.00,
                "lon_min": -65.58,
                "lon_max": -65.50,
                "center_lat": -49.25,
                "center_lon": -65.54,
            }
        ]
    )
    _, _, oob_df = ibcso_coverage_audit(b_pri, pos_df, boxes_df=oob_north)
    assert len(oob_df) == 1
    row = oob_df.iloc[0]
    assert row["area_km2_checked"] == 0.0
    assert row["center_ibcso_tid"] == -1
    assert row["center_ibcso_rid"] == -1
    assert "Out of IBCSO bounds" in row["center_ibcso_source"]


def test_ibcso_v2_per_box_overlap_area_conservation():
    """Regression test (Audit R2 HIGH): per-box IBCSO fractions must use exact RasterPixelIsArea overlap weighting."""
    from bathymetry import ibcso_coverage_audit
    from geodesy import build_archival_positions, verified_declination_table

    b_pri = load_gmrt("priority")
    pos_df = build_archival_positions(verified_declination_table())
    # Two adjacent non-overlapping shelf boxes sharing an exact lat boundary at -55.03682
    boxes = pd.DataFrame(
        [
            {
                "tier": "Tier 1A",
                "lat_min": -55.07227,
                "lat_max": -55.03682,
                "lon_min": -65.58318,
                "lon_max": -65.49907,
                "center_lat": -55.05455,
                "center_lon": -65.54112,
                "ocean_area_km2": 21.216,
            },
            {
                "tier": "Tier 1B",
                "lat_min": -55.07500,
                "lat_max": -55.02591,
                "lon_min": -65.49907,
                "lon_max": -65.43832,
                "center_lat": -55.05045,
                "center_lon": -65.46869,
                "ocean_area_km2": 21.219,
            },
            {
                "tier": "Tier 2",
                "lat_min": -55.03682,
                "lat_max": -55.00136,
                "lon_min": -65.58318,
                "lon_max": -65.49907,
                "center_lat": -55.01909,
                "center_lon": -65.54112,
                "ocean_area_km2": 21.235,
            },
            {
                "tier": "Tier 3",
                "lat_min": -55.08045,
                "lat_max": -55.03136,
                "lon_min": -65.64393,
                "lon_max": -65.58318,
                "center_lat": -55.05591,
                "center_lon": -65.61355,
                "ocean_area_km2": 21.216,
            },
        ]
    )
    _, _, box_df = ibcso_coverage_audit(b_pri, pos_df, boxes_df=boxes)
    assert len(box_df) == 4
    # Area conservation: each box's overlap-weighted IBCSO area must match its geometric area within 1.5%
    for r_in, r_out in zip(boxes.itertuples(), box_df.itertuples()):
        assert abs(r_out.area_km2_checked - r_in.ocean_area_km2) < 0.35
        assert 25.5 < r_out.ibcso_eq_px < 27.5
        pct_sum = r_out.multibeam_pct + r_out.singlebeam_pct + r_out.olex_pct + r_out.interp_unmapped_pct
        assert 95.0 <= pct_sum <= 100.5
    by_tier = box_df.set_index("tier")
    # Tier 3 GAP98 overlap is ~2.2% (NOT >7% inflated by unfiltered crop!)
    assert by_tier.loc["Tier 3", "multibeam_pct"] < 3.5
    # Tier 1B Polarstern PS97 overlap is ~18.3%
    assert 15.0 < by_tier.loc["Tier 1B", "polarstern_ps97_pct"] < 21.0
    # Tier 1A unmapped is ~48.0%
    assert 44.0 < by_tier.loc["Tier 1A", "interp_unmapped_pct"] < 52.0
