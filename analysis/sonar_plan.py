"""Koopman/Stone acoustic detection model, optimal search theory, and operational sonar planner.

Implements:
1. Physical probability-of-detection (POD) grids for a 45.4 m x 10.2 m steel salvage tug
   (ARA Guaraní, US Army Design 254 + twin Babcock & Wilcox boilers) under:
   - ``auv_sss_300m``: towed/AUV side-scan sonar (300 m swath, 20% overlap -> 240 m
     effective swath @ 4 kn = 1.78 km²/hr).
   - ``ship_mbes``: hull-mounted multibeam echosounder (swath = min(1500, 3.5*depth) m,
     20% overlap @ 7 kn; faster in deep water, lower hull-detail POD at >600 m).
2. Koopman / Stone optimal greedy search curve ordering cells by marginal POS per survey hour.
3. Priority non-overlapping rectangular sonar box optimizer (Tier 1A, 1B, 2, 3) with:
   - RFC 7946 GeoJSON FeatureCollection of priority ocean boxes,
   - RFC 7946 GeoJSON FeatureCollection of contour-parallel lawnmower survey lines
     (perpendicular to local mean bathymetric gradient, 240 m effective swath spacing)
     for Tier 1A & Tier 1B,
   - Valid GPX 1.1 XML containing Tier 1A/1B box corners & survey route waypoints.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from xml.dom import minidom

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import LineString, MultiLineString, Polygon

from bathymetry import BathymetryGrid, _compute_cell_spacing_m
from data_catalog import LANDMARKS
from geodesy import geodesic_km, project_fix

VALID_SENSORS = ("auv_sss_300m", "ship_mbes")

AUV_SWATH_M = 300.0
AUV_OVERLAP = 0.20
AUV_EFFECTIVE_SWATH_M = AUV_SWATH_M * (1.0 - AUV_OVERLAP)  # 240.0 m
AUV_SPEED_KN = 4.0
AUV_SPEED_KMH = AUV_SPEED_KN * 1.852  # 7.408 km/h
AUV_SWEEP_RATE_KM2_HR = (AUV_EFFECTIVE_SWATH_M / 1000.0) * AUV_SPEED_KMH  # 1.77792 km²/hr

SHIP_MBES_OVERLAP = 0.20
SHIP_MBES_SPEED_KN = 7.0
SHIP_MBES_SPEED_KMH = SHIP_MBES_SPEED_KN * 1.852  # 12.964 km/h
SHIP_MBES_MAX_SWATH_M = 1500.0
SHIP_MBES_SWATH_DEPTH_FACTOR = 3.5

MIN_SEARCH_DEPTH_M = 15.0
MAX_SEARCH_DEPTH_M = 3000.0

# Practical 18–45 km² box templates (height_km, width_km) -> ~10–25 hr AUV mission blocks
CANDIDATE_BOX_SHAPES_KM: tuple[tuple[float, float], ...] = (
    (4.5, 4.5),
    (5.0, 5.0),
    (5.5, 5.5),
    (6.0, 6.0),
    (3.8, 5.5),
    (4.0, 6.0),
    (4.5, 6.8),
    (5.0, 7.6),
    (5.5, 7.8),
    (5.5, 3.8),
    (6.0, 4.0),
    (6.8, 4.5),
    (7.6, 5.0),
    (7.8, 5.5),
)

DEFAULT_TIERS = ("Tier 1A", "Tier 1B", "Tier 2", "Tier 3")


def survey_rate_km2_per_hr(depth_m: np.ndarray | float, sensor: str = "auv_sss_300m") -> np.ndarray:
    """Return effective areal sweep rate (km²/hr) accounting for 20% swath overlap."""
    d = np.asarray(depth_m, dtype=np.float64)
    if sensor == "auv_sss_300m":
        return np.full(d.shape, AUV_SWEEP_RATE_KM2_HR, dtype=np.float64)
    if sensor == "ship_mbes":
        swath_m = np.minimum(SHIP_MBES_MAX_SWATH_M, SHIP_MBES_SWATH_DEPTH_FACTOR * np.maximum(d, MIN_SEARCH_DEPTH_M))
        eff_swath_km = (1.0 - SHIP_MBES_OVERLAP) * swath_m / 1000.0
        return eff_swath_km * SHIP_MBES_SPEED_KMH
    raise ValueError(f"Unknown sensor '{sensor}'; expected one of {VALID_SENSORS}")


def detection_probability_grid(
    bathy: BathymetryGrid, sensor: str = "auv_sss_300m"
) -> np.ndarray:
    """Compute 2D acoustic Probability of Detection (POD) in [0, 1] on ``bathy``.

    Models detectability of ARA Guaraní's 45.4 m x 10.2 m steel tug hull and twin
    Babcock & Wilcox boilers. Returns 0.0 on land, depth < 15 m, or depth > 3000 m.
    """
    if sensor not in VALID_SENSORS:
        raise ValueError(f"Unknown sensor '{sensor}'; expected one of {VALID_SENSORS}")

    z = bathy.z_m
    slope = bathy.slope_deg
    tri = bathy.tri_m
    assert slope is not None and tri is not None

    depth = np.maximum(0.0, -z)
    valid_ocean = (
        np.isfinite(z)
        & (z < 0.0)
        & (depth >= MIN_SEARCH_DEPTH_M)
        & (depth <= MAX_SEARCH_DEPTH_M)
    )

    if sensor == "auv_sss_300m":
        # Base POD ~ 0.90 on smooth shelf (slope <= 4 deg, TRI <= 2 m, depth <= 400 m)
        base = 0.90
        f_slope = np.exp(-np.maximum(0.0, slope - 4.0) / 14.0)
        f_tri = np.exp(-np.maximum(0.0, tri - 2.0) / 8.0)
        # Gentle altitude/layback degradation 400-800 m, stronger acoustic/nav decay >800 m
        f_depth = np.exp(-np.maximum(0.0, depth - 400.0) / 6000.0) * np.exp(
            -np.maximum(0.0, depth - 800.0) / 1400.0
        )
    else:
        # Hull-mounted MBES: beam footprint grows linearly with depth (~depth * tan(1°));
        # strong resolution on shallow shelf, steep hull-detail drop-off beyond 600 m.
        base = 0.84
        f_slope = np.exp(-np.maximum(0.0, slope - 4.0) / 12.0)
        f_tri = np.exp(-np.maximum(0.0, tri - 2.0) / 7.0)
        f_depth = np.exp(-np.maximum(0.0, depth - 150.0) / 650.0) * np.exp(
            -np.maximum(0.0, depth - 600.0) / 550.0
        )

    pod = np.where(valid_ocean, np.clip(base * f_slope * f_tri * f_depth, 0.0, 1.0), 0.0)
    return np.asarray(pod, dtype=np.float64)


def _cell_areas_km2(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Compute exact 2D WGS84 cell area grid (km²) for ascending 1D (lats, lons)."""
    _, dy_m_avg, dx_rows_m = _compute_cell_spacing_m(lats, lons)
    if len(lats) > 1:
        dlat_step = np.gradient(lats)
        mean_dlat = float((lats[-1] - lats[0]) / (len(lats) - 1))
        dy_rows_m = dy_m_avg * (dlat_step / max(mean_dlat, 1e-12))
    else:
        dy_rows_m = np.array([1000.0])

    if len(lons) > 1:
        dlon_step = np.gradient(lons)
        mean_dlon = float((lons[-1] - lons[0]) / (len(lons) - 1))
        col_scale = dlon_step / max(mean_dlon, 1e-12)
    else:
        col_scale = np.array([1.0])

    area_m2 = (dy_rows_m[:, None] * dx_rows_m[:, None]) * col_scale[None, :]
    return np.asarray(area_m2 / 1e6, dtype=np.float64)


def _align_to_prob_grid(
    lats: np.ndarray,
    lons: np.ndarray,
    prob_grid: np.ndarray,
    bathy: BathymetryGrid,
    sensor: str,
) -> dict[str, np.ndarray]:
    """Align bathymetry, POD, depth, ocean mask, and effort onto (lats, lons)."""
    lats_arr = np.asarray(lats, dtype=np.float64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    p = np.asarray(prob_grid, dtype=np.float64)
    if p.shape != (len(lats_arr), len(lons_arr)):
        raise ValueError(
            f"prob_grid shape {p.shape} does not match (len(lats), len(lons)) = {(len(lats_arr), len(lons_arr))}"
        )
    if not (np.all(np.diff(lats_arr) > 0) and np.all(np.diff(lons_arr) > 0)):
        raise ValueError("lats and lons must be strictly ascending")

    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    p_sum = float(p.sum())
    if p_sum > 0.0:
        p = p / p_sum

    bathy_pod = detection_probability_grid(bathy, sensor=sensor)

    same_grid = (
        len(lats_arr) == len(bathy.lats)
        and len(lons_arr) == len(bathy.lons)
        and np.allclose(lats_arr, bathy.lats, atol=1e-7)
        and np.allclose(lons_arr, bathy.lons, atol=1e-7)
    )

    if same_grid:
        elev = bathy.z_m
        depth = np.maximum(0.0, -elev)
        slope = bathy.slope_deg
        assert slope is not None
        pod = bathy_pod
        mb = (
            bathy.multibeam_mask
            if bathy.multibeam_mask is not None
            else np.zeros_like(elev, dtype=bool)
        )
        strict_ocean = np.isfinite(elev) & (elev < 0.0)
    else:
        lat_2d, lon_2d = np.meshgrid(lats_arr, lons_arr, indexing="ij")
        elev = bathy.elevation(lat_2d, lon_2d)
        depth = np.maximum(0.0, -elev)
        slope = bathy.slope_at(lat_2d, lon_2d)
        pod_itp = RegularGridInterpolator(
            (bathy.lats, bathy.lons),
            bathy_pod,
            method="linear",
            bounds_error=False,
            fill_value=0.0,
        )
        pts = np.column_stack([lat_2d.ravel(), lon_2d.ravel()])
        pod = pod_itp(pts).reshape(lat_2d.shape)
        valid_ocean = (
            np.isfinite(elev)
            & (elev < 0.0)
            & (depth >= MIN_SEARCH_DEPTH_M)
            & (depth <= MAX_SEARCH_DEPTH_M)
        )
        pod = np.where(valid_ocean, np.clip(pod, 0.0, 1.0), 0.0)
        mb = bathy.has_multibeam(lat_2d, lon_2d)
        # Verify all 4 cell corners on high-res bathymetry so coarse boxes never clip land
        hlat = 0.5 * float(np.median(np.diff(lats_arr)))
        hlon = 0.5 * float(np.median(np.diff(lons_arr)))
        strict_ocean = np.isfinite(elev) & (elev < 0.0)
        for d_la, d_lo in ((-hlat, -hlon), (-hlat, hlon), (hlat, -hlon), (hlat, hlon)):
            ce = bathy.elevation(lat_2d + d_la, lon_2d + d_lo)
            strict_ocean &= np.isfinite(ce) & (ce < 0.0)

    is_ocean = np.isfinite(elev) & (elev < 0.0)
    searchable = is_ocean & (depth >= MIN_SEARCH_DEPTH_M) & (depth <= MAX_SEARCH_DEPTH_M) & (pod > 0.0)
    area_km2 = _cell_areas_km2(lats_arr, lons_arr)
    rate_sensor = survey_rate_km2_per_hr(np.where(is_ocean, depth, MIN_SEARCH_DEPTH_M), sensor)
    effort_hr = np.where(searchable, area_km2 / rate_sensor, 0.0)
    rate_mbes = survey_rate_km2_per_hr(np.where(is_ocean, depth, MIN_SEARCH_DEPTH_M), "ship_mbes")
    mbes_hr = np.where(searchable, area_km2 / rate_mbes, 0.0)
    auv_hr = np.where(searchable, area_km2 / AUV_SWEEP_RATE_KM2_HR, 0.0)

    return {
        "lats": lats_arr,
        "lons": lons_arr,
        "prob": p,
        "elev": elev,
        "depth": depth,
        "slope": slope,
        "pod": pod,
        "is_ocean": is_ocean,
        "strict_ocean": strict_ocean,
        "searchable": searchable,
        "multibeam": mb,
        "area_km2": area_km2,
        "effort_hr": effort_hr,
        "auv_hr": auv_hr,
        "mbes_hr": mbes_hr,
    }


def compute_optimal_search_curve(
    lats: np.ndarray,
    lons: np.ndarray,
    prob_grid: np.ndarray,
    bathy: BathymetryGrid,
    sensor: str = "auv_sss_300m",
) -> pd.DataFrame:
    """Compute Koopman / Stone optimal search curve ordering cells by marginal POS / effort."""
    aligned = _align_to_prob_grid(lats, lons, prob_grid, bathy, sensor)
    mask = aligned["searchable"] & (aligned["effort_hr"] > 0.0) & (aligned["area_km2"] > 0.0)

    cols = ["area_km2", "effort_hours", "cumulative_poc", "cumulative_pos", "mean_pod_searched"]
    if not mask.any():
        return pd.DataFrame(columns=cols)

    p = aligned["prob"][mask]
    pod = aligned["pod"][mask]
    area = aligned["area_km2"][mask]
    effort = aligned["effort_hr"][mask]

    # Koopman/Stone marginal Probability of Success per unit survey effort
    marginal_rate = (p * pod) / effort
    order = np.argsort(-marginal_rate, kind="mergesort")

    area_s = area[order]
    effort_s = effort[order]
    p_s = p[order]
    pod_s = pod[order]
    pos_s = p_s * pod_s

    cum_area = np.cumsum(area_s)
    cum_effort = np.cumsum(effort_s)
    cum_poc = np.cumsum(p_s)
    cum_pos = np.cumsum(pos_s)
    cum_pod_area = np.cumsum(pod_s * area_s)
    mean_pod = np.where(cum_poc > 1e-15, cum_pos / np.maximum(cum_poc, 1e-15), cum_pod_area / cum_area)

    n = len(order)
    if n > 600:
        # Preserve exact high-density sampling across the high-value search core and tail
        idx_log = np.unique(
            np.clip(
                np.round(np.geomspace(1, n, 400)).astype(int) - 1,
                0,
                n - 1,
            )
        )
        idx_lin = np.unique(np.round(np.linspace(0, n - 1, 200)).astype(int))
        keep = np.unique(np.concatenate([idx_log, idx_lin, np.array([0, n - 1])]))
    else:
        keep = np.arange(n)

    df = pd.DataFrame(
        {
            "area_km2": np.concatenate([[0.0], cum_area[keep]]),
            "effort_hours": np.concatenate([[0.0], cum_effort[keep]]),
            "cumulative_poc": np.concatenate([[0.0], cum_poc[keep]]),
            "cumulative_pos": np.concatenate([[0.0], cum_pos[keep]]),
            "mean_pod_searched": np.concatenate([[float(pod_s[0])], mean_pod[keep]]),
        },
        columns=cols,
    )
    return df


def _summed_area_table(arr: np.ndarray) -> np.ndarray:
    """Build 2D summed-area table with zero-padded top row and left column."""
    sat = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return sat


def _box_sum_grid(sat: np.ndarray, h_px: int, w_px: int, step_r: int, step_c: int) -> np.ndarray:
    """Evaluate rectangle sums for all (r0, c0) anchors strided by (step_r, step_c)."""
    ny = sat.shape[0] - 1
    nx = sat.shape[1] - 1
    r0 = np.arange(0, ny - h_px + 1, step_r)
    c0 = np.arange(0, nx - w_px + 1, step_c)
    r1 = r0 + h_px
    c1 = c0 + w_px
    return (
        sat[np.ix_(r1, c1)]
        - sat[np.ix_(r0, c1)]
        - sat[np.ix_(r1, c0)]
        + sat[np.ix_(r0, c0)]
    )


def _cardinal_octant(az_deg: float) -> str:
    """Convert azimuth in degrees clockwise from North into 8-point compass sector."""
    octants = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    idx = int(((az_deg + 22.5) % 360.0) // 45.0)
    return octants[idx]


def _describe_box_name_and_rationale(
    tier: str,
    center_lat: float,
    center_lon: float,
    depth_min: float,
    depth_med: float,
    depth_max: float,
    slope_med: float,
    mb_pct: float,
    poc: float,
    mean_pod: float,
    pos: float,
    auv_hr: float,
    area_km2: float,
) -> tuple[str, str]:
    """Generate human-readable operational sector name and quantitative rationale."""
    ch_lat, ch_lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0)
    bnp_lat, bnp_lon, _ = project_fix("cabo_buen_suceso", 161.0, 6.5, 0.0)
    ch_cape = LANDMARKS["cabo_hall"]
    cbs_cape = LANDMARKS["cabo_buen_suceso"]

    d_ch_fix, az_from_ch = geodesic_km(ch_lat, ch_lon, center_lat, center_lon)
    d_bnp, az_from_bnp = geodesic_km(bnp_lat, bnp_lon, center_lat, center_lon)
    d_ch_cape, az_ch = geodesic_km(ch_cape.lat, ch_cape.lon, center_lat, center_lon)
    d_cbs_cape, az_cbs = geodesic_km(cbs_cape.lat, cbs_cape.lon, center_lat, center_lon)

    if depth_med < 200.0:
        zone = "Inner Shelf"
    elif depth_med < 450.0:
        zone = "Outer Shelf / Break"
    elif depth_med < 900.0:
        zone = "Mid-Continental Slope"
    else:
        zone = "Lower Slope"

    if d_ch_fix <= 2.5:
        sector = "Cabo Hall–CBS Convergence Core"
    elif d_ch_fix <= 8.5:
        sector = f"Cabo Hall–CBS {_cardinal_octant(az_from_ch)} Flank ({d_ch_fix:.1f} km)"
    elif d_bnp <= 3.0:
        sector = "B.N.P. 62/919 East Slope Core"
    elif d_bnp <= 8.5:
        sector = f"B.N.P. 62/919 {_cardinal_octant(az_from_bnp)} Sector ({d_bnp:.1f} km)"
    elif d_ch_cape <= d_cbs_cape:
        sector = f"Off Cabo Hall ({d_ch_cape / 1.852:.1f} nm @ {az_ch:.0f}°T)"
    else:
        sector = f"Off Cabo Buen Suceso ({d_cbs_cape / 1.852:.1f} nm @ {az_cbs:.0f}°T)"

    name = f"{sector} — {zone}"
    rationale = (
        f"{tier} ({area_km2:.1f} km², {auv_hr:.1f} h AUV SSS): captures {100.0 * poc:.1f}% POC "
        f"at mean POD {mean_pod:.2f} (POS {100.0 * pos:.1f}%); seabed {depth_min:.0f}–{depth_max:.0f} m "
        f"(median {depth_med:.0f} m, slope {slope_med:.1f}°); public multibeam coverage {mb_pct:.1f}%."
    )
    return name, rationale


def _build_local_aeqd_transformers(center_lat: float, center_lon: float) -> tuple[Transformer, Transformer]:
    """Build exact local meter-scale Azimuthal Equidistant transformers with zero meridian rotation."""
    aeqd = CRS.from_proj4(
        f"+proj=aeqd +lat_0={center_lat:.8f} +lon_0={center_lon:.8f} +datum=WGS84 +units=m +no_defs"
    )
    wgs84 = CRS.from_epsg(4326)
    return (
        Transformer.from_crs(wgs84, aeqd, always_xy=True),
        Transformer.from_crs(aeqd, wgs84, always_xy=True),
    )


def _generate_contour_parallel_tracks(
    box_row: pd.Series,
    bathy: BathymetryGrid,
    spacing_m: float = AUV_EFFECTIVE_SWATH_M,
) -> list[dict]:
    """Generate contour-parallel boustrophedon (lawnmower) sonar survey lines for one priority box."""
    lat_min = float(box_row["lat_min"])
    lat_max = float(box_row["lat_max"])
    lon_min = float(box_row["lon_min"])
    lon_max = float(box_row["lon_max"])
    center_lat = float(box_row["center_lat"])
    center_lon = float(box_row["center_lon"])
    tier = str(box_row["tier"])

    # Compute local mean bathymetric gradient (dz/dx_east, dz/dy_north) over ocean cells inside box
    lat_idx = np.where((bathy.lats >= lat_min) & (bathy.lats <= lat_max))[0]
    lon_idx = np.where((bathy.lons >= lon_min) & (bathy.lons <= lon_max))[0]

    gx, gy = 0.0, 0.0
    if len(lat_idx) >= 3 and len(lon_idx) >= 3:
        z_sub = bathy.z_m[np.ix_(lat_idx, lon_idx)]
        _, _, dx_rows_all = _compute_cell_spacing_m(bathy.lats, bathy.lons)
        dx_rows_sub = dx_rows_all[lat_idx]
        dz_dy, dz_dx_idx = np.gradient(z_sub, bathy.dy_m, 1.0)
        dz_dx = dz_dx_idx / dx_rows_sub[:, None]
        ocean_sub = z_sub < 0.0
        if ocean_sub.any():
            gx = float(np.nanmedian(dz_dx[ocean_sub]))
            gy = float(np.nanmedian(dz_dy[ocean_sub]))

    grad_mag = float(np.hypot(gx, gy))
    if grad_mag < 1e-6:
        # Flat seabed fallback: run East-West lines
        n_hat = np.array([0.0, 1.0], dtype=np.float64)
        t_hat = np.array([1.0, 0.0], dtype=np.float64)
    else:
        n_hat = np.array([gx / grad_mag, gy / grad_mag], dtype=np.float64)
        # Contour-parallel unit vector strictly perpendicular to bathymetric gradient
        t_hat = np.array([-n_hat[1], n_hat[0]], dtype=np.float64)
        if t_hat[0] < 0.0 or (abs(t_hat[0]) < 1e-9 and t_hat[1] < 0.0):
            t_hat = -t_hat

    contour_heading_deg = float(np.rad2deg(np.arctan2(t_hat[0], t_hat[1])) % 180.0)
    grad_azimuth_deg = float(np.rad2deg(np.arctan2(n_hat[0], n_hat[1])) % 360.0)

    to_m, from_m = _build_local_aeqd_transformers(center_lat, center_lon)
    corners_ll = [
        (lon_min, lat_min),
        (lon_max, lat_min),
        (lon_max, lat_max),
        (lon_min, lat_max),
    ]
    corners_xy = np.array([to_m.transform(lo, la) for lo, la in corners_ll], dtype=np.float64)
    poly_xy = Polygon(corners_xy)

    n_proj = corners_xy @ n_hat
    t_proj = corners_xy @ t_hat
    n_min, n_max = float(n_proj.min()), float(n_proj.max())
    t_min, t_max = float(t_proj.min()), float(t_proj.max())

    # Step across contour normal at exact spacing_m (240 m effective swath)
    span_n = n_max - n_min
    if span_n <= spacing_m:
        n_offsets = np.array([0.5 * (n_min + n_max)], dtype=np.float64)
    else:
        n_offsets = np.arange(n_min + 0.5 * spacing_m, n_max - 0.25 * spacing_m, spacing_m)

    t_pad = max(1000.0, 0.2 * (t_max - t_min))
    features: list[dict] = []
    line_num = 0
    tier_tag = tier.replace(" ", "")

    for off in n_offsets:
        p0 = off * n_hat + (t_min - t_pad) * t_hat
        p1 = off * n_hat + (t_max + t_pad) * t_hat
        clipped = poly_xy.intersection(LineString([p0, p1]))
        if clipped.is_empty:
            continue

        if isinstance(clipped, LineString):
            segs = [clipped]
        elif isinstance(clipped, MultiLineString):
            segs = list(clipped.geoms)
        else:
            continue

        for seg in segs:
            if seg.length < 150.0:
                continue
            coords = list(seg.coords)
            # Ensure base orientation aligns with +t_hat, then alternate for lawnmower
            v = np.array(coords[-1]) - np.array(coords[0])
            if float(np.dot(v, t_hat)) < 0.0:
                coords = coords[::-1]

            next_num = line_num + 1
            if next_num % 2 == 0:
                coords = coords[::-1]
                direction = "reverse"
                line_hdg = (contour_heading_deg + 180.0) % 360.0
            else:
                direction = "forward"
                line_hdg = contour_heading_deg

            lon0, lat0 = from_m.transform(coords[0][0], coords[0][1])
            lon1, lat1 = from_m.transform(coords[-1][0], coords[-1][1])

            # Sample along trackline to guarantee strictly navigable ocean water
            n_samp = max(15, int(np.ceil(seg.length / 100.0)) + 1)
            s_lats = np.linspace(lat0, lat1, n_samp)
            s_lons = np.linspace(lon0, lon1, n_samp)
            s_depths = bathy.depth_m(s_lats, s_lons)
            ocean_ok = np.isfinite(s_depths) & (s_depths >= MIN_SEARCH_DEPTH_M)
            if not ocean_ok.any():
                continue
            if not ocean_ok.all():
                # Trim endpoints to longest contiguous navigable ocean span
                idx_ok = np.where(ocean_ok)[0]
                splits = np.where(np.diff(idx_ok) > 1)[0] + 1
                runs = np.split(idx_ok, splits)
                best_run = max(runs, key=len)
                if len(best_run) < 2:
                    continue
                lat0, lon0 = float(s_lats[best_run[0]]), float(s_lons[best_run[0]])
                lat1, lon1 = float(s_lats[best_run[-1]]), float(s_lons[best_run[-1]])
                s_depths = s_depths[best_run]
                seg_len_km, _ = geodesic_km(lat0, lon0, lat1, lon1)
                if seg_len_km < 0.15:
                    continue
            else:
                seg_len_km = float(seg.length / 1000.0)

            line_num = next_num
            mean_depth = float(np.nanmean(s_depths))

            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "tier": tier,
                        "line_id": f"{tier_tag}_L{line_num:02d}",
                        "line_number": int(line_num),
                        "direction": direction,
                        "line_heading_deg": round(float(line_hdg), 2),
                        "contour_heading_deg": round(float(contour_heading_deg), 2),
                        "bathymetric_gradient_az_deg": round(float(grad_azimuth_deg), 2),
                        "spacing_m": float(spacing_m),
                        "length_km": round(float(seg_len_km), 4),
                        "mean_depth_m": round(mean_depth, 1),
                        "start_lat": round(float(lat0), 6),
                        "start_lon": round(float(lon0), 6),
                        "end_lat": round(float(lat1), 6),
                        "end_lon": round(float(lon1), 6),
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [round(float(lon0), 6), round(float(lat0), 6)],
                            [round(float(lon1), 6), round(float(lat1), 6)],
                        ],
                    },
                }
            )
    return features


def _build_gpx_xml(boxes_df: pd.DataFrame, tracks_geojson: dict) -> str:
    """Build valid GPX 1.1 XML containing Tier 1A/1B box corners and survey route waypoints."""
    ns = "http://www.topografix.com/GPX/1/1"
    ET.register_namespace("", ns)
    gpx = ET.Element(
        f"{{{ns}}}gpx",
        attrib={
            "version": "1.1",
            "creator": "ARA Guarani Forensic Sonar Search Planner",
        },
    )

    priority_boxes = boxes_df.iloc[: min(2, len(boxes_df))]
    meta = ET.SubElement(gpx, f"{{{ns}}}metadata")
    ET.SubElement(meta, f"{{{ns}}}name").text = "ARA Guarani (R-7) Priority Sonar Search Plan (Tier 1A & 1B)"
    ET.SubElement(meta, f"{{{ns}}}desc").text = (
        "Contour-parallel 300 m swath (240 m effective) AUV/towed side-scan sonar survey boxes "
        "and boustrophedon route waypoints for ARA Guarani (lost 15 Oct 1958)."
    )
    if len(priority_boxes):
        ET.SubElement(
            meta,
            f"{{{ns}}}bounds",
            attrib={
                "minlat": f"{priority_boxes['lat_min'].min():.6f}",
                "minlon": f"{priority_boxes['lon_min'].min():.6f}",
                "maxlat": f"{priority_boxes['lat_max'].max():.6f}",
                "maxlon": f"{priority_boxes['lon_max'].max():.6f}",
            },
        )

    # Box corner & center waypoints for Tier 1A & Tier 1B
    for _, row in priority_boxes.iterrows():
        tier = str(row["tier"])
        tag = tier.replace(" ", "")
        corners = [
            ("SW", float(row["lat_min"]), float(row["lon_min"])),
            ("SE", float(row["lat_min"]), float(row["lon_max"])),
            ("NE", float(row["lat_max"]), float(row["lon_max"])),
            ("NW", float(row["lat_max"]), float(row["lon_min"])),
            ("CTR", float(row["center_lat"]), float(row["center_lon"])),
        ]
        for corner_code, la, lo in corners:
            wpt = ET.SubElement(
                gpx,
                f"{{{ns}}}wpt",
                attrib={"lat": f"{la:.6f}", "lon": f"{lo:.6f}"},
            )
            ET.SubElement(wpt, f"{{{ns}}}name").text = f"{tag}_{corner_code}"
            ET.SubElement(wpt, f"{{{ns}}}desc").text = (
                f"{tier} {corner_code} ({row['name']}); median depth {row['depth_median_m']:.0f} m"
            )
            ET.SubElement(wpt, f"{{{ns}}}sym").text = "Waypoint" if corner_code != "CTR" else "Flag, Blue"

    # Lawnmower survey routes grouped by tier
    tracks_by_tier: dict[str, list[dict]] = {}
    for feat in tracks_geojson.get("features", []):
        t = str(feat["properties"]["tier"])
        tracks_by_tier.setdefault(t, []).append(feat)

    for _, row in priority_boxes.iterrows():
        tier = str(row["tier"])
        feats = tracks_by_tier.get(tier, [])
        if not feats:
            continue
        rte = ET.SubElement(gpx, f"{{{ns}}}rte")
        ET.SubElement(rte, f"{{{ns}}}name").text = f"{tier} Contour-Parallel Sonar Survey Route"
        ET.SubElement(rte, f"{{{ns}}}desc").text = (
            f"{len(feats)} lines at {AUV_EFFECTIVE_SWATH_M:.0f} m effective spacing; "
            f"heading {feats[0]['properties']['contour_heading_deg']:.1f}°T; "
            f"AUV effort ~{row['auv_survey_hours']:.1f} h"
        )
        for feat in feats:
            props = feat["properties"]
            coords = feat["geometry"]["coordinates"]
            lid = props["line_id"]
            for pt_tag, (lo, la) in (("S", coords[0]), ("E", coords[-1])):
                rtept = ET.SubElement(
                    rte,
                    f"{{{ns}}}rtept",
                    attrib={"lat": f"{la:.6f}", "lon": f"{lo:.6f}"},
                )
                ET.SubElement(rtept, f"{{{ns}}}name").text = f"{lid}_{pt_tag}"
                ET.SubElement(rtept, f"{{{ns}}}desc").text = (
                    f"{lid} ({props['direction']}, hdg {props['line_heading_deg']:.1f}°T, "
                    f"depth ~{props['mean_depth_m']:.0f} m)"
                )

    raw_xml = ET.tostring(gpx, encoding="utf-8")
    parsed = minidom.parseString(raw_xml)
    return parsed.toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def design_priority_sonar_boxes(
    lats: np.ndarray,
    lons: np.ndarray,
    prob_grid: np.ndarray,
    bathy: BathymetryGrid,
    sensor: str = "auv_sss_300m",
    n_boxes: int = 4,
) -> tuple[pd.DataFrame, dict, dict, str]:
    """Greedily extract ``n_boxes`` non-overlapping ocean sonar boxes maximizing POS / effort_hours.

    Returns ``(boxes_df, boxes_geojson, tracks_geojson, gpx_xml)``.
    """
    aligned = _align_to_prob_grid(lats, lons, prob_grid, bathy, sensor)
    lats_arr = aligned["lats"]
    lons_arr = aligned["lons"]
    p = aligned["prob"]
    pod = aligned["pod"]
    depth = aligned["depth"]
    slope = aligned["slope"]
    is_ocean = aligned["is_ocean"]
    strict_ocean = aligned["strict_ocean"]
    searchable = aligned["searchable"]
    mb = aligned["multibeam"]
    area_km2 = aligned["area_km2"]
    effort_hr = aligned["effort_hr"]
    auv_hr = aligned["auv_hr"]
    mbes_hr = aligned["mbes_hr"]

    ny, nx = p.shape
    dx_m, dy_m, _ = _compute_cell_spacing_m(lats_arr, lons_arr)
    grid_h_km = (ny * dy_m) / 1000.0
    grid_w_km = (nx * dx_m) / 1000.0

    # Target ~250 m candidate-anchor stride for fast exact summed-area optimization
    step_r = max(1, int(round(250.0 / max(dy_m, 1.0))))
    step_c = max(1, int(round(250.0 / max(dx_m, 1.0))))

    # Build candidate pixel dimensions (h_px, w_px) for 18-45 km² blocks
    min_box_area_km2 = 18.0
    max_box_area_km2 = 45.0
    shapes_px: list[tuple[int, int]] = []
    seen_shapes: set[tuple[int, int]] = set()
    for h_km, w_km in CANDIDATE_BOX_SHAPES_KM:
        h_px = max(2, int(round(h_km * 1000.0 / dy_m)))
        w_px = max(2, int(round(w_km * 1000.0 / dx_m)))
        if h_px <= ny and w_px <= nx and (h_px, w_px) not in seen_shapes:
            seen_shapes.add((h_px, w_px))
            shapes_px.append((h_px, w_px))

    # Graceful fallback if called on an unusually small synthetic test domain
    if not shapes_px:
        h_px = max(2, ny // 3)
        w_px = max(2, nx // 3)
        shapes_px = [(h_px, w_px)]
        min_box_area_km2 = 0.0
        max_box_area_km2 = max(45.0, grid_h_km * grid_w_km)

    pos_cell = np.where(searchable, p * pod, 0.0)
    ocean_area_cell = np.where(is_ocean, area_km2, 0.0)
    land_cell = (~strict_ocean).astype(np.float64)
    unsearchable_cell = (~searchable).astype(np.float64)

    sat_pos = _summed_area_table(pos_cell)
    sat_effort = _summed_area_table(effort_hr)
    sat_ocean_area = _summed_area_table(ocean_area_cell)
    sat_total_area = _summed_area_table(area_km2)
    sat_land = _summed_area_table(land_cell)
    sat_unsearchable = _summed_area_table(unsearchable_cell)

    used = np.zeros((ny, nx), dtype=bool)
    tier_labels = list(DEFAULT_TIERS) + [f"Tier {k}" for k in range(4, max(4, n_boxes + 1))]
    selected_rows: list[dict] = []
    box_features: list[dict] = []

    for box_idx in range(n_boxes):
        sat_used = _summed_area_table(used.astype(np.float64))
        best_score = -1.0
        best_rect: tuple[int, int, int, int] | None = None

        # Pass 1: strictly 100% searchable ocean cells inside rectangle (zero land overlap)
        # Pass 2 (fallback only if coastal domain lacks land-free candidates): allow >=80% ocean
        for allow_coastal_clip in (False, True):
            for h_px, w_px in shapes_px:
                used_sum = _box_sum_grid(sat_used, h_px, w_px, step_r, step_c)
                ocean_a = _box_sum_grid(sat_ocean_area, h_px, w_px, step_r, step_c)
                tot_a = _box_sum_grid(sat_total_area, h_px, w_px, step_r, step_c)
                eff = _box_sum_grid(sat_effort, h_px, w_px, step_r, step_c)
                pos_s = _box_sum_grid(sat_pos, h_px, w_px, step_r, step_c)

                valid = (
                    (used_sum < 0.5)
                    & (eff > 1e-9)
                    & (pos_s > 0.0)
                    & (ocean_a >= min_box_area_km2)
                    & (ocean_a <= max_box_area_km2)
                )
                if not allow_coastal_clip:
                    land_s = _box_sum_grid(sat_land, h_px, w_px, step_r, step_c)
                    unsearch_s = _box_sum_grid(sat_unsearchable, h_px, w_px, step_r, step_c)
                    valid &= (land_s < 0.5) & (unsearch_s < 0.5)
                else:
                    valid &= ocean_a >= 0.80 * tot_a

                if not valid.any():
                    continue

                scores = np.where(valid, pos_s / np.maximum(eff, 1e-12), -1.0)
                flat_best = int(np.argmax(scores))
                cand_score = float(scores.ravel()[flat_best])
                if cand_score > best_score:
                    ir, ic = np.unravel_index(flat_best, scores.shape)
                    r0 = int(ir * step_r)
                    c0 = int(ic * step_c)
                    best_score = cand_score
                    best_rect = (r0, r0 + h_px, c0, c0 + w_px)

            if best_rect is not None:
                break

        if best_rect is None:
            break

        r0, r1, c0, c1 = best_rect
        used[r0:r1, c0:c1] = True

        # Exact cell-edge geographic bounds (half-cell expansion so adjacent non-overlapping
        # index slices share clean borders without overlapping polygons)
        dlat_lo = 0.5 * (lats_arr[r0] - lats_arr[r0 - 1]) if r0 > 0 else 0.5 * (lats_arr[1] - lats_arr[0])
        dlat_hi = 0.5 * (lats_arr[r1] - lats_arr[r1 - 1]) if r1 < ny else 0.5 * (lats_arr[-1] - lats_arr[-2])
        dlon_lo = 0.5 * (lons_arr[c0] - lons_arr[c0 - 1]) if c0 > 0 else 0.5 * (lons_arr[1] - lons_arr[0])
        dlon_hi = 0.5 * (lons_arr[c1] - lons_arr[c1 - 1]) if c1 < nx else 0.5 * (lons_arr[-1] - lons_arr[-2])

        lat_min = float(lats_arr[r0] - dlat_lo)
        lat_max = float(lats_arr[r1 - 1] + dlat_hi)
        lon_min = float(lons_arr[c0] - dlon_lo)
        lon_max = float(lons_arr[c1 - 1] + dlon_hi)
        center_lat = 0.5 * (lat_min + lat_max)
        center_lon = 0.5 * (lon_min + lon_max)

        # Compute exact probability & effort stats over the selected cells
        sub_ocean = is_ocean[r0:r1, c0:c1]
        sub_p = p[r0:r1, c0:c1]
        sub_pod = pod[r0:r1, c0:c1]
        sub_area = area_km2[r0:r1, c0:c1]
        sub_auv = auv_hr[r0:r1, c0:c1]
        sub_mbes = mbes_hr[r0:r1, c0:c1]

        box_ocean_area = float(sub_area[sub_ocean].sum())
        box_poc = float(sub_p[sub_ocean].sum())
        box_pos = float((sub_p * sub_pod)[sub_ocean].sum())
        box_mean_pod = (
            float(box_pos / box_poc)
            if box_poc > 1e-15
            else float((sub_pod * sub_area)[sub_ocean].sum() / max(box_ocean_area, 1e-12))
        )
        box_trackline_km = float(box_ocean_area / (AUV_EFFECTIVE_SWATH_M / 1000.0))
        box_auv_hours = float(sub_auv[sub_ocean].sum())
        box_mbes_hours = float(sub_mbes[sub_ocean].sum())

        # Compute high-resolution bathymetric stats directly from ``bathy`` inside the box
        b_lat_m = (bathy.lats >= lat_min) & (bathy.lats <= lat_max)
        b_lon_m = (bathy.lons >= lon_min) & (bathy.lons <= lon_max)
        if b_lat_m.any() and b_lon_m.any():
            bz = bathy.z_m[np.ix_(b_lat_m, b_lon_m)]
            bs = bathy.slope_deg[np.ix_(b_lat_m, b_lon_m)]
            bo = bz < 0.0
            if bo.any():
                b_depths = -bz[bo]
                depth_min = float(np.min(b_depths))
                depth_med = float(np.median(b_depths))
                depth_max = float(np.max(b_depths))
                slope_med = float(np.median(bs[bo]))
                if bathy.multibeam_mask is not None:
                    bmb = bathy.multibeam_mask[np.ix_(b_lat_m, b_lon_m)] & bo
                    mb_pct = float(100.0 * bmb.sum() / bo.sum())
                else:
                    mb_pct = 0.0
            else:
                depth_min = depth_med = depth_max = slope_med = mb_pct = 0.0
        else:
            d_sub = depth[r0:r1, c0:c1][sub_ocean]
            s_sub = slope[r0:r1, c0:c1][sub_ocean]
            depth_min = float(np.nanmin(d_sub))
            depth_med = float(np.nanmedian(d_sub))
            depth_max = float(np.nanmax(d_sub))
            slope_med = float(np.nanmedian(s_sub))
            mb_pct = float(100.0 * mb[r0:r1, c0:c1][sub_ocean].mean())

        tier = tier_labels[box_idx]
        name, rationale = _describe_box_name_and_rationale(
            tier=tier,
            center_lat=center_lat,
            center_lon=center_lon,
            depth_min=depth_min,
            depth_med=depth_med,
            depth_max=depth_max,
            slope_med=slope_med,
            mb_pct=mb_pct,
            poc=box_poc,
            mean_pod=box_mean_pod,
            pos=box_pos,
            auv_hr=box_auv_hours,
            area_km2=box_ocean_area,
        )

        row_dict = {
            "tier": tier,
            "name": name,
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lon_min": lon_min,
            "lon_max": lon_max,
            "center_lat": center_lat,
            "center_lon": center_lon,
            "ocean_area_km2": box_ocean_area,
            "depth_min_m": depth_min,
            "depth_median_m": depth_med,
            "depth_max_m": depth_max,
            "slope_median_deg": slope_med,
            "multibeam_mapped_pct": mb_pct,
            "poc": box_poc,
            "mean_pod": box_mean_pod,
            "pos": box_pos,
            "trackline_km": box_trackline_km,
            "auv_survey_hours": box_auv_hours,
            "ship_mbes_hours": box_mbes_hours,
            "rationale": rationale,
        }
        selected_rows.append(row_dict)

        # RFC 7946 counter-clockwise exterior ring [lon, lat]
        ring = [
            [round(lon_min, 6), round(lat_min, 6)],
            [round(lon_max, 6), round(lat_min, 6)],
            [round(lon_max, 6), round(lat_max, 6)],
            [round(lon_min, 6), round(lat_max, 6)],
            [round(lon_min, 6), round(lat_min, 6)],
        ]
        props = {
            k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
            for k, v in row_dict.items()
        }
        box_features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
            }
        )

    box_cols = [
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
    boxes_df = pd.DataFrame(selected_rows, columns=box_cols)

    boxes_geojson = {
        "type": "FeatureCollection",
        "name": "ARA Guarani Priority Sonar Search Boxes",
        "features": box_features,
    }

    # Generate contour-parallel lawnmower survey tracks for Tier 1A & Tier 1B
    track_features: list[dict] = []
    for _, row in boxes_df.iloc[: min(2, len(boxes_df))].iterrows():
        track_features.extend(_generate_contour_parallel_tracks(row, bathy, spacing_m=AUV_EFFECTIVE_SWATH_M))

    tracks_geojson = {
        "type": "FeatureCollection",
        "name": "ARA Guarani Tier 1A & 1B Contour-Parallel Sonar Survey Lines",
        "features": track_features,
    }

    gpx_xml = _build_gpx_xml(boxes_df, tracks_geojson)
    return boxes_df, boxes_geojson, tracks_geojson, gpx_xml


if __name__ == "__main__":
    from bathymetry import load_gmrt

    print("Running standalone sonar_plan.py smoke check on real GMRT priority bathymetry...")
    b_pri = load_gmrt("priority")

    # Build a synthetic bimodal test posterior (0.75 weight on Cabo Hall/CBS shelf, 0.25 on B.N.P. 62/919)
    lats_p = np.linspace(-55.28, -54.92, 160)
    lons_p = np.linspace(-65.90, -65.05, 220)
    LA, LO = np.meshgrid(lats_p, lons_p, indexing="ij")
    ch_lat, ch_lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0)
    bnp_lat, bnp_lon, _ = project_fix("cabo_buen_suceso", 161.0, 6.5, 0.0)

    def gauss_km(lat0: float, lon0: float, sig_km: float) -> np.ndarray:
        dy = (LA - lat0) * 111.32
        dx = (LO - lon0) * 111.32 * np.cos(np.deg2rad(lat0))
        return np.exp(-0.5 * (dx * dx + dy * dy) / (sig_km * sig_km))

    ocean_p = ~b_pri.is_land(LA, LO)
    prob = np.where(
        ocean_p,
        0.75 * gauss_km(ch_lat, ch_lon, 4.5) + 0.25 * gauss_km(bnp_lat, bnp_lon, 4.0),
        0.0,
    )
    prob /= prob.sum()

    curve_auv = compute_optimal_search_curve(lats_p, lons_p, prob, b_pri, sensor="auv_sss_300m")
    curve_mbes = compute_optimal_search_curve(lats_p, lons_p, prob, b_pri, sensor="ship_mbes")
    print(
        f"  AUV optimal curve: max POC={curve_auv['cumulative_poc'].iloc[-1]:.3f}, "
        f"max POS={curve_auv['cumulative_pos'].iloc[-1]:.3f}, rows={len(curve_auv)}"
    )
    print(
        f"  MBES optimal curve: max POC={curve_mbes['cumulative_poc'].iloc[-1]:.3f}, "
        f"max POS={curve_mbes['cumulative_pos'].iloc[-1]:.3f}, rows={len(curve_mbes)}"
    )

    boxes_df, boxes_gj, tracks_gj, gpx = design_priority_sonar_boxes(
        lats_p, lons_p, prob, b_pri, sensor="auv_sss_300m", n_boxes=4
    )
    print("\n=== Synthetic Bimodal Test Priority Boxes ===")
    print(
        boxes_df[
            [
                "tier",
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
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        f"\n  GeoJSON boxes: {len(boxes_gj['features'])}, "
        f"Tier 1A/1B survey tracks: {len(tracks_gj['features'])}, "
        f"GPX length: {len(gpx)} chars"
    )
