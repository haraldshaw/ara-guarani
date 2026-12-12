"""Multi-evidence Bayesian wreck posterior synthesis and sensitivity analysis for ARA Guaraní (R-7).

Anti-circularity design:
The primary recommended posterior (`scenario_C_consensus`) combines ONLY independent physical
and contemporaneous observational evidence:
  1. Forward 3-regime vessel drift + terminal sinking prior initialized from the final
     truncated radio contact (`7 nm S of Cabo Hall`, 1958-10-15T14:35Z) under 1958
     observation-calibrated storm winds, NOAA GDP October currents/eddies, and peak spring tides.
  2. Buoyant seabed Bunker C seepage likelihood (`8 nm SW of Cabo Buen Suceso`, Oct 19).
  3. Floating wooden debris stranding likelihood (*ARA Diaguita* Oct 19 recovery on Isla de los Estados).
  4. Real GMRT bathymetric ocean mask (zero probability on land and <15 m searched coastal surf).

The official Argentine Navy memorial point (`B.N.P. 62/919`, Mv. 161° of Cabo Buen Suceso, 6.5 nm)
is strictly withheld from `scenario_C_consensus` so we can evaluate independently where it lands
inside our physics-driven credible contours, and then test its impact explicitly in `scenario_D_with_bnp161`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

try:
    from bathymetry import BathymetryGrid, load_gmrt
    from data_catalog import LANDMARKS, NM_TO_M
    from drift import (
        MIN_INIT_OCEAN_DEPTH_M,
        METERS_PER_DEG_LAT,
        seepage_oil_likelihood_grid,
        simulate_debris_isla_estados,
        simulate_surface_oil_96hr,
        simulate_vessel_drift,
        summarize_oil_96hr,
        weathering_curve_table,
    )
    from geodesy import geodesic_km, ppigrf_declination, project_fix
    from metocean import (
        ERA5WindField,
        OceanCurrentField,
        TidalStreamModel,
        empirical_drifter_validation,
    )
except ImportError:  # pragma: no cover
    from .bathymetry import BathymetryGrid, load_gmrt
    from .data_catalog import LANDMARKS, NM_TO_M
    from .drift import (
        MIN_INIT_OCEAN_DEPTH_M,
        METERS_PER_DEG_LAT,
        seepage_oil_likelihood_grid,
        simulate_debris_isla_estados,
        simulate_surface_oil_96hr,
        simulate_vessel_drift,
        summarize_oil_96hr,
        weathering_curve_table,
    )
    from .geodesy import geodesic_km, ppigrf_declination, project_fix
    from .metocean import (
        ERA5WindField,
        OceanCurrentField,
        TidalStreamModel,
        empirical_drifter_validation,
    )

# Evaluation grid over Cabo Hall – Cabo Buen Suceso – Estrecho de Le Maire (~300 m spacing)
POSTERIOR_LAT_MIN = -55.30
POSTERIOR_LAT_MAX = -54.88
POSTERIOR_LON_MIN = -65.95
POSTERIOR_LON_MAX = -64.95
POSTERIOR_NY = 155
POSTERIOR_NX = 215


def make_posterior_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return regular ascending `(grid_lats, grid_lons)` over the priority casualty corridor."""
    lats = np.linspace(POSTERIOR_LAT_MIN, POSTERIOR_LAT_MAX, POSTERIOR_NY, dtype=np.float64)
    lons = np.linspace(POSTERIOR_LON_MIN, POSTERIOR_LON_MAX, POSTERIOR_NX, dtype=np.float64)
    return lats, lons


def grid_cell_metrics(grid_lats: np.ndarray, grid_lons: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return `(dy_m, dx_m_mid, cell_area_km2_2d)` on the regular lat/lon grid."""
    dlat = float(grid_lats[1] - grid_lats[0])
    dlon = float(grid_lons[1] - grid_lons[0])
    dy_m = dlat * METERS_PER_DEG_LAT
    lat_mid = 0.5 * (float(grid_lats[0]) + float(grid_lats[-1]))
    dx_m_mid = dlon * METERS_PER_DEG_LAT * float(np.cos(np.deg2rad(lat_mid)))
    dx_row_m = dlon * METERS_PER_DEG_LAT * np.cos(np.deg2rad(grid_lats))
    area_km2 = (dy_m * dx_row_m[:, None] / 1e6) * np.ones((len(grid_lats), len(grid_lons)), dtype=np.float64)
    return dy_m, dx_m_mid, area_km2


def ocean_mask_on_grid(
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    bathy_priority: BathymetryGrid,
    min_depth_m: float = MIN_INIT_OCEAN_DEPTH_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ocean_mask, depth_2d)` strictly excluding land and shallow searched surf."""
    la2d, lo2d = np.meshgrid(grid_lats, grid_lons, indexing="ij")
    depth_2d = bathy_priority.depth_m(la2d, lo2d)
    land_2d = bathy_priority.is_land(la2d, lo2d)
    ocean_mask = (~land_2d) & np.isfinite(depth_2d) & (depth_2d >= float(min_depth_m))
    return ocean_mask, depth_2d


def particles_to_kde_grid(
    seabed_lats: np.ndarray,
    seabed_lons: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    ocean_mask: np.ndarray,
    bw_km: float = 2.0,
) -> np.ndarray:
    """Convert simulated seabed particle coordinates into a smooth normalized ocean KDE grid."""
    dlat = float(grid_lats[1] - grid_lats[0])
    dlon = float(grid_lons[1] - grid_lons[0])
    lat_edges = np.concatenate(
        [[grid_lats[0] - 0.5 * dlat], 0.5 * (grid_lats[:-1] + grid_lats[1:]), [grid_lats[-1] + 0.5 * dlat]]
    )
    lon_edges = np.concatenate(
        [[grid_lons[0] - 0.5 * dlon], 0.5 * (grid_lons[:-1] + grid_lons[1:]), [grid_lons[-1] + 0.5 * dlon]]
    )
    hist, _, _ = np.histogram2d(seabed_lats, seabed_lons, bins=[lat_edges, lon_edges])
    dy_m, dx_m, _ = grid_cell_metrics(grid_lats, grid_lons)
    sig_y = (float(bw_km) * 1000.0) / dy_m
    sig_x = (float(bw_km) * 1000.0) / dx_m

    smooth = gaussian_filter(hist.astype(np.float64), sigma=(sig_y, sig_x), mode="constant", cval=0.0)
    smooth = np.where(ocean_mask, np.maximum(smooth, 0.0), 0.0)
    total = float(smooth.sum())
    if total <= 0.0:
        raise ValueError("Particle KDE has zero probability mass inside the ocean mask.")
    return smooth / total


def gaussian_point_likelihood(
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    ocean_mask: np.ndarray,
    target_lat: float,
    target_lon: float,
    sigma_km: float = 4.5,
) -> np.ndarray:
    """Normalized isotropic Gaussian spatial likelihood centered at `(target_lat, target_lon)`."""
    la2d, lo2d = np.meshgrid(grid_lats, grid_lons, indexing="ij")
    cos_t = float(np.cos(np.deg2rad(target_lat)))
    dy_km = (la2d - target_lat) * 111.32
    dx_km = (lo2d - target_lon) * (111.32 * cos_t)
    lik = np.exp(-0.5 * (dx_km * dx_km + dy_km * dy_km) / (float(sigma_km) ** 2))
    lik = np.where(ocean_mask, lik, 0.0)
    mx = float(lik.max())
    return lik / mx if mx > 0.0 else lik


def combine_posterior(
    prior_grid: np.ndarray,
    ocean_mask: np.ndarray,
    likelihoods: list[tuple[np.ndarray, float]],
) -> np.ndarray:
    """Multiply normalized prior by tempered likelihood terms `(L_grid, weight_w)` where `0<=w<=1`.

    Tempered form `w * L + (1 - w) * 1.0` ensures a single uncertain observation (e.g. episodic
    seepage or partial debris stranding) concentrates probability without falsely zeroing out
    valid physical hypotheses.
    """
    prior_arr = np.asarray(prior_grid, dtype=np.float64)
    if not np.all(np.isfinite(prior_arr)):
        raise ValueError("prior_grid must contain only finite values")
    post = np.where(ocean_mask, np.maximum(prior_arr, 0.0), 0.0).astype(np.float64)
    for lik, w in likelihoods:
        wf = float(w)
        if not np.isfinite(wf) or not (0.0 <= wf <= 1.0):
            raise ValueError(f"Likelihood weight must satisfy 0 <= w <= 1, got {wf}")
        lik_arr = np.asarray(lik, dtype=np.float64)
        if not np.all(np.isfinite(lik_arr)):
            raise ValueError("likelihood grid must contain only finite values")
        lik_norm = np.clip(lik_arr, 0.0, 1.0)
        post = post * (wf * lik_norm + (1.0 - wf))
    post = np.where(ocean_mask, post, 0.0)
    total = float(post.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Combined posterior has zero or non-finite mass.")
    return post / total


def hpd_level_map(prob_grid: np.ndarray) -> np.ndarray:
    """Return 2D array where each cell stores the smallest HPD credible mass containing it.

    A cell with value `0.42` belongs to the 50% (and 80%, 90%, 95%) Highest Posterior Density region;
    a zero-probability cell receives `1.0`.
    """
    flat = prob_grid.ravel()
    order = np.argsort(flat)[::-1]
    cum = np.cumsum(flat[order])
    levels = np.ones_like(flat, dtype=np.float64)
    levels[order] = cum
    levels[flat <= 0.0] = 1.0
    return levels.reshape(prob_grid.shape)


def hpd_threshold(prob_grid: np.ndarray, mass: float) -> float:
    """Return probability density cutoff corresponding to the `mass` (e.g. 0.50, 0.90) HPD contour."""
    flat = np.sort(prob_grid.ravel())[::-1]
    cum = np.cumsum(flat)
    idx = int(np.searchsorted(cum, mass))
    idx = min(idx, len(flat) - 1)
    return float(flat[idx])


def _point_hpd_level(
    lat: float,
    lon: float,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    hpd_map: np.ndarray,
) -> float:
    i = int(np.argmin(np.abs(grid_lats - lat)))
    j = int(np.argmin(np.abs(grid_lons - lon)))
    return float(hpd_map[i, j])


def credible_region_stats(
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    prob_grid: np.ndarray,
    bathy_priority: BathymetryGrid,
    scenario_name: str = "",
) -> dict[str, Any]:
    """Compute MAP, posterior centroid, HPD areas, depth bands, multibeam overlap, and fix diagnostics."""
    la2d, lo2d = np.meshgrid(grid_lats, grid_lons, indexing="ij")
    _, _, area_km2 = grid_cell_metrics(grid_lats, grid_lons)
    depth_2d = bathy_priority.depth_m(la2d, lo2d)
    slope_2d = bathy_priority.slope_at(la2d, lo2d)
    mb_2d = bathy_priority.has_multibeam(la2d, lo2d)

    flat_idx = int(np.argmax(prob_grid))
    i_map, j_map = np.unravel_index(flat_idx, prob_grid.shape)
    map_lat = float(grid_lats[i_map])
    map_lon = float(grid_lons[j_map])
    map_depth = float(depth_2d[i_map, j_map])
    map_slope = float(slope_2d[i_map, j_map])

    mean_lat = float(np.sum(prob_grid * la2d))
    mean_lon = float(np.sum(prob_grid * lo2d))

    hpd = hpd_level_map(prob_grid)
    m50 = hpd <= 0.50
    m80 = hpd <= 0.80
    m90 = hpd <= 0.90
    m95 = hpd <= 0.95

    area_50 = float(area_km2[m50].sum())
    area_80 = float(area_km2[m80].sum())
    area_90 = float(area_km2[m90].sum())
    area_95 = float(area_km2[m95].sum())

    # Depth-band probabilities
    p_lt200 = float(prob_grid[depth_2d < 200.0].sum())
    p_200_500 = float(prob_grid[(depth_2d >= 200.0) & (depth_2d < 500.0)].sum())
    p_500_1000 = float(prob_grid[(depth_2d >= 500.0) & (depth_2d < 1000.0)].sum())
    p_gt1000 = float(prob_grid[depth_2d >= 1000.0].sum())

    # Weighted median depth
    valid = prob_grid > 0.0
    d_vals = depth_2d[valid]
    w_vals = prob_grid[valid]
    d_ord = np.argsort(d_vals)
    d_cum = np.cumsum(w_vals[d_ord])
    med_depth = float(d_vals[d_ord][min(int(np.searchsorted(d_cum, 0.50)), len(d_ord) - 1)])

    # Existing public multibeam coverage inside 50% and 90% credible zones
    mb_50_pct = float(100.0 * area_km2[m50 & mb_2d].sum() / max(area_50, 1e-9))
    mb_90_pct = float(100.0 * area_km2[m90 & mb_2d].sum() / max(area_90, 1e-9))

    # Reference archival points (True nautical)
    ch_lat, ch_lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0, NM_TO_M)
    oil_lat, oil_lon, _ = project_fix("cabo_buen_suceso", 225.0, 8.0, 0.0, NM_TO_M)
    bnp_lat, bnp_lon, _ = project_fix("cabo_buen_suceso", 161.0, 6.5, 0.0, NM_TO_M)

    d_map_ch, _ = geodesic_km(map_lat, map_lon, ch_lat, ch_lon)
    d_map_oil, _ = geodesic_km(map_lat, map_lon, oil_lat, oil_lon)
    d_map_bnp, _ = geodesic_km(map_lat, map_lon, bnp_lat, bnp_lon)

    return {
        "scenario": scenario_name,
        "map_lat": map_lat,
        "map_lon": map_lon,
        "map_depth_m": map_depth,
        "map_slope_deg": map_slope,
        "mean_lat": mean_lat,
        "mean_lon": mean_lon,
        "median_depth_m": med_depth,
        "area_50_km2": area_50,
        "area_80_km2": area_80,
        "area_90_km2": area_90,
        "area_95_km2": area_95,
        "p_shelf_lt200m": p_lt200,
        "p_upper_200_500m": p_200_500,
        "p_mid_500_1000m": p_500_1000,
        "p_deep_gt1000m": p_gt1000,
        "mb_mapped_50_pct": mb_50_pct,
        "mb_mapped_90_pct": mb_90_pct,
        "dist_map_to_cabo_hall_km": d_map_ch,
        "dist_map_to_oil_sw_km": d_map_oil,
        "dist_map_to_bnp161_km": d_map_bnp,
        "cabo_hall_hpd_level": _point_hpd_level(ch_lat, ch_lon, grid_lats, grid_lons, hpd),
        "oil_sw_hpd_level": _point_hpd_level(oil_lat, oil_lon, grid_lats, grid_lons, hpd),
        "bnp161_hpd_level": _point_hpd_level(bnp_lat, bnp_lon, grid_lats, grid_lons, hpd),
    }


def run_sensitivity_suite(
    era5: ERA5WindField | None = None,
    ocean: OceanCurrentField | None = None,
    tide: TidalStreamModel | None = None,
    bathy_regional: BathymetryGrid | None = None,
    bathy_priority: BathymetryGrid | None = None,
    bathy_wide: BathymetryGrid | None = None,
    n_vessel_particles: int = 12000,
    n_oil_particles: int = 4000,
    debris_per_cell: int = 20,
    seed: int = 19581015,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run the full multi-evidence Bayesian reconstruction, 96-hr oil test, and 10-case ablation matrix."""
    era5 = era5 or ERA5WindField()
    ocean = ocean or OceanCurrentField()
    tide = tide or TidalStreamModel()
    bathy_regional = bathy_regional or load_gmrt("regional")
    bathy_priority = bathy_priority or load_gmrt("priority")
    bathy_wide = bathy_wide or load_gmrt("wide")

    grid_lats, grid_lons = make_posterior_grid()
    ocean_mask, depth_2d = ocean_mask_on_grid(grid_lats, grid_lons, bathy_priority)

    # 1. Vessel forward drift ensembles
    vessel_cal = simulate_vessel_drift(
        era5, ocean, tide, bathy_regional,
        n_particles=n_vessel_particles, convention="true", wind_mode="calibrated", seed=seed,
    )
    vessel_raw = simulate_vessel_drift(
        era5, ocean, tide, bathy_regional,
        n_particles=max(6000, n_vessel_particles // 2), convention="true", wind_mode="era5_raw", seed=seed + 1,
    )
    vessel_mag = simulate_vessel_drift(
        era5, ocean, tide, bathy_regional,
        n_particles=max(6000, n_vessel_particles // 2), convention="1958_magnetic", wind_mode="calibrated", seed=seed + 2,
    )
    vessel_ext = simulate_vessel_drift(
        era5, ocean, tide, bathy_regional,
        n_particles=max(6000, n_vessel_particles // 2), convention="true", wind_mode="extreme_25x", seed=seed + 3,
    )

    # Non-grounded subsets for open-water seabed priors (shore patrols found no wreckage on Península Mitre)
    cal_open = vessel_cal[~vessel_cal["grounded"]]
    cal_rapid = cal_open[cal_open["regime"] == "rapid_flooding"]
    cal_drift = cal_open[cal_open["regime"] != "rapid_flooding"]
    raw_open = vessel_raw[~vessel_raw["grounded"]]
    mag_open = vessel_mag[~vessel_mag["grounded"]]
    ext_open = vessel_ext[~vessel_ext["grounded"]]

    prior_cal = particles_to_kde_grid(cal_open["seabed_lat"].to_numpy(), cal_open["seabed_lon"].to_numpy(), grid_lats, grid_lons, ocean_mask, bw_km=2.0)
    prior_rapid = particles_to_kde_grid(cal_rapid["seabed_lat"].to_numpy(), cal_rapid["seabed_lon"].to_numpy(), grid_lats, grid_lons, ocean_mask, bw_km=1.8)
    prior_drift = particles_to_kde_grid(cal_drift["seabed_lat"].to_numpy(), cal_drift["seabed_lon"].to_numpy(), grid_lats, grid_lons, ocean_mask, bw_km=2.2)
    prior_raw = particles_to_kde_grid(raw_open["seabed_lat"].to_numpy(), raw_open["seabed_lon"].to_numpy(), grid_lats, grid_lons, ocean_mask, bw_km=2.0)
    prior_mag = particles_to_kde_grid(mag_open["seabed_lat"].to_numpy(), mag_open["seabed_lon"].to_numpy(), grid_lats, grid_lons, ocean_mask, bw_km=2.0)
    prior_ext = particles_to_kde_grid(ext_open["seabed_lat"].to_numpy(), ext_open["seabed_lon"].to_numpy(), grid_lats, grid_lons, ocean_mask, bw_km=2.0)

    # 2. Seabed Bunker C seepage likelihoods (`8 nm SW CBS`, `8 nm 220° CBS`, plus broad tail for Scenario B)
    oil_sw_lat, oil_sw_lon, _ = project_fix("cabo_buen_suceso", 225.0, 8.0, 0.0, NM_TO_M)
    oil_220_lat, oil_220_lon, _ = project_fix("cabo_buen_suceso", 220.0, 8.0, 0.0, NM_TO_M)
    decl_cbs = ppigrf_declination(LANDMARKS["cabo_buen_suceso"].lon, LANDMARKS["cabo_buen_suceso"].lat)
    oil_sw_mag_lat, oil_sw_mag_lon, _ = project_fix("cabo_buen_suceso", 225.0, 8.0, decl_cbs, NM_TO_M)

    l_seep_sw = seepage_oil_likelihood_grid(ocean, era5, bathy_priority, grid_lats, grid_lons, oil_sw_lat, oil_sw_lon, target_sigma_km=3.5)
    l_seep_broad = seepage_oil_likelihood_grid(ocean, era5, bathy_priority, grid_lats, grid_lons, oil_sw_lat, oil_sw_lon, target_sigma_km=6.5)
    l_seep_220 = seepage_oil_likelihood_grid(ocean, era5, bathy_priority, grid_lats, grid_lons, oil_220_lat, oil_220_lon, target_sigma_km=3.5)
    l_seep_mag = seepage_oil_likelihood_grid(ocean, era5, bathy_priority, grid_lats, grid_lons, oil_sw_mag_lat, oil_sw_mag_lon, target_sigma_km=3.5)

    # 3. Isla de los Estados wooden debris stranding likelihood (*ARA Diaguita* Oct 19 recovery)
    l_debris, debris_summary_df = simulate_debris_isla_estados(
        era5, ocean, tide, bathy_regional, grid_lats, grid_lons,
        n_per_cell=debris_per_cell, wind_mode="calibrated", seed=seed + 10,
    )
    # Normalize debris likelihood relative to corridor peak for clean tempered Bayes factor
    l_debris_norm = l_debris / max(float(l_debris.max()), 1e-9)

    # 4. Official Argentine Navy B.N.P. 62/919 likelihood (ONLY used in Scenario D — NEVER in Scenario C!)
    bnp_lat, bnp_lon, _ = project_fix("cabo_buen_suceso", 161.0, 6.5, 0.0, NM_TO_M)
    l_bnp161 = gaussian_point_likelihood(grid_lats, grid_lons, ocean_mask, bnp_lat, bnp_lon, sigma_km=4.5)

    # 5. Four core scenario posteriors
    post_A = combine_posterior(prior_rapid, ocean_mask, [(l_seep_sw, 0.85), (l_debris_norm, 0.70)])
    post_B = combine_posterior(prior_drift, ocean_mask, [(l_debris_norm, 0.75), (l_seep_broad, 0.40)])
    post_C = combine_posterior(prior_cal, ocean_mask, [(l_seep_sw, 0.85), (l_debris_norm, 0.70)])
    post_D = combine_posterior(post_C, ocean_mask, [(l_bnp161, 0.85)])

    # 6. Six sensitivity ablations
    post_abl_raw = combine_posterior(prior_raw, ocean_mask, [(l_seep_sw, 0.85), (l_debris_norm, 0.70)])
    post_abl_mag = combine_posterior(prior_mag, ocean_mask, [(l_seep_mag, 0.85), (l_debris_norm, 0.70)])
    post_abl_220 = combine_posterior(prior_cal, ocean_mask, [(l_seep_220, 0.85), (l_debris_norm, 0.70)])
    post_abl_noseep = combine_posterior(prior_cal, ocean_mask, [(l_debris_norm, 0.70)])
    post_abl_nodeb = combine_posterior(prior_cal, ocean_mask, [(l_seep_sw, 0.85)])
    post_abl_ext = combine_posterior(prior_ext, ocean_mask, [(l_seep_sw, 0.85), (l_debris_norm, 0.70)])

    all_scenarios: dict[str, np.ndarray] = {
        "scenario_A_rapid_founder": post_A,
        "scenario_B_crippled_drift": post_B,
        "scenario_C_consensus": post_C,
        "scenario_D_with_bnp161": post_D,
        "ablation_era5_raw": post_abl_raw,
        "ablation_1958_magnetic": post_abl_mag,
        "ablation_oil_220deg": post_abl_220,
        "ablation_no_seepage": post_abl_noseep,
        "ablation_no_debris": post_abl_nodeb,
        "ablation_extreme_25x": post_abl_ext,
    }

    stats_rows = [
        credible_region_stats(grid_lats, grid_lons, grid, bathy_priority, scenario_name=name)
        for name, grid in all_scenarios.items()
    ]
    scenarios_df = pd.DataFrame(stats_rows)

    # 7. 96-hour catastrophic Bunker C surface oil drift falsification test (`220 nm` Oct 19 report)
    oil_raw_df = simulate_surface_oil_96hr(era5, ocean, tide, bathy_wide, n_particles=n_oil_particles, wind_mode="era5_raw", seed=seed + 20)
    oil_cal_df = simulate_surface_oil_96hr(era5, ocean, tide, bathy_wide, n_particles=n_oil_particles, wind_mode="calibrated", seed=seed + 21)
    oil_ext_df = simulate_surface_oil_96hr(era5, ocean, tide, bathy_wide, n_particles=n_oil_particles, wind_mode="extreme_25x", seed=seed + 22)

    drifter_val_all = empirical_drifter_validation(gate_lat=-55.05, gate_lon=-65.45, radius_km=45.0, horizons_hr=(24, 48, 72, 96))

    oil_summary_rows = [
        summarize_oil_96hr(oil_raw_df, label="bunker_c_era5_raw_1.0x"),
        summarize_oil_96hr(oil_cal_df, label="bunker_c_obs_calibrated_2.08x"),
        summarize_oil_96hr(oil_ext_df, label="bunker_c_extreme_irigoin_2.5x"),
    ]
    d96_df = drifter_val_all[drifter_val_all["horizon_hr"] == 96]
    if len(d96_df) > 0:
        d_nm = d96_df["disp_nm"].to_numpy(dtype=np.float64)
        brg_rad = np.deg2rad(d96_df["bearing_deg"].to_numpy(dtype=np.float64))
        c_mean_brg = float(np.rad2deg(np.arctan2(np.mean(np.sin(brg_rad)), np.mean(np.cos(brg_rad)))) % 360.0)
        med_by_h = {
            h: float(drifter_val_all.loc[drifter_val_all["horizon_hr"] == h, "disp_nm"].median())
            for h in (24, 48, 72, 96)
        }
        oil_summary_rows.append(
            {
                "model": "real_noaa_gdp_drifters_current_only",
                "n_particles": int(len(d96_df)),
                "stranded_frac": 0.0,
                "median_24h_nm": med_by_h[24],
                "median_48h_nm": med_by_h[48],
                "median_72h_nm": med_by_h[72],
                "median_96h_nm": med_by_h[96],
                "mean_96h_nm": float(np.mean(d_nm)),
                "p10_96h_nm": float(np.percentile(d_nm, 10)),
                "p25_96h_nm": float(np.percentile(d_nm, 25)),
                "p75_96h_nm": float(np.percentile(d_nm, 75)),
                "p90_96h_nm": float(np.percentile(d_nm, 90)),
                "p95_96h_nm": float(np.percentile(d_nm, 95)),
                "max_96h_nm": float(np.max(d_nm)),
                "frac_exceeds_180nm": float(np.mean(d_nm >= 180.0)),
                "frac_exceeds_220nm": float(np.mean(d_nm >= 220.0)),
                "circ_mean_bearing_96h_deg": c_mean_brg,
                "ratio_to_220nm_archival": float(med_by_h[96] / 220.0),
            }
        )
    oil_96hr_summary_df = pd.DataFrame(oil_summary_rows)

    weathering_df = weathering_curve_table(sst_c=6.5, wind_ms=20.0)

    bundle = {
        "grid_lats": grid_lats,
        "grid_lons": grid_lons,
        "ocean_mask": ocean_mask,
        "depth_2d": depth_2d,
        "priors": {
            "calibrated": prior_cal,
            "rapid": prior_rapid,
            "drift": prior_drift,
            "era5_raw": prior_raw,
            "magnetic": prior_mag,
            "extreme_25x": prior_ext,
        },
        "likelihoods": {
            "seepage_sw": l_seep_sw,
            "seepage_220": l_seep_220,
            "debris_isla_estados": l_debris,
            "bnp161": l_bnp161,
        },
        "posteriors": all_scenarios,
        "vessel_particles_calibrated": vessel_cal,
        "oil_96hr_calibrated": oil_cal_df,
        "oil_96hr_raw": oil_raw_df,
        "oil_96hr_extreme": oil_ext_df,
        "debris_summary": debris_summary_df,
        "weathering": weathering_df,
        "stats_by_scenario": {row["scenario"]: row for row in stats_rows},
    }
    return bundle, scenarios_df, oil_96hr_summary_df


if __name__ == "__main__":
    bundle, scen_df, oil_df = run_sensitivity_suite()
    print("=== BAYESIAN SCENARIO & SENSITIVITY MATRIX ===")
    cols = [
        "scenario", "map_lat", "map_lon", "map_depth_m", "median_depth_m",
        "area_50_km2", "area_90_km2", "p_shelf_lt200m", "p_upper_200_500m",
        "mb_mapped_90_pct", "dist_map_to_cabo_hall_km", "dist_map_to_oil_sw_km",
        "dist_map_to_bnp161_km", "bnp161_hpd_level",
    ]
    print(scen_df[cols].round(3).to_string(index=False))
    print("\n=== 96-HOUR BUNKER C SURFACE OIL DRIFT VS 220 NM SIGHTING & REAL GDP DRIFTERS ===")
    print(oil_df.round(2).to_string(index=False))
    ds = bundle["debris_summary"]
    print(
        f"\n=== ISLA DE LOS ESTADOS DEBRIS STRANDING (ARA Diaguita Oct 19 constraint) ===\n"
        f"  Shelf corridor hit rate (any coast):  {100*ds.attrs['shelf_corridor_hit_rate_any']:.1f}%\n"
        f"  Shelf corridor hit rate (east coast): {100*ds.attrs['shelf_corridor_hit_rate_east']:.1f}%\n"
        f"  Isla Nueva sector hit rate (any):     {100*ds.attrs['isla_nueva_hit_rate_any']:.1f}%"
    )
    w96 = bundle["weathering"][bundle["weathering"]["age_hours"] == 96.0].iloc[0]
    print(
        f"\n=== 96-HOUR OIL WEATHERING AT 6.5 C ===\n"
        f"  Bunker C remaining surface mass: {100*w96['bunker_c_remaining_frac']:.1f}% (mousse volume {w96['bunker_c_mousse_volume_factor']:.2f}x)\n"
        f"  Light MGO diesel remaining mass: {100*w96['diesel_remaining_frac']:.1f}%"
    )
