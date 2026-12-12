"""Coupled vectorized Lagrangian hydrodynamics and forensic drift simulators for ARA Guaraní (R-7).

Implements deterministic (seeded RNG), fully vectorized Lagrangian particle tracking and
forensic physical models on real 1958 ERA5 winds, NOAA AOML GDP October currents/eddies,
M2+S2 Le Maire spring tides, and GMRT v4.3 bathymetry:

1. `bunker_c_weathering_fraction`: Comparative surface persistence model of heavy residual
   boiler oil (Bunker C / Navy Special Fuel Oil, 960 kg/m³) vs light marine diesel (MGO) in
   6.5 °C Subantarctic water (evaporation + breaking-wave dispersion + water-in-oil mousse).
2. `simulate_vessel_drift`: 3-regime vessel drift & terminal underwater sinking model
   (rapid flooding, extended disabled drift, crippled refuge headway) with uniform tidal-phase
   marginalization, Breivik & Allen (2008) tugboat leeway, Stokes drift, AR(1) eddy dispersion,
   and coastal grounding checks.
3. `simulate_surface_oil_96hr`: 96-hour Bunker C surface slick advection from the Cabo Hall–
   Cabo Buen Suceso shelf (Oct 15 15Z -> Oct 19 15Z) with Southern Hemisphere Ekman-left
   windage deflection, directly comparable to the archival 220 nm Oct 19 sighting and real
   NOAA GDP satellite drifters.
4. `simulate_debris_isla_estados`: Coarse-grid 96-hour high-windage wooden debris simulation
   quantifying the spatial likelihood of reaching Isla de los Estados (east vs west coast;
   ARA Diaguita Oct 19 recovery constraint).
5. `seepage_oil_likelihood_grid`: Buoyant seabed oil-droplet ascent plus 1–8 hr fresh surface
   slick advection likelihood field matching aerial oil slick sightings on Oct 18–19.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

try:
    from bathymetry import BathymetryGrid
    from data_catalog import ARA_GUARANI, KNOT_TO_MS, LANDMARKS, NM_TO_M
    from geodesy import GEOD, ppigrf_declination, project_fix
    from metocean import ERA5WindField, OceanCurrentField, TidalStreamModel
except ImportError:  # pragma: no cover
    from .bathymetry import BathymetryGrid
    from .data_catalog import ARA_GUARANI, KNOT_TO_MS, LANDMARKS, NM_TO_M
    from .geodesy import GEOD, ppigrf_declination, project_fix
    from .metocean import ERA5WindField, OceanCurrentField, TidalStreamModel

# Spherical degree-per-meter conversion constant
METERS_PER_DEG_LAT = 111320.0

# Canonical timestamps in hours since REF_EPOCH_UTC (1958-10-14T00:00Z)
T_LAST_CONTACT_HR = 38.0 + 35.0 / 60.0  # 1958-10-15T14:35Z (11:35 ART)
T_OIL_RELEASE_HR = 39.0                 # 1958-10-15T15:00Z
T_SIGHTING_OCT19_HR = 135.0             # 1958-10-19T15:00Z (96 hr post-casualty)

# Lagrangian integral timescale for AR(1) eddy velocity dispersion
DEFAULT_TL_HR = 6.0

# Surface Stokes drift coefficient (consistent with metocean.wave_and_hazard_metrics)
STOKES_WIND_COEF = 0.015

# Grounding threshold: ARA Guaraní full-load draft (4.80 m -> 5.0 m clearance)
GROUNDING_DEPTH_M = 5.0
MIN_INIT_OCEAN_DEPTH_M = 15.0

# Isla de los Estados geographic bounding box and east/west coast split meridian
ISLA_ESTADOS_LAT_MIN = -54.95
ISLA_ESTADOS_LAT_MAX = -54.65
ISLA_ESTADOS_LON_MIN = -64.85
ISLA_ESTADOS_LON_MAX = -63.65
ISLA_ESTADOS_EAST_WEST_SPLIT_LON = -64.25

# Cache for storm bias calibration per ERA5WindField (path, cache_dir) to avoid repeated CSV I/O
_CALIBRATION_CACHE: dict[tuple[str, str], dict] = {}


def step_latlon(
    lat: np.ndarray | float,
    lon: np.ndarray | float,
    dx_m: np.ndarray | float,
    dy_m: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance geographic coordinates by local East/North displacement ``(dx_m, dy_m)`` in meters.

    Uses exact spherical degree-per-meter scaling:
    ``dlat = dy_m / 111320.0`` and ``dlon = dx_m / (111320.0 * cos(lat))``.
    """
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    dx_arr = np.asarray(dx_m, dtype=np.float64)
    dy_arr = np.asarray(dy_m, dtype=np.float64)
    dlat = dy_arr / METERS_PER_DEG_LAT
    cos_lat = np.maximum(np.cos(np.deg2rad(lat_arr)), 1e-6)
    dlon = dx_arr / (METERS_PER_DEG_LAT * cos_lat)
    return lat_arr + dlat, lon_arr + dlon


def deflect_vector_left(
    u: np.ndarray | float,
    v: np.ndarray | float,
    angle_left_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate 2D East/North vector ``(u, v)`` LEFT (counter-clockwise) by ``angle_left_deg``.

    In the Southern Hemisphere, Coriolis / Ekman deflection shifts surface wind-driven drift
    to the LEFT of the downwind vector (e.g., an eastward vector ``(1, 0)`` deflected 15° left
    gains a northward component ``v > 0``, azimuth 075°).
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    rad = np.deg2rad(np.asarray(angle_left_deg, dtype=np.float64))
    c = np.cos(rad)
    s = np.sin(rad)
    u_rot = u_arr * c - v_arr * s
    v_rot = u_arr * s + v_arr * c
    return np.asarray(u_rot, dtype=np.float64), np.asarray(v_rot, dtype=np.float64)


def _get_wind_scale_fn(
    era5: ERA5WindField, wind_mode: str | float | Callable
) -> float | Callable[[np.ndarray], np.ndarray]:
    """Resolve ``wind_mode`` into a scalar or callable ``fn(hours_since_ref)`` for ``ERA5WindField``."""
    if callable(wind_mode):
        return wind_mode
    if isinstance(wind_mode, (int, float, np.floating)):
        return float(wind_mode)
    if wind_mode == "era5_raw":
        return 1.0
    if wind_mode in ("calibrated", "extreme_25x", "conservative_rg"):
        key = (str(getattr(era5, "path", "")), str(getattr(era5, "cache_dir", "")))
        cal = _CALIBRATION_CACHE.get(key)
        if cal is None:
            cal = era5.storm_bias_calibration()
            _CALIBRATION_CACHE[key] = cal
        amp_fn = cal["amplification_fn"]
        if wind_mode == "calibrated":
            return amp_fn
        if wind_mode == "extreme_25x":
            return lambda t: amp_fn(t, peak_scale=2.5)
        rg_scale = float(cal["sensitivity_scales"]["conservative_rio_gallegos"])
        return lambda t: amp_fn(t, peak_scale=rg_scale)
    raise ValueError(
        f"Unknown wind_mode '{wind_mode}'. Expected 'calibrated', 'era5_raw', 'extreme_25x', "
        "'conservative_rg', a float, or a callable."
    )


def _resolve_start_fix(convention: str) -> tuple[float, float]:
    """Return WGS84 ``(lat, lon)`` for '7 nm S of Cabo Hall' under True or 1958 Magnetic bearing."""
    if convention == "true":
        lat, lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0, NM_TO_M)
        return lat, lon
    if convention == "1958_magnetic":
        ch = LANDMARKS["cabo_hall"]
        decl = ppigrf_declination(ch.lon, ch.lat)
        lat, lon, _ = project_fix("cabo_hall", 180.0, 7.0, decl, NM_TO_M)
        return lat, lon
    raise ValueError(f"Unknown bearing convention '{convention}'. Expected 'true' or '1958_magnetic'.")


def _sample_ocean_gaussian_positions(
    center_lat: float,
    center_lon: float,
    sigma_lat_deg: float,
    sigma_lon_deg: float,
    n_particles: int,
    bathy: BathymetryGrid,
    rng: np.random.Generator,
    min_depth_m: float = MIN_INIT_OCEAN_DEPTH_M,
    max_iters: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample 2D Gaussian positions truncated strictly to ocean water with ``depth > min_depth_m``."""
    lats = center_lat + rng.normal(0.0, sigma_lat_deg, size=n_particles)
    lons = center_lon + rng.normal(0.0, sigma_lon_deg, size=n_particles)

    for _ in range(max_iters):
        d = bathy.depth_m(lats, lons)
        invalid = bathy.is_land(lats, lons) | (~np.isfinite(d)) | (d <= min_depth_m)
        n_bad = int(invalid.sum())
        if n_bad == 0:
            break
        lats[invalid] = center_lat + rng.normal(0.0, sigma_lat_deg, size=n_bad)
        lons[invalid] = center_lon + rng.normal(0.0, sigma_lon_deg, size=n_bad)

    # Final fallback: replace any stubborn coastal outliers with the valid center
    d = bathy.depth_m(lats, lons)
    still_bad = bathy.is_land(lats, lons) | (~np.isfinite(d)) | (d <= min_depth_m)
    if np.any(still_bad):
        lats[still_bad] = center_lat
        lons[still_bad] = center_lon
    return lats, lons


def _rk2_advect_step(
    lat: np.ndarray,
    lon: np.ndarray,
    t_hr: np.ndarray | float,
    dt_hr: np.ndarray | float,
    vel_fn: Callable[[np.ndarray, np.ndarray, np.ndarray | float], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2nd-order midpoint Runge-Kutta step over ``dt_hr`` hours."""
    dt_s = np.asarray(dt_hr, dtype=np.float64) * 3600.0
    u1, v1 = vel_fn(lat, lon, t_hr)
    lat_mid, lon_mid = step_latlon(lat, lon, 0.5 * u1 * dt_s, 0.5 * v1 * dt_s)
    u2, v2 = vel_fn(lat_mid, lon_mid, t_hr + 0.5 * np.asarray(dt_hr, dtype=np.float64))
    return step_latlon(lat, lon, u2 * dt_s, v2 * dt_s)


# ---------------------------------------------------------------------------
# 1. Bunker C / Navy Special Fuel Oil vs Light Marine Diesel Weathering Model
# ---------------------------------------------------------------------------


def bunker_c_weathering_fraction(
    age_hours: float | np.ndarray,
    sst_c: float = 6.5,
    wind_ms: float = 20.0,
) -> dict:
    """Compare surface persistence of Bunker C (960 kg/m³) vs light marine diesel (MGO).

    Integrates a coupled first-order evaporation, breaking-wave natural dispersion (Delvigne &
    Sweeney / Mackay scaling), and water-in-oil emulsification ("chocolate mousse", Mooney
    viscosity amplification) mass balance at sea-surface temperature ``sst_c`` and 10 m wind
    speed ``wind_ms``.

    Parameters
    ----------
    age_hours:
        Elapsed time(s) since oil release (hours, >= 0). Accepts scalar or 1D/ND array.
    sst_c:
        Sea-surface temperature in °C (Subantarctic Cabo Hall October mean ~6.5 °C).
    wind_ms:
        Sustained 10 m wind speed in m/s (default 20.0 m/s storm average).

    Returns
    -------
    dict
        Mass-conserving surface remaining fractions, evaporated/dispersed fractions, emulsion
        water content, mousse volume factors, and persistence ratio for Bunker C vs MGO.
    """
    is_scalar = np.ndim(age_hours) == 0
    if not np.isfinite(sst_c):
        raise ValueError(f"sst_c must be finite, got {sst_c}")
    if not np.isfinite(wind_ms):
        raise ValueError(f"wind_ms must be finite, got {wind_ms}")
    raw_query = np.asarray(age_hours, dtype=np.float64)
    if not np.all(np.isfinite(raw_query)):
        raise ValueError("age_hours must contain only finite values")
    t_query = np.maximum(raw_query, 0.0)
    if t_query.size == 0:
        empty = np.array([], dtype=np.float64)
        return {
            "age_hours": empty,
            "sst_c": float(sst_c),
            "wind_ms": max(float(wind_ms), 0.0),
            "fuel_density_bunker_c_kg_m3": float(ARA_GUARANI.fuel_density_kg_m3),
            "fuel_density_diesel_kg_m3": 850.0,
            "bunker_c_remaining_frac": empty.copy(),
            "bunker_c_evaporated_frac": empty.copy(),
            "bunker_c_dispersed_frac": empty.copy(),
            "bunker_c_water_content": empty.copy(),
            "bunker_c_mousse_volume_factor": empty.copy(),
            "diesel_remaining_frac": empty.copy(),
            "diesel_evaporated_frac": empty.copy(),
            "diesel_dispersed_frac": empty.copy(),
            "diesel_water_content": empty.copy(),
            "diesel_mousse_volume_factor": empty.copy(),
            "persistence_ratio": empty.copy(),
        }
    t_max = max(float(np.max(t_query)), 1.0)
    sst = float(sst_c)
    wind = max(float(wind_ms), 0.0)

    # Fine internal Euler-midpoint grid (0.25 hr) guarantees exact mass conservation & monotonicity
    dt = 0.25
    n_steps = int(np.ceil(t_max / dt))
    t_grid = np.linspace(0.0, n_steps * dt, n_steps + 1)

    # Temperature scaling (Arrhenius-like relative to 15 °C reference)
    temp_evap_factor = float(np.clip(np.exp(0.045 * (sst - 15.0)), 0.35, 2.5))
    # Cold water strongly increases Bunker C viscosity (pour-point stiffening near 5-7 °C)
    visc_cold_factor = float(np.clip(np.exp(-0.08 * (sst - 15.0)), 0.35, 4.0))
    # Breaking-wave energy scaling (Delvigne & Sweeney / Mackay quadratic wind scaling)
    wave_energy = ((1.0 + wind) / 10.0) ** 2

    def _integrate_oil(
        f_evap_cap: float,
        k_evap_base: float,
        k_disp_base: float,
        y_w_max: float,
        k_emuls_base: float,
        emuls_visc_gain: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f_rem = np.empty(n_steps + 1, dtype=np.float64)
        f_evap = np.empty(n_steps + 1, dtype=np.float64)
        f_disp = np.empty(n_steps + 1, dtype=np.float64)
        y_w = np.empty(n_steps + 1, dtype=np.float64)

        rem = 1.0
        evap = 0.0
        disp = 0.0
        yw = 0.0

        for idx in range(n_steps + 1):
            f_rem[idx] = rem
            f_evap[idx] = evap
            f_disp[idx] = disp
            y_w[idx] = yw
            if idx == n_steps:
                break

            # Available volatile fraction decays as cumulative evaporation approaches f_evap_cap
            volatile_left = max(0.0, f_evap_cap - evap)
            r_evap = k_evap_base * temp_evap_factor * (0.6 + 0.4 * (wind / 10.0) ** 0.78) * volatile_left

            # Water-in-oil emulsification ("chocolate mousse") raises viscosity exponentially (Mooney)
            if y_w_max > 0.0:
                dyw = k_emuls_base * wave_energy * (y_w_max - yw) * dt
                yw_next = min(y_w_max, yw + dyw)
            else:
                yw_next = 0.0
            yw_mid = 0.5 * (yw + yw_next)

            # Viscosity resistance sharply suppresses natural wave dispersion for heavy mousse
            mooney = np.exp((emuls_visc_gain * yw_mid) / max(1.0 - 0.654 * yw_mid, 0.20))
            visc_resistance = visc_cold_factor * mooney
            r_disp = (k_disp_base * wave_energy / visc_resistance) * rem

            # Apply competing loss rates conservatively over dt
            d_evap = min(rem, r_evap * dt)
            d_disp = min(rem - d_evap, r_disp * dt)
            evap += d_evap
            disp += d_disp
            rem = max(0.0, 1.0 - evap - disp)
            yw = yw_next

        # Mousse surface volume relative to initial slick volume = f_rem / (1 - y_w)
        mousse_vol = f_rem / np.maximum(1.0 - y_w, 0.25)
        return f_rem, f_evap, f_disp, y_w, mousse_vol

    # Bunker C / Navy Special Fuel Oil (960 kg/m³, high asphaltene/resin, forms persistent mousse):
    # - Only ~11% volatile light ends at 6.5 °C
    # - Rapidly forms ~68% water-in-oil emulsion in storm waves -> high viscosity resists dispersion
    # - Retains ~60% of original oil mass and ~1.8x mousse volume after 96 hr in 6.5 °C, 20 m/s storm!
    bc_rem, bc_evap, bc_disp, bc_yw, bc_mousse = _integrate_oil(
        f_evap_cap=0.115,
        k_evap_base=0.028,
        k_disp_base=0.0085,
        y_w_max=0.68,
        k_emuls_base=0.032,
        emuls_visc_gain=1.65,
    )

    # Light Marine Diesel / MGO (850 kg/m³, low viscosity, negligible asphaltene -> no stable mousse):
    # - ~45% volatile fraction, low viscosity -> rapid evaporation + breaking-wave entrainment
    # - Drops to <6% remaining surface mass by 96 hr in 20 m/s storm seas
    md_rem, md_evap, md_disp, md_yw, md_mousse = _integrate_oil(
        f_evap_cap=0.45,
        k_evap_base=0.045,
        k_disp_base=0.0155,
        y_w_max=0.0,
        k_emuls_base=0.0,
        emuls_visc_gain=0.0,
    )

    def _interp(arr: np.ndarray) -> float | np.ndarray:
        vals = np.interp(t_query, t_grid, arr)
        return float(vals.item()) if is_scalar else np.asarray(vals, dtype=np.float64)

    bc_r = _interp(bc_rem)
    md_r = _interp(md_rem)
    ratio = (
        float(bc_r / max(md_r, 1e-6))
        if is_scalar
        else np.asarray(bc_r / np.maximum(md_r, 1e-6), dtype=np.float64)
    )

    return {
        "age_hours": float(t_query.item()) if is_scalar else t_query,
        "sst_c": sst,
        "wind_ms": wind,
        "fuel_density_bunker_c_kg_m3": float(ARA_GUARANI.fuel_density_kg_m3),
        "fuel_density_diesel_kg_m3": 850.0,
        "bunker_c_remaining_frac": bc_r,
        "bunker_c_evaporated_frac": _interp(bc_evap),
        "bunker_c_dispersed_frac": _interp(bc_disp),
        "bunker_c_water_content": _interp(bc_yw),
        "bunker_c_mousse_volume_factor": _interp(bc_mousse),
        "diesel_remaining_frac": md_r,
        "diesel_evaporated_frac": _interp(md_evap),
        "diesel_dispersed_frac": _interp(md_disp),
        "diesel_water_content": _interp(md_yw),
        "diesel_mousse_volume_factor": _interp(md_mousse),
        "persistence_ratio": ratio,
    }


def weathering_curve_table(
    sst_c: float = 6.5,
    wind_ms: float = 20.0,
    max_hours: float = 120.0,
    step_hr: float = 6.0,
) -> pd.DataFrame:
    """Tabulate Bunker C vs MGO weathering fractions from 0 to ``max_hours``."""
    ages = np.arange(0.0, max_hours + 1e-9, step_hr, dtype=np.float64)
    res = bunker_c_weathering_fraction(ages, sst_c=sst_c, wind_ms=wind_ms)
    return pd.DataFrame(
        {
            "age_hours": res["age_hours"],
            "bunker_c_remaining_frac": res["bunker_c_remaining_frac"],
            "bunker_c_evaporated_frac": res["bunker_c_evaporated_frac"],
            "bunker_c_dispersed_frac": res["bunker_c_dispersed_frac"],
            "bunker_c_water_content": res["bunker_c_water_content"],
            "bunker_c_mousse_volume_factor": res["bunker_c_mousse_volume_factor"],
            "diesel_remaining_frac": res["diesel_remaining_frac"],
            "diesel_evaporated_frac": res["diesel_evaporated_frac"],
            "diesel_dispersed_frac": res["diesel_dispersed_frac"],
            "persistence_ratio": res["persistence_ratio"],
        }
    )


# ---------------------------------------------------------------------------
# 2. Three-Regime Vessel Drift & Terminal Underwater Sinking Simulator
# ---------------------------------------------------------------------------


def simulate_vessel_drift(
    era5: ERA5WindField,
    ocean: OceanCurrentField,
    tide: TidalStreamModel,
    bathy_regional: BathymetryGrid,
    n_particles: int = 12000,
    convention: str = "true",
    wind_mode: str = "calibrated",
    seed: int = 19581015,
    dt_hr: float = 0.25,
    t_lagrangian_hr: float = DEFAULT_TL_HR,
) -> pd.DataFrame:
    """Simulate 3-regime vessel drift from '7 nm S of Cabo Hall' and terminal sinking excursion.

    Regimes:
      - ``rapid_flooding`` (40%): aft-hatch flooding sinks vessel in 0.15–1.5 hr; disabled tug
        leeway (3.2% ± 0.7%, ±15° divergence) + Stokes + GDP current + spring tide + AR(1) eddy.
      - ``extended_disabled`` (35%): disabled flooding hull drifts 1.5–5.0 hr under same forcing.
      - ``crippled_refuge`` (25%): crippled steam headway (2–5 kn) toward Bahía Valentín (035°),
        Bahía Buen Suceso (040°), or Estrecho de Le Maire (065°) for 0.5–4.0 hr.
    """
    if n_particles <= 0:
        raise ValueError("n_particles must be positive")
    rng = np.random.default_rng(seed)
    scale_fn = _get_wind_scale_fn(era5, wind_mode)
    start_lat, start_lon = _resolve_start_fix(convention)

    # Initial dead-reckoning uncertainty: isotropic 2D Gaussian sigma = 1.6 nm (~2.96 km), ocean-only
    sigma_m = 1.6 * NM_TO_M
    sigma_lat_deg = sigma_m / METERS_PER_DEG_LAT
    sigma_lon_deg = sigma_m / (METERS_PER_DEG_LAT * np.cos(np.deg2rad(start_lat)))
    lat, lon = _sample_ocean_gaussian_positions(
        start_lat, start_lon, sigma_lat_deg, sigma_lon_deg, n_particles, bathy_regional, rng
    )

    # Uniform marginalization over unknown semidiurnal tidal phase
    phase_rad = rng.uniform(0.0, 2.0 * np.pi, size=n_particles)

    # Exact 40% / 35% / 25% regime partition
    n_rapid = int(round(0.40 * n_particles))
    n_ext = int(round(0.35 * n_particles))
    n_crip = n_particles - n_rapid - n_ext
    regimes = np.array(
        ["rapid_flooding"] * n_rapid
        + ["extended_disabled"] * n_ext
        + ["crippled_refuge"] * n_crip,
        dtype=object,
    )

    # Survival times (hours after 14:35Z final contact)
    t_surv_hr = np.empty(n_particles, dtype=np.float64)
    # Rapid flooding: right-skewed lognormal truncated to [0.15, 1.5] hr (median ~0.65 hr)
    if n_rapid > 0:
        raw_rf = rng.lognormal(mean=np.log(0.65), sigma=0.55, size=n_rapid)
        t_surv_hr[:n_rapid] = np.clip(raw_rf, 0.15, 1.5)
    # Extended disabled drift: Uniform(1.5, 5.0) hr
    if n_ext > 0:
        t_surv_hr[n_rapid : n_rapid + n_ext] = rng.uniform(1.5, 5.0, size=n_ext)
    # Crippled steam seeking shelter: Uniform(0.5, 4.0) hr
    if n_crip > 0:
        t_surv_hr[n_rapid + n_ext :] = rng.uniform(0.5, 4.0, size=n_crip)

    # Disabled tugboat leeway parameters (Breivik & Allen 2008): 3.2% ± 0.7%, ±15° divergence
    leeway_coef = np.clip(rng.normal(0.032, 0.007, size=n_particles), 0.012, 0.055)
    leeway_div_deg = np.clip(rng.normal(0.0, 15.0, size=n_particles), -35.0, 35.0)

    # Crippled refuge propulsion velocity (2-5 kn toward Valentín 035°, Buen Suceso 040°, Le Maire 065°)
    u_prop = np.zeros(n_particles, dtype=np.float64)
    v_prop = np.zeros(n_particles, dtype=np.float64)
    if n_crip > 0:
        sl = slice(n_rapid + n_ext, n_particles)
        # Active helm cuts windage slip roughly in half compared to dead-in-water vessel
        leeway_coef[sl] *= 0.50
        spd_ms = rng.uniform(2.0, 5.0, size=n_crip) * KNOT_TO_MS
        target_headings = rng.choice([35.0, 40.0, 65.0], size=n_crip, p=[0.30, 0.35, 0.35])
        hdg_rad = np.deg2rad(target_headings + rng.normal(0.0, 6.0, size=n_crip))
        u_prop[sl] = spd_ms * np.sin(hdg_rad)
        v_prop[sl] = spd_ms * np.cos(hdg_rad)

    # Initialize stationary AR(1) Lagrangian turbulent eddy velocities from real NOAA GDP variance
    su0, sv0 = ocean.eddy_sigma(lat, lon)
    u_eddy = rng.normal(0.0, 1.0, size=n_particles) * su0
    v_eddy = rng.normal(0.0, 1.0, size=n_particles) * sv0
    alpha_ar1 = float(np.exp(-dt_hr / t_lagrangian_hr))
    innov_scale = float(np.sqrt(max(0.0, 1.0 - alpha_ar1 * alpha_ar1)))

    grounded = np.zeros(n_particles, dtype=bool)
    elapsed_hr = np.zeros(n_particles, dtype=np.float64)
    max_surv = float(np.max(t_surv_hr))
    n_steps = int(np.ceil(max_surv / dt_hr))

    for step_idx in range(n_steps):
        t_cur = T_LAST_CONTACT_HR + step_idx * dt_hr
        remaining = t_surv_hr - elapsed_hr
        active = (~grounded) & (remaining > 1e-9)
        if not np.any(active):
            break

        idx = np.where(active)[0]
        dt_vec = np.minimum(dt_hr, remaining[idx])
        lat_a = lat[idx]
        lon_a = lon[idx]
        phi_a = phase_rad[idx]
        lw_a = leeway_coef[idx]
        div_a = leeway_div_deg[idx]
        up_a = u_prop[idx]
        vp_a = v_prop[idx]
        ue_a = u_eddy[idx]
        ve_a = v_eddy[idx]

        def _vel(la: np.ndarray, lo: np.ndarray, t_eval: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
            uw, vw = era5.uv_wind(la, lo, t_eval, scale_factor=scale_fn)
            ulw, vlw = deflect_vector_left(lw_a * uw, lw_a * vw, div_a)
            ust = STOKES_WIND_COEF * uw
            vst = STOKES_WIND_COEF * vw
            uc, vc = ocean.uv_mean(la, lo)
            ut, vt = tide.uv_tide(la, lo, t_eval, phase_offset_rad=phi_a)
            return uc + ut + ulw + ust + up_a + ue_a, vc + vt + vlw + vst + vp_a + ve_a

        lat_new, lon_new = _rk2_advect_step(lat_a, lon_a, t_cur, dt_vec, _vel)

        # Grounding / coastal stranding check (depth < 5.0 m = ARA Guaraní's 4.88 m draft)
        d_new = bathy_regional.depth_m(lat_new, lon_new)
        hit_shallow = bathy_regional.is_land(lat_new, lon_new) | (
            np.isfinite(d_new) & (d_new < GROUNDING_DEPTH_M)
        )
        if np.any(hit_shallow):
            # Place grounded particles at the coastal contact midpoint rather than inland
            h_idx = np.where(hit_shallow)[0]
            lat_mid = 0.5 * (lat_a[h_idx] + lat_new[h_idx])
            lon_mid = 0.5 * (lon_a[h_idx] + lon_new[h_idx])
            still_land = bathy_regional.is_land(lat_mid, lon_mid)
            lat_new[h_idx] = np.where(still_land, lat_a[h_idx], lat_mid)
            lon_new[h_idx] = np.where(still_land, lon_a[h_idx], lon_mid)
            grounded[idx[h_idx]] = True

        lat[idx] = lat_new
        lon[idx] = lon_new
        elapsed_hr[idx] += dt_vec

        # Update AR(1) eddy velocities for still-active floating particles
        still_active = (~hit_shallow) & (remaining[idx] > dt_hr + 1e-9)
        if np.any(still_active):
            sa_idx = idx[still_active]
            su, sv = ocean.eddy_sigma(lat[sa_idx], lon[sa_idx])
            u_eddy[sa_idx] = alpha_ar1 * u_eddy[sa_idx] + innov_scale * su * rng.normal(
                0.0, 1.0, size=len(sa_idx)
            )
            v_eddy[sa_idx] = alpha_ar1 * v_eddy[sa_idx] + innov_scale * sv * rng.normal(
                0.0, 1.0, size=len(sa_idx)
            )

    surface_lat = lat.copy()
    surface_lon = lon.copy()

    # Terminal underwater sinking excursion at foundering time t_f
    t_founder = T_LAST_CONTACT_HR + t_surv_hr
    depth_surf = bathy_regional.depth_m(surface_lat, surface_lon)
    depth_surf_clean = np.where(np.isfinite(depth_surf), depth_surf, 0.0)
    w_sink = rng.uniform(3.5, 5.5, size=n_particles)  # flooded 45.4 m steel tug terminal sink speed (m/s)
    tau_sink_s = np.where(grounded, 0.0, depth_surf_clean / w_sink)

    uc_f, vc_f = ocean.uv_mean(surface_lat, surface_lon)
    ut_f, vt_f = tide.uv_tide(surface_lat, surface_lon, t_founder, phase_offset_rad=phase_rad)
    dx_sink = 0.65 * (uc_f + ut_f) * tau_sink_s
    dy_sink = 0.65 * (vc_f + vt_f) * tau_sink_s
    seabed_lat, seabed_lon = step_latlon(surface_lat, surface_lon, dx_sink, dy_sink)

    # Prevent underwater excursion from pushing a floating particle onto dry land
    pushed_land = (~grounded) & bathy_regional.is_land(seabed_lat, seabed_lon)
    if np.any(pushed_land):
        seabed_lat[pushed_land] = surface_lat[pushed_land]
        seabed_lon[pushed_land] = surface_lon[pushed_land]
        dx_sink[pushed_land] = 0.0
        dy_sink[pushed_land] = 0.0

    seabed_depth_m = bathy_regional.depth_m(seabed_lat, seabed_lon)
    sink_excursion_m = np.hypot(dx_sink, dy_sink)

    _, _, dist_m = GEOD.inv(
        np.full(n_particles, start_lon, dtype=np.float64),
        np.full(n_particles, start_lat, dtype=np.float64),
        seabed_lon,
        seabed_lat,
    )
    dist_from_start_km = dist_m / 1000.0

    df = pd.DataFrame(
        {
            "particle_id": np.arange(n_particles, dtype=np.int64),
            "regime": regimes,
            "t_surv_hr": t_surv_hr,
            "phase_rad": phase_rad,
            "grounded": grounded,
            "surface_lat": surface_lat,
            "surface_lon": surface_lon,
            "seabed_lat": seabed_lat,
            "seabed_lon": seabed_lon,
            "seabed_depth_m": seabed_depth_m,
            "sink_excursion_m": sink_excursion_m,
            "dist_from_start_km": dist_from_start_km,
        }
    )
    df.attrs["start_lat"] = start_lat
    df.attrs["start_lon"] = start_lon
    df.attrs["convention"] = convention
    df.attrs["wind_mode"] = str(wind_mode)
    df.attrs["seed"] = int(seed)
    return df


# ---------------------------------------------------------------------------
# 3. 96-Hour Surface Bunker C Oil Drift Simulator (Oct 15 15Z -> Oct 19 15Z)
# ---------------------------------------------------------------------------


def _geodesic_dist_bearing_from(
    ref_lat: float, ref_lon: float, lats: np.ndarray, lons: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized WGS84 distance (nm, km) and forward bearing (deg) from a reference point."""
    n = len(lats)
    az, _, dist_m = GEOD.inv(
        np.full(n, ref_lon, dtype=np.float64),
        np.full(n, ref_lat, dtype=np.float64),
        lons,
        lats,
    )
    return dist_m / NM_TO_M, dist_m / 1000.0, az % 360.0


def _circular_mean_deg(angles_deg: np.ndarray) -> float:
    valid = angles_deg[np.isfinite(angles_deg)]
    if len(valid) == 0:
        return float("nan")
    rad = np.deg2rad(valid)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)


def simulate_surface_oil_96hr(
    era5: ERA5WindField,
    ocean: OceanCurrentField,
    tide: TidalStreamModel,
    bathy_wide: BathymetryGrid,
    n_particles: int = 4000,
    wind_mode: str = "calibrated",
    seed: int = 19581019,
    dt_hr: float = 0.25,
    t_lagrangian_hr: float = DEFAULT_TL_HR,
) -> pd.DataFrame:
    """Simulate 96-hour surface drift of emulsified Bunker C oil parcels (Oct 15 15Z -> Oct 19 15Z).

    Physics: 3.2% ± 0.4% windage deflected 15° ± 4° LEFT of the wind vector (Southern Hemisphere
    Ekman/Coriolis deflection) + Stokes surface drift + NOAA GDP October current + Le Maire spring
    tidal stream + AR(1) eddy velocity.
    """
    if n_particles <= 0:
        raise ValueError("n_particles must be positive")
    rng = np.random.default_rng(seed)
    scale_fn = _get_wind_scale_fn(era5, wind_mode)

    # Release on the Cabo Hall – Cabo Buen Suceso shelf (-55.05 ± 0.04, -65.50 ± 0.12)
    init_lat, init_lon = _sample_ocean_gaussian_positions(
        -55.05, -65.50, 0.04, 0.12, n_particles, bathy_wide, rng, min_depth_m=MIN_INIT_OCEAN_DEPTH_M
    )
    lat = init_lat.copy()
    lon = init_lon.copy()

    phase_rad = rng.uniform(0.0, 2.0 * np.pi, size=n_particles)
    windage = np.clip(rng.normal(0.032, 0.004, size=n_particles), 0.018, 0.046)
    ekman_left_deg = np.clip(rng.normal(15.0, 4.0, size=n_particles), 3.0, 28.0)

    su0, sv0 = ocean.eddy_sigma(lat, lon)
    u_eddy = rng.normal(0.0, 1.0, size=n_particles) * su0
    v_eddy = rng.normal(0.0, 1.0, size=n_particles) * sv0
    alpha_ar1 = float(np.exp(-dt_hr / t_lagrangian_hr))
    innov_scale = float(np.sqrt(max(0.0, 1.0 - alpha_ar1 * alpha_ar1)))

    stranded = np.zeros(n_particles, dtype=bool)
    strand_time_hr = np.full(n_particles, np.nan, dtype=np.float64)

    total_hr = 96.0
    n_steps = int(round(total_hr / dt_hr))
    checkpoint_steps = {int(round(h / dt_hr)): h for h in (24, 48, 72, 96)}
    snapshots: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for step_idx in range(1, n_steps + 1):
        t_cur = T_OIL_RELEASE_HR + (step_idx - 1) * dt_hr
        active = ~stranded
        if np.any(active):
            idx = np.where(active)[0]
            lat_a = lat[idx]
            lon_a = lon[idx]
            phi_a = phase_rad[idx]
            wa_a = windage[idx]
            ek_a = ekman_left_deg[idx]
            ue_a = u_eddy[idx]
            ve_a = v_eddy[idx]

            def _vel(la: np.ndarray, lo: np.ndarray, t_eval: float) -> tuple[np.ndarray, np.ndarray]:
                uw, vw = era5.uv_wind(la, lo, t_eval, scale_factor=scale_fn)
                u_ek, v_ek = deflect_vector_left(wa_a * uw, wa_a * vw, ek_a)
                u_st = STOKES_WIND_COEF * uw
                v_st = STOKES_WIND_COEF * vw
                uc, vc = ocean.uv_mean(la, lo)
                ut, vt = tide.uv_tide(la, lo, t_eval, phase_offset_rad=phi_a)
                return uc + ut + u_ek + u_st + ue_a, vc + vt + v_ek + v_st + ve_a

            lat_new, lon_new = _rk2_advect_step(lat_a, lon_a, t_cur, dt_hr, _vel)

            hit_land = bathy_wide.is_land(lat_new, lon_new)
            if np.any(hit_land):
                h_idx = np.where(hit_land)[0]
                lat_new[h_idx] = lat_a[h_idx]
                lon_new[h_idx] = lon_a[h_idx]
                stranded[idx[h_idx]] = True
                strand_time_hr[idx[h_idx]] = step_idx * dt_hr

            lat[idx] = lat_new
            lon[idx] = lon_new

            still_float = ~hit_land
            if np.any(still_float):
                sf_idx = idx[still_float]
                su, sv = ocean.eddy_sigma(lat[sf_idx], lon[sf_idx])
                u_eddy[sf_idx] = alpha_ar1 * u_eddy[sf_idx] + innov_scale * su * rng.normal(
                    0.0, 1.0, size=len(sf_idx)
                )
                v_eddy[sf_idx] = alpha_ar1 * v_eddy[sf_idx] + innov_scale * sv * rng.normal(
                    0.0, 1.0, size=len(sf_idx)
                )

        if step_idx in checkpoint_steps:
            snapshots[checkpoint_steps[step_idx]] = (lat.copy(), lon.copy())

    cbs = LANDMARKS["cabo_buen_suceso"]
    cols: dict[str, np.ndarray] = {
        "particle_id": np.arange(n_particles, dtype=np.int64),
        "init_lat": init_lat,
        "init_lon": init_lon,
        "phase_rad": phase_rad,
        "stranded": stranded,
        "strand_time_hr": strand_time_hr,
    }
    for h in (24, 48, 72, 96):
        la_h, lo_h = snapshots[h]
        d_nm, d_km, brg = _geodesic_dist_bearing_from(cbs.lat, cbs.lon, la_h, lo_h)
        cols[f"lat_{h}h"] = la_h
        cols[f"lon_{h}h"] = lo_h
        cols[f"dist_cbs_{h}h_nm"] = d_nm
        cols[f"dist_cbs_{h}h_km"] = d_km
        cols[f"brg_cbs_{h}h_deg"] = brg

    _, _, disp96_m = GEOD.inv(init_lon, init_lat, snapshots[96][1], snapshots[96][0])
    cols["dist_from_start_96h_nm"] = disp96_m / NM_TO_M

    df = pd.DataFrame(cols)
    df.attrs["wind_mode"] = str(wind_mode)
    df.attrs["seed"] = int(seed)
    df.attrs["summary"] = summarize_oil_96hr(df, label=str(wind_mode))
    return df


def summarize_oil_96hr(oil_df: pd.DataFrame, label: str = "calibrated") -> dict:
    """Summarize 96-hour oil drift distances, bearings, stranding, and match to 220 nm sighting."""
    fl = oil_df.loc[~oil_df["stranded"]]
    use = fl if len(fl) > 0 else oil_df
    d96 = use["dist_cbs_96h_nm"].to_numpy(dtype=np.float64)
    return {
        "model": label,
        "n_particles": int(len(oil_df)),
        "stranded_frac": float(oil_df["stranded"].mean()),
        "median_24h_nm": float(use["dist_cbs_24h_nm"].median()),
        "median_48h_nm": float(use["dist_cbs_48h_nm"].median()),
        "median_72h_nm": float(use["dist_cbs_72h_nm"].median()),
        "median_96h_nm": float(np.median(d96)),
        "mean_96h_nm": float(np.mean(d96)),
        "p10_96h_nm": float(np.percentile(d96, 10)),
        "p25_96h_nm": float(np.percentile(d96, 25)),
        "p75_96h_nm": float(np.percentile(d96, 75)),
        "p90_96h_nm": float(np.percentile(d96, 90)),
        "p95_96h_nm": float(np.percentile(d96, 95)),
        "max_96h_nm": float(np.max(d96)),
        "frac_exceeds_180nm": float(np.mean(d96 >= 180.0)),
        "frac_exceeds_220nm": float(np.mean(d96 >= 220.0)),
        "circ_mean_bearing_96h_deg": _circular_mean_deg(use["brg_cbs_96h_deg"].to_numpy(dtype=np.float64)),
        "ratio_to_220nm_archival": float(np.median(d96) / 220.0),
    }


# ---------------------------------------------------------------------------
# 4. Isla de los Estados Debris Recovery Likelihood Simulator (ARA Diaguita)
# ---------------------------------------------------------------------------


def _extract_isla_estados_shore_pts(
    bathy_regional: BathymetryGrid, stride: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample representative western and eastern shoreline points on Isla de los Estados."""
    lat_m = (bathy_regional.lats >= ISLA_ESTADOS_LAT_MIN) & (bathy_regional.lats <= ISLA_ESTADOS_LAT_MAX)
    lon_m = (bathy_regional.lons >= ISLA_ESTADOS_LON_MIN) & (bathy_regional.lons <= ISLA_ESTADOS_LON_MAX)
    sub_z = bathy_regional.z_m[np.ix_(lat_m, lon_m)]
    sub_lats = bathy_regional.lats[lat_m]
    sub_lons = bathy_regional.lons[lon_m]

    land = sub_z >= 0.0
    # Coastal land pixels adjacent to ocean (or fallback to strided interior land)
    pad = np.pad(land, 1, mode="constant", constant_values=False)
    neighbor_ocean = (
        (~pad[:-2, 1:-1]) | (~pad[2:, 1:-1]) | (~pad[1:-1, :-2]) | (~pad[1:-1, 2:])
    )
    coast = land & neighbor_ocean
    r_idx, c_idx = np.where(coast)
    if len(r_idx) == 0:
        r_idx, c_idx = np.where(land)
    if len(r_idx) == 0:
        # Fallback to canonical archival waypoints if given a synthetic grid without Isla de los Estados
        west_lat = np.array([-54.875, -54.804, -54.767, -54.820], dtype=np.float64)
        west_lon = np.array([-64.701, -64.684, -64.600, -64.400], dtype=np.float64)
        east_lat = np.array([-54.775, -54.755, -54.733], dtype=np.float64)
        east_lon = np.array([-64.150, -63.950, -63.733], dtype=np.float64)
        return west_lat, west_lon, east_lat, east_lon

    r_idx = r_idx[:: max(1, stride)]
    c_idx = c_idx[:: max(1, stride)]
    c_lats = sub_lats[r_idx]
    c_lons = sub_lons[c_idx]
    is_east = c_lons >= ISLA_ESTADOS_EAST_WEST_SPLIT_LON
    return c_lats[~is_east], c_lons[~is_east], c_lats[is_east], c_lons[is_east]


def _min_dist_km_to_points(
    lat: np.ndarray, lon: np.ndarray, ref_lats: np.ndarray, ref_lons: np.ndarray
) -> np.ndarray:
    """Fast vectorized spherical approximate minimum distance (km) from particles to shore waypoints."""
    if len(ref_lats) == 0:
        return np.full(len(lat), np.inf, dtype=np.float64)
    cos_lat = np.cos(np.deg2rad(-54.80))
    dy = (lat[:, None] - ref_lats[None, :]) * 111.32
    dx = (lon[:, None] - ref_lons[None, :]) * (111.32 * cos_lat)
    return np.sqrt(np.min(dx * dx + dy * dy, axis=1))


def simulate_debris_isla_estados(
    era5: ERA5WindField,
    ocean: OceanCurrentField,
    tide: TidalStreamModel,
    bathy_regional: BathymetryGrid,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    n_per_cell: int = 20,
    wind_mode: str = "calibrated",
    seed: int = 19581020,
    dt_hr: float = 0.25,
    t_lagrangian_hr: float = DEFAULT_TL_HR,
    hit_radius_km: float = 12.0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Evaluate spatial debris likelihood ``L_debris(lat, lon)`` for reaching Isla de los Estados.

    Releases high-windage wooden debris (2.8% ± 0.6% wind, ±18° crosswind leeway + Stokes +
    NOAA GDP current + Le Maire spring tide + AR(1) eddies) from a coarse grid spanning
    Isla Nueva -> Cabo Hall -> Cabo Buen Suceso -> Estrecho de Le Maire over 96 hr (Oct 15 15Z ->
    Oct 19 15Z), distinguishing eastern vs western coast hits (ARA Diaguita recovery constraint).
    """
    if n_per_cell <= 0:
        raise ValueError("n_per_cell must be positive")
    rng = np.random.default_rng(seed)
    scale_fn = _get_wind_scale_fn(era5, wind_mode)

    # Coarse release grid covering Isla Nueva through Estrecho de Le Maire and encompassing (grid_lats, grid_lons)
    lat_lo = min(-55.42, float(np.min(grid_lats)) - 0.04)
    lat_hi = max(-54.84, float(np.max(grid_lats)) + 0.02)
    lon_lo = min(-66.75, float(np.min(grid_lons)) - 0.05)
    lon_hi = max(-64.88, float(np.max(grid_lons)) + 0.04)

    coarse_lats = np.linspace(lat_lo, lat_hi, 12)
    coarse_lons = np.linspace(lon_lo, lon_hi, 18)
    c_la2d, c_lo2d = np.meshgrid(coarse_lats, coarse_lons, indexing="ij")
    c_depth = bathy_regional.depth_m(c_la2d, c_lo2d)
    c_ocean = (~bathy_regional.is_land(c_la2d, c_lo2d)) & np.isfinite(c_depth) & (c_depth >= MIN_INIT_OCEAN_DEPTH_M)

    ocean_rows, ocean_cols = np.where(c_ocean)
    n_ocean_cells = len(ocean_rows)
    n_total = n_ocean_cells * n_per_cell

    # Slight sub-cell jitter (~1.5 km) so release cells represent area-averaged probability
    cell_dlat = float(coarse_lats[1] - coarse_lats[0])
    cell_dlon = float(coarse_lons[1] - coarse_lons[0])
    cell_ids = np.repeat(np.arange(n_ocean_cells, dtype=np.int64), n_per_cell)
    base_lat = coarse_lats[ocean_rows[cell_ids]]
    base_lon = coarse_lons[ocean_cols[cell_ids]]
    lat = base_lat + rng.uniform(-0.35 * cell_dlat, 0.35 * cell_dlat, size=n_total)
    lon = base_lon + rng.uniform(-0.35 * cell_dlon, 0.35 * cell_dlon, size=n_total)
    # Revert jittered parcels that accidentally landed onshore
    bad_init = bathy_regional.is_land(lat, lon)
    lat[bad_init] = base_lat[bad_init]
    lon[bad_init] = base_lon[bad_init]

    phase_rad = rng.uniform(0.0, 2.0 * np.pi, size=n_total)
    windage = np.clip(rng.normal(0.028, 0.006, size=n_total), 0.010, 0.048)
    leeway_deg = np.clip(rng.normal(0.0, 18.0, size=n_total), -40.0, 40.0)

    su0, sv0 = ocean.eddy_sigma(lat, lon)
    u_eddy = rng.normal(0.0, 1.0, size=n_total) * su0
    v_eddy = rng.normal(0.0, 1.0, size=n_total) * sv0
    alpha_ar1 = float(np.exp(-dt_hr / t_lagrangian_hr))
    innov_scale = float(np.sqrt(max(0.0, 1.0 - alpha_ar1 * alpha_ar1)))

    west_lat, west_lon, east_lat, east_lon = _extract_isla_estados_shore_pts(bathy_regional)

    hit_west = np.zeros(n_total, dtype=bool)
    hit_east = np.zeros(n_total, dtype=bool)
    first_hit_hr = np.full(n_total, np.nan, dtype=np.float64)
    stranded_mainland = np.zeros(n_total, dtype=bool)
    stranded_ie = np.zeros(n_total, dtype=bool)

    n_steps = int(round(96.0 / dt_hr))
    for step_idx in range(1, n_steps + 1):
        t_cur = T_OIL_RELEASE_HR + (step_idx - 1) * dt_hr
        active = (~stranded_mainland) & (~stranded_ie)
        if not np.any(active):
            break

        idx = np.where(active)[0]
        lat_a = lat[idx]
        lon_a = lon[idx]
        phi_a = phase_rad[idx]
        wa_a = windage[idx]
        div_a = leeway_deg[idx]
        ue_a = u_eddy[idx]
        ve_a = v_eddy[idx]

        def _vel(la: np.ndarray, lo: np.ndarray, t_eval: float) -> tuple[np.ndarray, np.ndarray]:
            uw, vw = era5.uv_wind(la, lo, t_eval, scale_factor=scale_fn)
            ulw, vlw = deflect_vector_left(wa_a * uw, wa_a * vw, div_a)
            ust = STOKES_WIND_COEF * uw
            vst = STOKES_WIND_COEF * vw
            uc, vc = ocean.uv_mean(la, lo)
            ut, vt = tide.uv_tide(la, lo, t_eval, phase_offset_rad=phi_a)
            return uc + ut + ulw + ust + ue_a, vc + vt + vlw + vst + ve_a

        lat_new, lon_new = _rk2_advect_step(lat_a, lon_a, t_cur, dt_hr, _vel)

        hit_land = bathy_regional.is_land(lat_new, lon_new)
        if np.any(hit_land):
            h_loc = np.where(hit_land)[0]
            h_glob = idx[h_loc]
            on_ie = (
                (lon_new[h_loc] >= ISLA_ESTADOS_LON_MIN)
                & (lon_new[h_loc] <= ISLA_ESTADOS_LON_MAX)
                & (lat_new[h_loc] >= ISLA_ESTADOS_LAT_MIN)
                & (lat_new[h_loc] <= ISLA_ESTADOS_LAT_MAX)
            )
            if np.any(on_ie):
                ie_loc = h_loc[on_ie]
                ie_glob = h_glob[on_ie]
                stranded_ie[ie_glob] = True
                is_e = lon_new[ie_loc] >= ISLA_ESTADOS_EAST_WEST_SPLIT_LON
                hit_east[ie_glob[is_e]] = True
                hit_west[ie_glob[~is_e]] = True
                first_hit_hr[ie_glob] = np.where(
                    np.isfinite(first_hit_hr[ie_glob]), first_hit_hr[ie_glob], step_idx * dt_hr
                )
            if np.any(~on_ie):
                ml_glob = h_glob[~on_ie]
                stranded_mainland[ml_glob] = True
            lat_new[h_loc] = lat_a[h_loc]
            lon_new[h_loc] = lon_a[h_loc]

        lat[idx] = lat_new
        lon[idx] = lon_new

        # Check 12 km proximity to Isla de los Estados every 0.5 hr (every 2 steps) for candidates near bbox
        if step_idx % 2 == 0:
            near_box = (
                (lon_new >= ISLA_ESTADOS_LON_MIN - 0.30)
                & (lon_new <= ISLA_ESTADOS_LON_MAX + 0.30)
                & (lat_new >= ISLA_ESTADOS_LAT_MIN - 0.20)
                & (lat_new <= ISLA_ESTADOS_LAT_MAX + 0.20)
            )
            if np.any(near_box):
                nb_loc = np.where(near_box)[0]
                nb_glob = idx[nb_loc]
                dw = _min_dist_km_to_points(lat_new[nb_loc], lon_new[nb_loc], west_lat, west_lon)
                de = _min_dist_km_to_points(lat_new[nb_loc], lon_new[nb_loc], east_lat, east_lon)
                mw = dw <= hit_radius_km
                me = de <= hit_radius_km
                if np.any(mw):
                    hit_west[nb_glob[mw]] = True
                if np.any(me):
                    hit_east[nb_glob[me]] = True
                any_now = mw | me
                if np.any(any_now):
                    g_hit = nb_glob[any_now]
                    first_hit_hr[g_hit] = np.where(
                        np.isfinite(first_hit_hr[g_hit]), first_hit_hr[g_hit], step_idx * dt_hr
                    )

        still_float = ~hit_land
        if np.any(still_float):
            sf_idx = idx[still_float]
            su, sv = ocean.eddy_sigma(lat[sf_idx], lon[sf_idx])
            u_eddy[sf_idx] = alpha_ar1 * u_eddy[sf_idx] + innov_scale * su * rng.normal(
                0.0, 1.0, size=len(sf_idx)
            )
            v_eddy[sf_idx] = alpha_ar1 * v_eddy[sf_idx] + innov_scale * sv * rng.normal(
                0.0, 1.0, size=len(sf_idx)
            )

    hit_any = hit_west | hit_east

    # Aggregate hit rates onto the coarse release grid
    rate_any = np.zeros_like(c_la2d, dtype=np.float64)
    rate_east = np.zeros_like(c_la2d, dtype=np.float64)
    rate_west = np.zeros_like(c_la2d, dtype=np.float64)
    rate_mainland = np.zeros_like(c_la2d, dtype=np.float64)

    rows: list[dict] = []
    for k in range(n_ocean_cells):
        r, c = int(ocean_rows[k]), int(ocean_cols[k])
        sl = slice(k * n_per_cell, (k + 1) * n_per_cell)
        ha = float(hit_any[sl].mean())
        he = float(hit_east[sl].mean())
        hw = float(hit_west[sl].mean())
        hm = float(stranded_mainland[sl].mean())
        t_hits = first_hit_hr[sl]
        med_t = float(np.nanmedian(t_hits)) if np.any(np.isfinite(t_hits)) else np.nan

        rate_any[r, c] = ha
        rate_east[r, c] = he
        rate_west[r, c] = hw
        rate_mainland[r, c] = hm
        rows.append(
            {
                "release_lat": float(coarse_lats[r]),
                "release_lon": float(coarse_lons[c]),
                "n_released": int(n_per_cell),
                "hit_rate_any": ha,
                "hit_rate_east": he,
                "hit_rate_west": hw,
                "stranded_mainland_rate": hm,
                "median_time_to_ie_hr": med_t,
            }
        )

    # Combined Isla de los Estados score: rewards hitting the island AND specifically reaching E coast
    raw_score = 0.60 * rate_any + 0.40 * rate_east

    # Normalized masked Gaussian smoothing on coarse ocean grid (avoids land-zero bias at coast)
    w_ocean = c_ocean.astype(np.float64)
    num = gaussian_filter(raw_score * w_ocean, sigma=0.85, mode="nearest")
    den = gaussian_filter(w_ocean, sigma=0.85, mode="nearest")
    smooth_coarse = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)

    # Interpolate smoothly onto target (grid_lats, grid_lons)
    interp = RegularGridInterpolator(
        (coarse_lats, coarse_lons),
        smooth_coarse,
        method="linear",
        bounds_error=False,
        fill_value=None,
    )
    g_la, g_lo = np.meshgrid(
        np.asarray(grid_lats, dtype=np.float64),
        np.asarray(grid_lons, dtype=np.float64),
        indexing="ij",
    )
    pts = np.column_stack(
        [
            np.clip(g_la.ravel(), coarse_lats[0], coarse_lats[-1]),
            np.clip(g_lo.ravel(), coarse_lons[0], coarse_lons[-1]),
        ]
    )
    l_debris = np.clip(interp(pts).reshape(g_la.shape), 0.0, 1.0)
    # Zero strictly on land cells
    l_debris = np.where(bathy_regional.is_land(g_la, g_lo), 0.0, l_debris)

    summary_df = pd.DataFrame(rows)
    # Summarize specifically over the Cabo Hall – CBS shelf corridor vs Isla Nueva sector
    shelf_m = (
        (summary_df["release_lat"] >= -55.20)
        & (summary_df["release_lat"] <= -54.94)
        & (summary_df["release_lon"] >= -65.80)
        & (summary_df["release_lon"] <= -65.05)
    )
    nueva_m = (summary_df["release_lon"] <= -66.20) & (summary_df["release_lat"] <= -55.15)
    summary_df.attrs["overall_hit_rate_any"] = float(hit_any.mean()) if n_total > 0 else 0.0
    summary_df.attrs["overall_hit_rate_east"] = float(hit_east.mean()) if n_total > 0 else 0.0
    summary_df.attrs["overall_hit_rate_west"] = float(hit_west.mean()) if n_total > 0 else 0.0
    summary_df.attrs["shelf_corridor_hit_rate_any"] = (
        float(summary_df.loc[shelf_m, "hit_rate_any"].mean()) if shelf_m.any() else 0.0
    )
    summary_df.attrs["shelf_corridor_hit_rate_east"] = (
        float(summary_df.loc[shelf_m, "hit_rate_east"].mean()) if shelf_m.any() else 0.0
    )
    summary_df.attrs["isla_nueva_hit_rate_any"] = (
        float(summary_df.loc[nueva_m, "hit_rate_any"].mean()) if nueva_m.any() else 0.0
    )
    summary_df.attrs["wind_mode"] = str(wind_mode)
    summary_df.attrs["seed"] = int(seed)
    return l_debris, summary_df


# ---------------------------------------------------------------------------
# 5. Seabed Oil Seepage Ascent + Fresh Surface Slick Spatial Likelihood Grid
# ---------------------------------------------------------------------------


def seepage_oil_likelihood_grid(
    ocean: OceanCurrentField,
    era5: ERA5WindField,
    bathy_priority: BathymetryGrid,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    target_lat: float,
    target_lon: float,
    target_sigma_km: float = 3.5,
    w_rise_ms: float = 0.10,
    subsurface_factor: float = 0.70,
    windage_frac: float = 0.03,
    ekman_left_deg: float = 15.0,
    t_sighting_hr: float = T_SIGHTING_OCT19_HR,
) -> np.ndarray:
    """Evaluate spatial likelihood ``L_seep(lat, lon)`` that seabed seepage matches an aerial oil sighting.

    Models:
      1. Buoyant Bunker C droplet/globule ascent from seabed depth ``D(lat, lon)`` at ``w_rise = 0.10 m/s``
         advected horizontally by ``0.70 * u_curr`` during ascent.
      2. Fresh surface slick visibility window ``tau_vis in [1.0, 8.0] hr`` advected by Oct 18–19
         NOAA GDP ocean currents plus 3% windage deflected 15° LEFT (Southern Hemisphere Ekman).
      3. Marginalized Gaussian match to ``(target_lat, target_lon)`` combining sighting error
         ``target_sigma_km`` with eddy/tidal plume-dispersion variance.
    """
    lats = np.asarray(grid_lats, dtype=np.float64)
    lons = np.asarray(grid_lons, dtype=np.float64)
    la2d, lo2d = np.meshgrid(lats, lons, indexing="ij")

    depth = bathy_priority.depth_m(la2d, lo2d)
    ocean_mask = (~bathy_priority.is_land(la2d, lo2d)) & np.isfinite(depth) & (depth >= MIN_INIT_OCEAN_DEPTH_M)

    # 1. Buoyant seabed-to-surface ascent displacement
    tau_rise_s = np.where(ocean_mask, depth / max(float(w_rise_ms), 1e-3), 0.0)
    uc, vc = ocean.uv_mean(la2d, lo2d)
    su, sv = ocean.eddy_sigma(la2d, lo2d)
    dx_rise = subsurface_factor * uc * tau_rise_s
    dy_rise = subsurface_factor * vc * tau_rise_s
    lat_surf, lon_surf = step_latlon(la2d, lo2d, dx_rise, dy_rise)

    # Surface ocean current at surfacing location
    uc_s, vc_s = ocean.uv_mean(lat_surf, lon_surf)

    # Oct 18-19 (t in [t_sighting_hr - 8, t_sighting_hr]) hourly winds (unscaled synoptic Oct 18-19)
    # Note: the Oct 15 frontal Gaussian amplification is ~1.0000 by Oct 18-19 (t=127..135 hr).
    tau_vis_vals = np.linspace(1.0, 8.0, 8, dtype=np.float64)

    # Pre-average hourly ERA5 wind vectors over [t_sighting_hr - tau, t_sighting_hr] cleanly
    # Evaluate ERA5 on the grid at 1-hour intervals over [t_sighting - 8, t_sighting]
    t_samples = t_sighting_hr - np.arange(0.0, 8.5, 1.0)  # 9 timestamps: t, t-1, ..., t-8
    uw_hist = np.empty((len(t_samples),) + la2d.shape, dtype=np.float64)
    vw_hist = np.empty((len(t_samples),) + la2d.shape, dtype=np.float64)
    for k, tk in enumerate(t_samples):
        u_k, v_k = era5.uv_wind(lat_surf, lon_surf, float(tk), scale_factor=1.0)
        uw_hist[k] = u_k
        vw_hist[k] = v_k

    cos_tgt = float(np.cos(np.deg2rad(target_lat)))
    # Eddy velocity magnitude for diffusive plume spread (km/sqrt(hr) correlated over T_L=6 hr)
    eddy_rms_ms = np.hypot(su, sv) / np.sqrt(2.0)

    lik_accum = np.zeros_like(la2d, dtype=np.float64)
    for idx_tau, tau_hr in enumerate(tau_vis_vals, start=1):
        # Mean wind over the fresh slick's lifetime [t_sighting - tau_hr, t_sighting]
        uw_mean = np.mean(uw_hist[: idx_tau + 1], axis=0)
        vw_mean = np.mean(vw_hist[: idx_tau + 1], axis=0)
        u_ek, v_ek = deflect_vector_left(windage_frac * uw_mean, windage_frac * vw_mean, ekman_left_deg)

        dt_s = float(tau_hr) * 3600.0
        dx_surf = (uc_s + u_ek) * dt_s
        dy_surf = (vc_s + v_ek) * dt_s
        lat_slick, lon_slick = step_latlon(lat_surf, lon_surf, dx_surf, dy_surf)

        # Geodesic-equivalent distance (km) to observed oil slick target
        dy_km = (lat_slick - target_lat) * 111.32
        dx_km = (lon_slick - target_lon) * (111.32 * cos_tgt)
        dist2_km2 = dx_km * dx_km + dy_km * dy_km

        # Taylor correlated dispersion variance + semidiurnal tidal-phase uncertainty over tau_hr
        # For Ornstein-Uhlenbeck with T_L = 6 hr: var(x) = 2 * sigma_u^2 * T_L^2 * (tau/T_L - 1 + exp(-tau/T_L))
        x_tl = float(tau_hr) / DEFAULT_TL_HR
        ou_factor = max(0.0, 2.0 * (DEFAULT_TL_HR * 3600.0) ** 2 * (x_tl - 1.0 + np.exp(-x_tl)))
        sigma_eddy_km2 = (eddy_rms_ms ** 2) * ou_factor / 1e6
        # Semidiurnal tidal displacement RMS on shelf (~0.65 m/s * sin(pi*tau/12.42) / omega)
        tide_excursion_km = 2.6 * abs(np.sin(np.pi * float(tau_hr) / 12.4206))
        sigma_eff2 = float(target_sigma_km) ** 2 + sigma_eddy_km2 + tide_excursion_km ** 2

        # Normalized 2D Gaussian kernel scaled by target_sigma_km^2 so values stay O(1)
        weight_tau = (float(target_sigma_km) ** 2 / sigma_eff2) * np.exp(-0.5 * dist2_km2 / sigma_eff2)
        lik_accum += weight_tau

    l_seep = lik_accum / float(len(tau_vis_vals))
    l_seep = np.where(ocean_mask, l_seep, 0.0)
    max_val = float(np.max(l_seep))
    if max_val > 0.0:
        l_seep = l_seep / max_val
    return np.asarray(l_seep, dtype=np.float64)
