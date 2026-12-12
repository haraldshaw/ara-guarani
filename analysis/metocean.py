"""Metocean forcing, 1958 geostrophic storm validation, tides, waves, and real drifter benchmarks.

Implements all real-data atmospheric, oceanographic, tidal, wave-hazard, and satellite-drifter
components for the forensic reconstruction of ARA Guaraní (R-7, October 1958):

1. NOAA Global Hourly ISD 1958 station parser (`load_isd_station`) for Ushuaia, Río Gallegos,
   Puerto Williams, and Islotes Evangelistas (Oct 13-21, 1958).
2. Geostrophic wind & ERA5 pre-satellite mesoscale storm-bias validation
   (`compute_geostrophic_validation`) using the 1958-10-15T18:00Z meridional SLP gradient
   between Ushuaia (982.2 hPa, 70 kn SW) and Río Gallegos (998.9 hPa, 60 kn SW).
3. Fast vectorized 3D ERA5 hourly wind/pressure interpolator (`ERA5WindField`) covering
   the 5x7 regional Drake/Malvinas grid plus the 4 offshore corridor time series and
   time-localized frontal storm amplification calibration.
4. Fast vectorized NOAA AOML Global Drifter Program October mean current, SST, and eddy
   variance field (`OceanCurrentField`) with EDT-based coastal shelf gap filling and
   preserved raw validity masks / nearest-valid-cell distances.
5. Astronomical lunar spring-tide analysis and M2+S2 semidiurnal tidal stream model
   (`TidalStreamModel`) calibrated to Estrecho de Le Maire and South Península Mitre.
6. JONSWAP/SMB + Southern Ocean swell wave model, Stokes drift, and wave-action opposing-
   current steepening / tide-rip hazard diagnostics (`wave_and_hazard_metrics`).
7. Real satellite-tracked NOAA GDP 6-hour drifter loader and empirical 24-96 hr Cabo Hall
   gate validation (`load_real_drifters`, `empirical_drifter_validation`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

try:
    from data_catalog import (
        CASUALTY_DATE,
        ISD_STATIONS_1958,
        KNOT_TO_MS,
        LANDMARKS,
        NEW_MOON_OCT1958_UTC,
        NM_TO_M,
    )
    from fetch import CACHE
    from geodesy import GEOD
except ImportError:  # pragma: no cover
    from .data_catalog import (
        CASUALTY_DATE,
        ISD_STATIONS_1958,
        KNOT_TO_MS,
        LANDMARKS,
        NEW_MOON_OCT1958_UTC,
        NM_TO_M,
    )
    from .fetch import CACHE
    from .geodesy import GEOD

# Canonical simulation reference epoch: hours since 1958-10-14T00:00:00 UTC
REF_EPOCH_UTC = datetime(1958, 10, 14, 0, 0, tzinfo=timezone.utc)

# Physical constants
OMEGA_EARTH_RAD_S = 7.2921159e-5   # Earth sidereal rotation rate (rad/s)
GRAVITY_MS2 = 9.80665              # Standard gravity (m/s^2)
RHO_AIR_SEA_LEVEL = 1.225          # Standard marine sea-level air density (kg/m^3)
EARTH_MEAN_RADIUS_KM = 6371.0088   # Mean volumetric Earth radius (km)

# Astronomical / tidal constants
SYNODIC_MONTH_DAYS = 29.530588853
T_M2_HR = 12.4206012               # Principal lunar semidiurnal M2 period (hours)
T_S2_HR = 12.0000000               # Principal solar semidiurnal S2 period (hours)
OMEGA_M2_RAD_HR = 2.0 * np.pi / T_M2_HR
OMEGA_S2_RAD_HR = 2.0 * np.pi / T_S2_HR
PATAGONIAN_AGE_OF_TIDE_DAYS = 2.0  # Patagonian Shelf / Le Maire spring lag after syzygy (~2 days)
S2_TO_M2_RATIO = 0.32              # Typical Patagonian Shelf / Tierra del Fuego S2/M2 ratio

# Corridor point metadata matching fetch.ERA5_CORRIDOR_PTS order
CORRIDOR_POINT_KEYS: tuple[str, ...] = (
    "isla_nueva_sw",
    "cabo_hall_s",
    "cabo_buen_suceso_161",
    "estrecho_le_maire_s",
)

# Isla de los Estados representative shoreline waypoints for drifter proximity checks
_ISLA_ESTADOS_WAYPOINTS: tuple[tuple[float, float], ...] = (
    (-54.875, -64.701),  # Bahía Franklin (SW)
    (-54.804, -64.684),  # Bahía Crossley (NW)
    (-54.835, -64.550),  # South-west coast
    (-54.767, -64.600),  # Bahía Flinders (N)
    (-54.780, -64.350),  # Central coast
    (-54.765, -64.150),  # East-central coast
    (-54.750, -63.950),  # Cabo San Juan approach
    (-54.733, -63.733),  # Cabo San Juan / Eastern coast (ARA Diaguita debris recovery)
)


def to_hours_since_ref(dt_utc: datetime) -> float:
    """Convert a timezone-aware UTC datetime to hours since `REF_EPOCH_UTC`."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    return (dt_utc - REF_EPOCH_UTC).total_seconds() / 3600.0


def met_speed_dir_to_uv(
    speed_ms: np.ndarray | float, dir_from_deg: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind (speed, FROM direction deg) to oceanographic TO (u, v) m/s.

    Wind FROM 230 deg (SW) blows TOWARD 050 deg (NE): u > 0 (eastward), v > 0 (northward).
    """
    spd = np.asarray(speed_ms, dtype=float)
    d_rad = np.deg2rad(np.asarray(dir_from_deg, dtype=float))
    u = -spd * np.sin(d_rad)
    v = -spd * np.cos(d_rad)
    return u, v


def load_isd_station(station_key: str, cache_dir: Path = CACHE) -> pd.DataFrame:
    """Parse a 1958 NOAA Global Hourly ISD CSV cleanly for Oct 13-21, 1958.

    Parameters
    ----------
    station_key:
        Key in `data_catalog.ISD_STATIONS_1958` (e.g. ``"ushuaia"``, ``"rio_gallegos"``,
        ``"puerto_williams"``, ``"evangelistas"``).
    cache_dir:
        Directory containing cached `isd_1958_*.csv` files.

    Returns
    -------
    pd.DataFrame
        Chronologically sorted observations for 1958-10-13T00:00Z through 1958-10-21T23:59Z
        with columns: ``time_utc``, ``hours_since_ref``, ``slp_hpa``, ``wind_dir_deg``,
        ``wind_speed_ms``, ``wind_speed_kn``, ``u_ms``, ``v_ms``, ``temp_c``.
    """
    if station_key not in ISD_STATIONS_1958:
        raise KeyError(
            f"Unknown ISD station_key '{station_key}'. Expected one of {sorted(ISD_STATIONS_1958)}."
        )
    meta = ISD_STATIONS_1958[station_key]
    csv_path = Path(cache_dir) / meta["filename"]
    raw = pd.read_csv(csv_path, usecols=["DATE", "WND", "SLP", "TMP"], low_memory=False)

    times = pd.to_datetime(raw["DATE"], utc=True, errors="coerce")
    t_start = pd.Timestamp("1958-10-13T00:00:00Z")
    t_end = pd.Timestamp("1958-10-22T00:00:00Z")
    mask = (times >= t_start) & (times < t_end)
    sub = raw.loc[mask].copy()
    sub_times = times.loc[mask]

    # Parse WND: "dir_deg,dir_qc,type_code,speed_tenths_ms,speed_qc"
    wnd_parts = sub["WND"].fillna("").astype(str).str.split(",", expand=True)
    if wnd_parts.shape[1] < 5:
        for col_i in range(wnd_parts.shape[1], 5):
            wnd_parts[col_i] = ""

    raw_dir = pd.to_numeric(wnd_parts[0], errors="coerce").to_numpy(dtype=float)
    dir_qc = wnd_parts[1].astype(str).to_numpy()
    wnd_type = wnd_parts[2].astype(str).to_numpy()
    raw_spd = pd.to_numeric(wnd_parts[3], errors="coerce").to_numpy(dtype=float)
    spd_qc = wnd_parts[4].astype(str).to_numpy()

    bad_dir = (~np.isfinite(raw_dir)) | (raw_dir >= 999.0) | (raw_dir < 0.0) | np.isin(dir_qc, ["3", "7"])
    wind_dir_deg = np.where(bad_dir, np.nan, raw_dir)

    bad_spd = (~np.isfinite(raw_spd)) | (raw_spd >= 9999.0) | (raw_spd < 0.0) | np.isin(spd_qc, ["3", "7"])
    wind_speed_ms = np.where(bad_spd, np.nan, raw_spd / 10.0)
    wind_speed_kn = wind_speed_ms / KNOT_TO_MS

    # Meteorological FROM -> oceanographic TO components; calm winds (speed == 0) have u=v=0
    dir_rad = np.deg2rad(np.where(np.isfinite(wind_dir_deg), wind_dir_deg, 0.0))
    valid_vec = np.isfinite(wind_speed_ms) & np.isfinite(wind_dir_deg)
    is_calm = np.isfinite(wind_speed_ms) & ((wind_speed_ms == 0.0) | (wnd_type == "C"))

    u_ms = np.full(len(sub), np.nan, dtype=float)
    v_ms = np.full(len(sub), np.nan, dtype=float)
    u_ms[valid_vec] = -wind_speed_ms[valid_vec] * np.sin(dir_rad[valid_vec])
    v_ms[valid_vec] = -wind_speed_ms[valid_vec] * np.cos(dir_rad[valid_vec])
    u_ms[is_calm] = 0.0
    v_ms[is_calm] = 0.0

    # Parse SLP: "slp_tenths_hpa,qc" (missing: 99999)
    slp_parts = sub["SLP"].fillna("").astype(str).str.split(",", expand=True)
    if slp_parts.shape[1] < 2:
        for col_i in range(slp_parts.shape[1], 2):
            slp_parts[col_i] = ""
    raw_slp = pd.to_numeric(slp_parts[0], errors="coerce").to_numpy(dtype=float)
    slp_qc = slp_parts[1].astype(str).to_numpy()
    bad_slp = (~np.isfinite(raw_slp)) | (raw_slp >= 99999.0) | (raw_slp <= 0.0) | np.isin(slp_qc, ["3", "7"])
    slp_hpa = np.where(bad_slp, np.nan, raw_slp / 10.0)

    # Parse TMP: "+0128,1" or "-0015,1" (missing: +9999 / -9999 / 9999)
    tmp_parts = sub["TMP"].fillna("").astype(str).str.split(",", expand=True)
    if tmp_parts.shape[1] < 2:
        for col_i in range(tmp_parts.shape[1], 2):
            tmp_parts[col_i] = ""
    raw_tmp = pd.to_numeric(tmp_parts[0], errors="coerce").to_numpy(dtype=float)
    tmp_qc = tmp_parts[1].astype(str).to_numpy()
    bad_tmp = (~np.isfinite(raw_tmp)) | (np.abs(raw_tmp) >= 9999.0) | np.isin(tmp_qc, ["3", "7"])
    temp_c = np.where(bad_tmp, np.nan, raw_tmp / 10.0)

    hours_since_ref = (sub_times - pd.Timestamp(REF_EPOCH_UTC)).dt.total_seconds().to_numpy(dtype=float) / 3600.0

    out = pd.DataFrame(
        {
            "time_utc": sub_times.to_numpy(),
            "hours_since_ref": hours_since_ref,
            "slp_hpa": slp_hpa,
            "wind_dir_deg": wind_dir_deg,
            "wind_speed_ms": wind_speed_ms,
            "wind_speed_kn": wind_speed_kn,
            "u_ms": u_ms,
            "v_ms": v_ms,
            "temp_c": temp_c,
        }
    )
    out["time_utc"] = pd.to_datetime(out["time_utc"], utc=True)
    out = out.sort_values("time_utc").reset_index(drop=True)
    return out


class ERA5WindField:
    """Fast vectorized 3D space-time ERA5 hourly wind and MSLP field for Oct 13-21, 1958."""

    def __init__(self, path: Path | None = None, cache_dir: Path = CACHE) -> None:
        self.cache_dir = Path(cache_dir)
        self.path = Path(path) if path is not None else (self.cache_dir / "era5_1958_oct13_21.json")
        payload = json.loads(self.path.read_text())

        self.lats = np.asarray(payload["requested_grid_lats"], dtype=float)
        self.lons = np.asarray(payload["requested_grid_lons"], dtype=float)
        self.corridor_pts = [tuple(pt) for pt in payload["requested_corridor_pts"]]
        self._raw_points = payload["points"]

        n_lat = len(self.lats)
        n_lon = len(self.lons)
        n_grid = n_lat * n_lon
        if len(self._raw_points) != n_grid + len(self.corridor_pts):
            raise ValueError(
                f"Expected {n_grid} grid + {len(self.corridor_pts)} corridor points, "
                f"found {len(self._raw_points)}"
            )

        raw_times = self._raw_points[0]["hourly"]["time"]
        self.times_utc = pd.to_datetime(raw_times, utc=True)
        self.hours_since_ref = (
            (self.times_utc - pd.Timestamp(REF_EPOCH_UTC)).total_seconds().to_numpy(dtype=float) / 3600.0
        )
        n_time = len(self.hours_since_ref)

        # Precompute 3D arrays (n_time, n_lat, n_lon)
        self.u10_ms = np.empty((n_time, n_lat, n_lon), dtype=float)
        self.v10_ms = np.empty((n_time, n_lat, n_lon), dtype=float)
        self.gust10_ms = np.empty((n_time, n_lat, n_lon), dtype=float)
        self.mslp_hpa = np.empty((n_time, n_lat, n_lon), dtype=float)
        self.w100_ms = np.empty((n_time, n_lat, n_lon), dtype=float)
        self.temp2m_c = np.empty((n_time, n_lat, n_lon), dtype=float)

        for i in range(n_lat):
            for j in range(n_lon):
                h = self._raw_points[i * n_lon + j]["hourly"]
                ws = np.asarray(h["wind_speed_10m"], dtype=float)
                wd = np.asarray(h["wind_direction_10m"], dtype=float)
                u, v = met_speed_dir_to_uv(ws, wd)
                self.u10_ms[:, i, j] = u
                self.v10_ms[:, i, j] = v
                self.gust10_ms[:, i, j] = np.asarray(h["wind_gusts_10m"], dtype=float)
                self.mslp_hpa[:, i, j] = np.asarray(h["pressure_msl"], dtype=float)
                self.w100_ms[:, i, j] = np.asarray(h["wind_speed_100m"], dtype=float)
                self.temp2m_c[:, i, j] = np.asarray(h["temperature_2m"], dtype=float)

        self._t_min = float(self.hours_since_ref[0])
        self._t_max = float(self.hours_since_ref[-1])
        self._lat_min = float(self.lats[0])
        self._lat_max = float(self.lats[-1])
        self._lon_min = float(self.lons[0])
        self._lon_max = float(self.lons[-1])

        axes = (self.hours_since_ref, self.lats, self.lons)
        self._interp_u10 = RegularGridInterpolator(axes, self.u10_ms, method="linear")
        self._interp_v10 = RegularGridInterpolator(axes, self.v10_ms, method="linear")
        self._interp_mslp = RegularGridInterpolator(axes, self.mslp_hpa, method="linear")
        self._interp_gust10 = RegularGridInterpolator(axes, self.gust10_ms, method="linear")
        self._interp_w100 = RegularGridInterpolator(axes, self.w100_ms, method="linear")

    def _prepare_query(
        self,
        lat: float | np.ndarray,
        lon: float | np.ndarray,
        hours_since_ref: float | np.ndarray,
    ) -> tuple[np.ndarray, tuple[int, ...], np.ndarray]:
        b_t, b_lat, b_lon = np.broadcast_arrays(
            np.asarray(hours_since_ref, dtype=float),
            np.asarray(lat, dtype=float),
            np.asarray(lon, dtype=float),
        )
        shape = b_lat.shape
        pts = np.column_stack(
            [
                np.clip(b_t.ravel(), self._t_min, self._t_max),
                np.clip(b_lat.ravel(), self._lat_min, self._lat_max),
                np.clip(b_lon.ravel(), self._lon_min, self._lon_max),
            ]
        )
        return pts, shape, b_t

    def uv_wind(
        self,
        lat: float | np.ndarray,
        lon: float | np.ndarray,
        hours_since_ref: float | np.ndarray,
        scale_factor: float | np.ndarray | Callable[[np.ndarray], np.ndarray] = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return interpolated 10 m wind vector ``(u_ms, v_ms)`` (TO convention, m/s).

        Accepts scalars or broadcastable 1D/ND NumPy arrays; out-of-bounds coordinates and
        times are cleanly clipped to the ERA5 domain. ``scale_factor`` may be a scalar,
        an array broadcastable with ``hours_since_ref``, or a callable ``fn(hours_since_ref)``.
        """
        pts, shape, b_t = self._prepare_query(lat, lon, hours_since_ref)
        u = self._interp_u10(pts).reshape(shape)
        v = self._interp_v10(pts).reshape(shape)
        if callable(scale_factor):
            sf = np.asarray(scale_factor(b_t), dtype=float)
        else:
            sf = np.asarray(scale_factor, dtype=float)
        return np.asarray(u * sf, dtype=float), np.asarray(v * sf, dtype=float)

    def mslp(
        self,
        lat: float | np.ndarray,
        lon: float | np.ndarray,
        hours_since_ref: float | np.ndarray,
    ) -> np.ndarray:
        """Return interpolated mean sea-level pressure (hPa), clipping bounds cleanly."""
        pts, shape, _ = self._prepare_query(lat, lon, hours_since_ref)
        return np.asarray(self._interp_mslp(pts).reshape(shape), dtype=float)

    def corridor_timeseries(self) -> pd.DataFrame:
        """Return hourly time series DataFrame for the 4 offshore corridor ERA5 points."""
        n_grid = len(self.lats) * len(self.lons)
        frames: list[pd.DataFrame] = []
        for idx, (req_lat, req_lon) in enumerate(self.corridor_pts):
            pt = self._raw_points[n_grid + idx]
            h = pt["hourly"]
            ws10 = np.asarray(h["wind_speed_10m"], dtype=float)
            wd10 = np.asarray(h["wind_direction_10m"], dtype=float)
            wg10 = np.asarray(h["wind_gusts_10m"], dtype=float)
            w100 = np.asarray(h["wind_speed_100m"], dtype=float)
            p_msl = np.asarray(h["pressure_msl"], dtype=float)
            t2m = np.asarray(h["temperature_2m"], dtype=float)
            u10, v10 = met_speed_dir_to_uv(ws10, wd10)
            key = CORRIDOR_POINT_KEYS[idx] if idx < len(CORRIDOR_POINT_KEYS) else f"corridor_{idx}"
            frames.append(
                pd.DataFrame(
                    {
                        "point_key": key,
                        "point_index": idx,
                        "requested_lat": float(req_lat),
                        "requested_lon": float(req_lon),
                        "grid_lat": float(pt["latitude"]),
                        "grid_lon": float(pt["longitude"]),
                        "time_utc": self.times_utc,
                        "hours_since_ref": self.hours_since_ref,
                        "wind_speed_10m_ms": ws10,
                        "wind_speed_10m_kn": ws10 / KNOT_TO_MS,
                        "wind_dir_10m_deg": wd10,
                        "u10_ms": u10,
                        "v10_ms": v10,
                        "wind_gusts_10m_ms": wg10,
                        "wind_gusts_10m_kn": wg10 / KNOT_TO_MS,
                        "wind_speed_100m_ms": w100,
                        "wind_speed_100m_kn": w100 / KNOT_TO_MS,
                        "mslp_hpa": p_msl,
                        "temp_2m_c": t2m,
                    }
                )
            )
        return pd.concat(frames, ignore_index=True)

    def storm_bias_calibration(self, cache_dir: Path = CACHE) -> dict:
        """Compare ERA5 against 1958 ISD stations and CN Irigoin's 80-100 kn report.

        Returns station-by-station storm diagnostics, geostrophic validation, and a
        time-localized Gaussian frontal amplification function centered on the observed
        1958-10-15T18:00Z storm peak (`hours_since_ref = 42.0`, `sigma_hr = 9.0`) that
        leaves post-storm Oct 17-21 synoptic winds near 1.0x for unbiased sensitivity tests.
        """
        cdir = Path(cache_dir)
        geo = compute_geostrophic_validation(cache_dir=cdir)

        orographic_notes = {
            "ushuaia": "Exposed to SW Beagle Channel funneling; captured deep 982.2 hPa core & 70 kn peak.",
            "rio_gallegos": "Open Patagonian steppe airport; low SLP RMSE (~2.3 hPa) & 60 kn SW storm peak.",
            "puerto_williams": "Confirmed 984.0 hPa deep pressure core; anemometer sheltered behind Isla Navarino.",
        }

        station_stats: dict[str, dict] = {}
        for key in ("ushuaia", "rio_gallegos", "puerto_williams"):
            obs = load_isd_station(key, cache_dir=cdir)
            meta = ISD_STATIONS_1958[key]
            hrs = obs["hours_since_ref"].to_numpy(dtype=float)
            u_e, v_e = self.uv_wind(meta["lat"], meta["lon"], hrs)
            era_ws = np.hypot(u_e, v_e)
            era_p = self.mslp(meta["lat"], meta["lon"], hrs)

            obs_ws = obs["wind_speed_ms"].to_numpy(dtype=float)
            obs_p = obs["slp_hpa"].to_numpy(dtype=float)
            storm_mask = (hrs >= 36.0) & (hrs <= 54.0)  # Oct 15 12Z .. Oct 16 06Z

            obs_max = float(np.nanmax(obs_ws[storm_mask]))
            era_max = float(np.nanmax(era_ws[storm_mask]))
            valid_p = np.isfinite(obs_p) & np.isfinite(era_p)
            p_diff = era_p[valid_p] - obs_p[valid_p]

            station_stats[key] = {
                "station_name": meta["name"],
                "obs_max_storm_ms": obs_max,
                "obs_max_storm_kn": obs_max / KNOT_TO_MS,
                "era5_max_storm_ms": era_max,
                "era5_max_storm_kn": era_max / KNOT_TO_MS,
                "storm_peak_ratio": obs_max / era_max if era_max > 0 else np.nan,
                "obs_min_slp_hpa": float(np.nanmin(obs_p[storm_mask])),
                "era5_min_slp_hpa": float(np.nanmin(era_p[storm_mask])),
                "slp_bias_era5_minus_obs_hpa": float(np.mean(p_diff)),
                "slp_rmse_hpa": float(np.sqrt(np.mean(p_diff**2))),
                "obs_mean_all_ms": float(np.nanmean(obs_ws)),
                "era5_mean_all_ms": float(np.nanmean(era_ws)),
                "orographic_note": orographic_notes[key],
            }

        frontal_peak_hour = 42.0   # 1958-10-15T18:00Z simultaneous Ushuaia/RG storm peak
        frontal_sigma_hr = 9.0     # Smooth ~21 hr FWHM frontal envelope (Oct 15 09Z .. Oct 16 09Z)
        recommended_peak_scale = float(geo["era5_mesoscale_ratio"])
        rg_ratio = float(station_stats["rio_gallegos"]["storm_peak_ratio"])

        def amplification_fn(
            hours_since_ref: float | np.ndarray,
            peak_scale: float = recommended_peak_scale,
        ) -> np.ndarray:
            """Time-localized Gaussian frontal storm amplification factor >= 1.0."""
            t = np.asarray(hours_since_ref, dtype=float)
            envelope = np.exp(-0.5 * ((t - frontal_peak_hour) / frontal_sigma_hr) ** 2)
            return np.asarray(1.0 + (peak_scale - 1.0) * envelope, dtype=float)

        return {
            "stations": station_stats,
            "geostrophic_validation": geo,
            "irigoin_cta2_report_kn": (80.0, 100.0),
            "irigoin_cta2_midpoint_ms": 90.0 * KNOT_TO_MS,
            "frontal_peak_hour": frontal_peak_hour,
            "frontal_sigma_hr": frontal_sigma_hr,
            "recommended_peak_scale": recommended_peak_scale,
            "sensitivity_scales": {
                "unscaled": 1.0,
                "conservative_rio_gallegos": rg_ratio,
                "nominal_geostrophic": recommended_peak_scale,
                "upper_irigoin": 2.5,
            },
            "amplification_fn": amplification_fn,
        }


def compute_geostrophic_validation(cache_dir: Path = CACHE) -> dict:
    """Validate 1958-10-15T18:00Z geostrophic wind from Ushuaia & Río Gallegos SLP against ERA5.

    Uses the observed meridional SLP difference between Río Gallegos (WMO 87926, -51.633°S)
    and Ushuaia (WMO 87938, -54.800°S) at 1958-10-15T18:00Z to compute the implied geostrophic
    wind ``v_g = |dP/dy| / (rho * |f|)``, compares it against the observed 70 kn (Ushuaia) and
    60 kn (Río Gallegos) SW winds and ERA5 offshore 10 m winds at Cabo Hall, and returns the
    empirical ``era5_mesoscale_ratio`` over the peak Oct 15 12Z - Oct 16 06Z storm window.
    """
    cdir = Path(cache_dir)
    ush = load_isd_station("ushuaia", cache_dir=cdir)
    rg = load_isd_station("rio_gallegos", cache_dir=cdir)

    target_ts = pd.Timestamp("1958-10-15T18:00:00Z")
    ush_row = ush.loc[ush["time_utc"] == target_ts]
    rg_row = rg.loc[rg["time_utc"] == target_ts]
    if ush_row.empty or rg_row.empty:
        raise ValueError("Missing 1958-10-15T18:00Z observation in Ushuaia or Río Gallegos ISD CSV.")
    ush_obs = ush_row.iloc[0]
    rg_obs = rg_row.iloc[0]

    lat_ush = float(ISD_STATIONS_1958["ushuaia"]["lat"])
    lon_ush = float(ISD_STATIONS_1958["ushuaia"]["lon"])
    lat_rg = float(ISD_STATIONS_1958["rio_gallegos"]["lat"])
    lon_rg = float(ISD_STATIONS_1958["rio_gallegos"]["lon"])
    lat_mid = 0.5 * (lat_ush + lat_rg)
    lon_mid = 0.5 * (lon_ush + lon_rg)

    # Exact WGS84 meridional separation dy along mean meridian
    _, _, dy_m = GEOD.inv(lon_mid, lat_ush, lon_mid, lat_rg)
    _, _, station_sep_m = GEOD.inv(lon_ush, lat_ush, lon_rg, lat_rg)

    slp_ush_hpa = float(ush_obs["slp_hpa"])
    slp_rg_hpa = float(rg_obs["slp_hpa"])
    dp_hpa = slp_rg_hpa - slp_ush_hpa       # Northward pressure increase (+16.7 hPa)
    dp_dy_pa_m = (dp_hpa * 100.0) / dy_m    # Pa/m (> 0 northward)

    # Southern Hemisphere Coriolis parameter (negative)
    f_coriolis = float(2.0 * OMEGA_EARTH_RAD_S * np.sin(np.deg2rad(lat_mid)))
    abs_f = abs(f_coriolis)

    # Zonal geostrophic wind u_g = -(1 / (rho * f)) * (dP/dy) > 0 (westerly, blowing eastward)
    u_g_ms = float(-(1.0 / (RHO_AIR_SEA_LEVEL * f_coriolis)) * dp_dy_pa_m)
    v_g_ms = abs(u_g_ms)
    v_g_kn = v_g_ms / KNOT_TO_MS

    # Compare against ERA5 offshore 10 m wind at Cabo Hall corridor point (-55.12, -65.56)
    era5 = ERA5WindField(cache_dir=cdir)
    corr = era5.corridor_timeseries()
    ch = corr.loc[corr["point_key"] == "cabo_hall_s"].reset_index(drop=True)
    ch_18z = ch.loc[ch["time_utc"] == target_ts].iloc[0]

    # Peak storm window: 1958-10-15T12:00Z .. 1958-10-16T06:00Z (hours_since_ref 36..54)
    win = ch.loc[(ch["hours_since_ref"] >= 36.0) & (ch["hours_since_ref"] <= 54.0)]
    era5_ch_18z_ms = float(ch_18z["wind_speed_10m_ms"])
    era5_ch_18z_kn = float(ch_18z["wind_speed_10m_kn"])
    era5_ch_18z_dir_deg = float(ch_18z["wind_dir_10m_deg"])
    era5_ch_18z_slp_hpa = float(ch_18z["mslp_hpa"])

    era5_win_peak_idx = int(win["wind_speed_10m_ms"].idxmax())
    era5_win_peak_ms = float(win.loc[era5_win_peak_idx, "wind_speed_10m_ms"])
    era5_win_peak_kn = float(win.loc[era5_win_peak_idx, "wind_speed_10m_kn"])
    era5_win_peak_time_utc = str(win.loc[era5_win_peak_idx, "time_utc"].isoformat())
    era5_win_mean_ms = float(win["wind_speed_10m_ms"].mean())
    era5_win_mean_kn = float(win["wind_speed_10m_kn"].mean())

    ush_wind_ms = float(ush_obs["wind_speed_ms"])
    ush_wind_kn = float(ush_obs["wind_speed_kn"])
    rg_wind_ms = float(rg_obs["wind_speed_ms"])
    rg_wind_kn = float(rg_obs["wind_speed_kn"])
    obs_mean_ms = 0.5 * (ush_wind_ms + rg_wind_ms)

    # Peak-to-peak mesoscale underestimation ratio across Oct 15 12Z - Oct 16 06Z window
    # (insensitive to ERA5's pre-satellite ~12 h frontal phase lag)
    era5_mesoscale_ratio = v_g_ms / era5_win_peak_ms
    obs_to_era5_peak_ratio = obs_mean_ms / era5_win_peak_ms
    era5_instantaneous_ratio_18z = v_g_ms / era5_ch_18z_ms
    era5_window_mean_ratio = v_g_ms / era5_win_mean_ms

    return {
        "timestamp_utc": "1958-10-15T18:00:00Z",
        "ushuaia_slp_hpa": slp_ush_hpa,
        "rio_gallegos_slp_hpa": slp_rg_hpa,
        "dp_hpa": dp_hpa,
        "dy_km": dy_m / 1000.0,
        "station_separation_km": station_sep_m / 1000.0,
        "dp_dy_pa_m": dp_dy_pa_m,
        "dp_dy_hpa_per_100km": dp_dy_pa_m * 1000.0,
        "lat_mid_deg": lat_mid,
        "f_coriolis": f_coriolis,
        "abs_f_coriolis": abs_f,
        "rho_kg_m3": RHO_AIR_SEA_LEVEL,
        "u_g_ms": u_g_ms,
        "v_g_ms": v_g_ms,
        "v_g_kn": v_g_kn,
        "ushuaia_wind_ms": ush_wind_ms,
        "ushuaia_wind_kn": ush_wind_kn,
        "ushuaia_wind_dir_deg": float(ush_obs["wind_dir_deg"]),
        "rio_gallegos_wind_ms": rg_wind_ms,
        "rio_gallegos_wind_kn": rg_wind_kn,
        "rio_gallegos_wind_dir_deg": float(rg_obs["wind_dir_deg"]),
        "obs_mean_wind_ms": obs_mean_ms,
        "obs_mean_wind_kn": obs_mean_ms / KNOT_TO_MS,
        "era5_cabo_hall_18z_ms": era5_ch_18z_ms,
        "era5_cabo_hall_18z_kn": era5_ch_18z_kn,
        "era5_cabo_hall_18z_dir_deg": era5_ch_18z_dir_deg,
        "era5_cabo_hall_18z_slp_hpa": era5_ch_18z_slp_hpa,
        "era5_window": "1958-10-15T12:00Z..1958-10-16T06:00Z",
        "era5_cabo_hall_window_peak_ms": era5_win_peak_ms,
        "era5_cabo_hall_window_peak_kn": era5_win_peak_kn,
        "era5_cabo_hall_window_peak_time_utc": era5_win_peak_time_utc,
        "era5_cabo_hall_window_mean_ms": era5_win_mean_ms,
        "era5_cabo_hall_window_mean_kn": era5_win_mean_kn,
        "era5_mesoscale_ratio": era5_mesoscale_ratio,
        "obs_to_era5_peak_ratio": obs_to_era5_peak_ratio,
        "era5_instantaneous_ratio_18z": era5_instantaneous_ratio_18z,
        "era5_window_mean_ratio": era5_window_mean_ratio,
    }


def _fill_coastal_grid(
    arr: np.ndarray, dlat_km: float, dlon_km: float, relax_steps: int = 6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill NaN coastal cells from nearest valid ocean neighbor via physical-distance EDT.

    Preserves all originally valid ocean cells verbatim while relaxing only originally-missing
    cells so coastal shelf interpolations (Cabo Hall / Cabo Buen Suceso) are smooth and finite.
    """
    valid = np.isfinite(arr)
    if not np.any(valid):
        raise ValueError("Cannot fill ocean grid with zero valid cells.")
    dist_km, indices = distance_transform_edt(
        ~valid,
        sampling=(dlat_km, dlon_km),
        return_distances=True,
        return_indices=True,
    )
    filled = arr[indices[0], indices[1]].astype(float, copy=True)
    missing = ~valid
    if np.any(missing) and relax_steps > 0:
        for _ in range(relax_steps):
            up = np.roll(filled, -1, axis=0)
            up[-1, :] = filled[-1, :]
            dn = np.roll(filled, 1, axis=0)
            dn[0, :] = filled[0, :]
            rt = np.roll(filled, -1, axis=1)
            rt[:, -1] = filled[:, -1]
            lt = np.roll(filled, 1, axis=1)
            lt[:, 0] = filled[:, 0]
            filled[missing] = 0.25 * (up[missing] + dn[missing] + rt[missing] + lt[missing])
    return filled, valid, dist_km


def _latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    la = np.deg2rad(lat_deg)
    lo = np.deg2rad(lon_deg)
    cos_la = np.cos(la)
    return np.column_stack([cos_la * np.cos(lo), cos_la * np.sin(lo), np.sin(la)])


class OceanCurrentField:
    """NOAA AOML Global Drifter Program October mean velocity, SST, and eddy diffusivity field."""

    EDDY_SIGMA_FLOOR_MS = 0.08
    EDDY_SIGMA_CAP_MS = 0.80

    def __init__(self, cache_dir: Path = CACHE) -> None:
        self.cache_dir = Path(cache_dir)
        mean_df = pd.read_csv(self.cache_dir / "gdp_monthlymeans_oct.csv", skiprows=[1])
        var_df = pd.read_csv(self.cache_dir / "gdp_currentvariance.csv", skiprows=[1])

        self.lats = np.sort(mean_df["latitude"].unique().astype(float))
        self.lons = np.sort(mean_df["longitude"].unique().astype(float))
        self._lat_min = float(self.lats[0])
        self._lat_max = float(self.lats[-1])
        self._lon_min = float(self.lons[0])
        self._lon_max = float(self.lons[-1])

        def _pivot(df: pd.DataFrame, col: str) -> np.ndarray:
            return (
                df.pivot(index="latitude", columns="longitude", values=col)
                .reindex(index=self.lats, columns=self.lons)
                .to_numpy(dtype=float)
            )

        self.raw_u_ms = _pivot(mean_df, "U")
        self.raw_v_ms = _pivot(mean_df, "V")
        self.raw_sst_c = _pivot(mean_df, "SST")
        self.raw_eu_ms = _pivot(mean_df, "eU")
        self.raw_ev_ms = _pivot(mean_df, "eV")

        self.raw_up2bar = _pivot(var_df, "Up2bar")
        self.raw_vp2bar = _pivot(var_df, "Vp2bar")
        self.raw_ra = _pivot(var_df, "rA")
        self.raw_rb = _pivot(var_df, "rB")
        self.raw_angle = _pivot(var_df, "angle")
        self.raw_n_days = _pivot(var_df, "N")

        lat_mid = float(np.mean(self.lats))
        dlat_km = float(np.median(np.diff(self.lats))) * 111.32
        dlon_km = float(np.median(np.diff(self.lons))) * 111.32 * np.cos(np.deg2rad(lat_mid))

        self.u_ms_grid, self.valid_mask_mean, self.edt_dist_mean_km = _fill_coastal_grid(
            self.raw_u_ms, dlat_km, dlon_km
        )
        self.v_ms_grid, _, _ = _fill_coastal_grid(self.raw_v_ms, dlat_km, dlon_km)
        self.sst_c_grid, self.valid_mask_sst, _ = _fill_coastal_grid(
            self.raw_sst_c, dlat_km, dlon_km
        )

        raw_su = np.sqrt(np.maximum(self.raw_up2bar, 0.0))
        raw_sv = np.sqrt(np.maximum(self.raw_vp2bar, 0.0))
        self.sigma_u_grid, self.valid_mask_var, self.edt_dist_var_km = _fill_coastal_grid(
            raw_su, dlat_km, dlon_km
        )
        self.sigma_v_grid, _, _ = _fill_coastal_grid(raw_sv, dlat_km, dlon_km)

        axes = (self.lats, self.lons)
        self._interp_u = RegularGridInterpolator(axes, self.u_ms_grid, method="linear")
        self._interp_v = RegularGridInterpolator(axes, self.v_ms_grid, method="linear")
        self._interp_sst = RegularGridInterpolator(axes, self.sst_c_grid, method="linear")
        self._interp_su = RegularGridInterpolator(axes, self.sigma_u_grid, method="linear")
        self._interp_sv = RegularGridInterpolator(axes, self.sigma_v_grid, method="linear")

        # 3D unit-sphere KDTree of raw valid mean-current GDP cells for exact nearest-cell distances
        lat2d, lon2d = np.meshgrid(self.lats, self.lons, indexing="ij")
        self._valid_mean_lats = lat2d[self.valid_mask_mean]
        self._valid_mean_lons = lon2d[self.valid_mask_mean]
        self._valid_mean_tree = cKDTree(
            _latlon_to_unit_xyz(self._valid_mean_lats, self._valid_mean_lons)
        )

    def _prepare_query(
        self, lat: float | np.ndarray, lon: float | np.ndarray
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        b_lat, b_lon = np.broadcast_arrays(
            np.asarray(lat, dtype=float),
            np.asarray(lon, dtype=float),
        )
        shape = b_lat.shape
        pts = np.column_stack(
            [
                np.clip(b_lat.ravel(), self._lat_min, self._lat_max),
                np.clip(b_lon.ravel(), self._lon_min, self._lon_max),
            ]
        )
        return pts, shape

    def uv_mean(
        self, lat: float | np.ndarray, lon: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return October mean geostrophic/surface ocean current ``(u_ms, v_ms)`` (m/s)."""
        pts, shape = self._prepare_query(lat, lon)
        u = self._interp_u(pts).reshape(shape)
        v = self._interp_v(pts).reshape(shape)
        return np.asarray(u, dtype=float), np.asarray(v, dtype=float)

    def sst(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Return October climatological sea-surface temperature (°C)."""
        pts, shape = self._prepare_query(lat, lon)
        return np.asarray(self._interp_sst(pts).reshape(shape), dtype=float)

    def eddy_sigma(
        self, lat: float | np.ndarray, lon: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return eddy velocity standard deviations ``(sigma_u, sigma_v)`` in [0.08, 0.80] m/s."""
        pts, shape = self._prepare_query(lat, lon)
        su = np.clip(
            self._interp_su(pts).reshape(shape),
            self.EDDY_SIGMA_FLOOR_MS,
            self.EDDY_SIGMA_CAP_MS,
        )
        sv = np.clip(
            self._interp_sv(pts).reshape(shape),
            self.EDDY_SIGMA_FLOOR_MS,
            self.EDDY_SIGMA_CAP_MS,
        )
        return np.asarray(su, dtype=float), np.asarray(sv, dtype=float)

    def distance_to_valid_km(
        self, lat: float | np.ndarray, lon: float | np.ndarray
    ) -> np.ndarray:
        """Return great-circle distance (km) from query location(s) to nearest raw valid GDP cell."""
        b_lat, b_lon = np.broadcast_arrays(
            np.asarray(lat, dtype=float),
            np.asarray(lon, dtype=float),
        )
        xyz = _latlon_to_unit_xyz(b_lat.ravel(), b_lon.ravel())
        chord, _ = self._valid_mean_tree.query(xyz, k=1)
        arc_rad = 2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))
        return np.asarray((EARTH_MEAN_RADIUS_KM * arc_rad).reshape(b_lat.shape), dtype=float)


class TidalStreamModel:
    """Semidiurnal M2 + S2 tidal stream model calibrated for Estrecho de Le Maire & Península Mitre.

    Calibrated against Admiralty Tide Tables (ATT), Glorioso & Flather (1995), and
    Palma et al. (2004):
    - Estrecho de Le Maire (-54.83, -64.92): axis 015°/195°, peak spring speed ~1.75 m/s (3.4 kn)
    - South Península Mitre shelf (Cabo Hall - Cabo Buen Suceso): axis 070°/250°, ~0.75 m/s (1.45 kn)
    - Deep Drake Passage (lat < -55.45): decays smoothly offshore (<0.15 m/s)
    - Spring-neap modulation via exact M2 (12.4206 h) + S2 (12.0000 h) interference locked to peak
      spring on Oct 14-15, 1958 (~2 days after the Oct 12 20:52 UTC Total Solar Eclipse / New Moon).
    """

    def __init__(
        self,
        s2_to_m2_ratio: float = S2_TO_M2_RATIO,
        age_of_tide_days: float = PATAGONIAN_AGE_OF_TIDE_DAYS,
    ) -> None:
        self.s2_to_m2_ratio = float(s2_to_m2_ratio)
        self.age_of_tide_days = float(age_of_tide_days)
        # Peak spring timestamp in hours_since_ref: Oct 12 20:52Z + 2.0 days = Oct 14 20:52Z (20.867 h)
        self.t_spring_peak_hr = to_hours_since_ref(NEW_MOON_OCT1958_UTC) + 24.0 * self.age_of_tide_days

    @staticmethod
    def lunar_spring_tide_analysis(dt_utc: datetime = CASUALTY_DATE) -> dict:
        """Compute lunar syzygy elapsed time, synodic phase, and spring-neap modulation factor."""
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        elapsed_days = (dt_utc - NEW_MOON_OCT1958_UTC).total_seconds() / 86400.0
        phase_frac = (elapsed_days % SYNODIC_MONTH_DAYS) / SYNODIC_MONTH_DAYS
        lunar_phase_rad = float(2.0 * np.pi * phase_frac)
        lunar_phase_deg = float(np.rad2deg(lunar_phase_rad))

        # Exact M2 + S2 interference envelope relative to peak spring at New Moon + age_of_tide
        dt_from_spring_hr = (elapsed_days - PATAGONIAN_AGE_OF_TIDE_DAYS) * 24.0
        beat_angle_rad = float((OMEGA_S2_RAD_HR - OMEGA_M2_RAD_HR) * dt_from_spring_hr)
        r = S2_TO_M2_RATIO
        envelope_vs_m2 = float(np.sqrt(1.0 + r * r + 2.0 * r * np.cos(beat_angle_rad)))
        spring_neap_factor = envelope_vs_m2 / (1.0 + r)  # 1.0 at peak spring, ~0.515 at neap
        spring_to_neap_ratio = (1.0 + r) / (1.0 - r)

        return {
            "timestamp_utc": dt_utc.isoformat(),
            "new_moon_eclipse_utc": NEW_MOON_OCT1958_UTC.isoformat(),
            "days_since_new_moon": elapsed_days,
            "age_of_tide_days": PATAGONIAN_AGE_OF_TIDE_DAYS,
            "lunar_synodic_phase_rad": lunar_phase_rad,
            "lunar_synodic_phase_deg": lunar_phase_deg,
            "s2_to_m2_ratio": r,
            "m2_s2_beat_angle_deg": float(np.rad2deg(beat_angle_rad)),
            "m2_relative_amplitude": envelope_vs_m2,
            "spring_neap_factor": spring_neap_factor,
            "spring_to_neap_ratio": spring_to_neap_ratio,
            "is_peak_spring_tide": bool(spring_neap_factor >= 0.90),
        }

    def spring_amplitude_uv(
        self, lat: float | np.ndarray, lon: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute peak spring flood tidal velocity vector ``(u_amp, v_amp)`` (m/s)."""
        la, lo = np.broadcast_arrays(
            np.asarray(lat, dtype=float),
            np.asarray(lon, dtype=float),
        )
        # 1. Estrecho de Le Maire throat jet (-54.83, -64.92), principal axis 015°/195°
        dlat_lm = (la - (-54.83)) * 111.32
        dlon_lm = (lo - (-64.92)) * 111.32 * np.cos(np.deg2rad(-54.83))
        th_lm = np.deg2rad(15.0)
        along_lm = dlon_lm * np.sin(th_lm) + dlat_lm * np.cos(th_lm)
        across_lm = dlon_lm * np.cos(th_lm) - dlat_lm * np.sin(th_lm)
        w_lm = np.exp(-0.5 * ((along_lm / 26.0) ** 2 + (across_lm / 12.5) ** 2))

        # 2. South Península Mitre shelf stream (Cabo Hall - Cabo Buen Suceso), axis 070°/250°
        dlat_pm = (la - (-55.02)) * 111.32
        dlon_pm = (lo - (-65.52)) * 111.32 * np.cos(np.deg2rad(-55.02))
        th_pm = np.deg2rad(70.0)
        along_pm = dlon_pm * np.sin(th_pm) + dlat_pm * np.cos(th_pm)
        across_pm = dlon_pm * np.cos(th_pm) - dlat_pm * np.sin(th_pm)
        w_pm = np.exp(-0.5 * ((along_pm / 55.0) ** 2 + (across_pm / 20.0) ** 2))

        # Smooth offshore decay into deep Drake Passage (lat < -55.45)
        offshore_decay = 1.0 / (1.0 + np.exp((-55.38 - la) / 0.10))

        w_lm_eff = w_lm * offshore_decay
        w_pm_eff = w_pm * (1.0 - 0.92 * w_lm) * offshore_decay

        # Weak deep-water barotropic background (~0.03 m/s Drake Passage, ~0.08 m/s shelf)
        bg_amp = 0.03 + 0.05 * offshore_decay
        u_bg = bg_amp * np.sin(th_pm) * (1.0 - 0.95 * w_lm)
        v_bg = bg_amp * np.cos(th_pm) * (1.0 - 0.95 * w_lm)

        u_amp = 1.73 * w_lm_eff * np.sin(th_lm) + 0.69 * w_pm_eff * np.sin(th_pm) + u_bg
        v_amp = 1.73 * w_lm_eff * np.cos(th_lm) + 0.69 * w_pm_eff * np.cos(th_pm) + v_bg
        return np.asarray(u_amp, dtype=float), np.asarray(v_amp, dtype=float)

    def uv_tide(
        self,
        lat: float | np.ndarray,
        lon: float | np.ndarray,
        hours_since_ref: float | np.ndarray,
        phase_offset_rad: float | np.ndarray = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate vectorized semidiurnal M2+S2 tidal velocity ``(u_tide_ms, v_tide_ms)``.

        Adding ``phase_offset_rad`` shifts both M2 and S2 equally, rotating the semidiurnal
        flood/ebb phase cleanly across ``[0, 2*pi)`` while preserving the exact astronomical
        Oct 14-15, 1958 spring-neap interference envelope.
        """
        la, lo, t_hr, phi = np.broadcast_arrays(
            np.asarray(lat, dtype=float),
            np.asarray(lon, dtype=float),
            np.asarray(hours_since_ref, dtype=float),
            np.asarray(phase_offset_rad, dtype=float),
        )
        u_amp, v_amp = self.spring_amplitude_uv(la, lo)
        dt = t_hr - self.t_spring_peak_hr
        r = self.s2_to_m2_ratio
        osc = (
            np.cos(OMEGA_M2_RAD_HR * dt + phi) + r * np.cos(OMEGA_S2_RAD_HR * dt + phi)
        ) / (1.0 + r)
        return np.asarray(u_amp * osc, dtype=float), np.asarray(v_amp * osc, dtype=float)


def wave_and_hazard_metrics(
    u_wind: float | np.ndarray,
    v_wind: float | np.ndarray,
    u_curr: float | np.ndarray,
    v_curr: float | np.ndarray,
    fetch_km: float = 350.0,
) -> dict:
    """Compute JONSWAP/SMB storm waves, Stokes drift, and opposing-current steepening hazard.

    Combines JONSWAP fetch-limited / Pierson-Moskowitz wind-sea parameterization with a 2.5 m
    Southern Ocean background swell floor, estimates surface Stokes drift (~1.5% of 10 m wind),
    and evaluates wave-action conservation steepening when ocean/tidal currents oppose wave
    propagation (Peregrine 1976; Lavrenov 1998).
    """
    is_scalar = all(np.ndim(x) == 0 for x in (u_wind, v_wind, u_curr, v_curr))
    uw, vw, uc, vc = np.broadcast_arrays(
        np.asarray(u_wind, dtype=float),
        np.asarray(v_wind, dtype=float),
        np.asarray(u_curr, dtype=float),
        np.asarray(v_curr, dtype=float),
    )

    g = GRAVITY_MS2
    invalid = ~(np.isfinite(uw) & np.isfinite(vw) & np.isfinite(uc) & np.isfinite(vc))
    w_spd = np.hypot(uw, vw)
    has_wind = (~invalid) & (w_spd > 1e-6)
    safe_w = np.where(has_wind, w_spd, 1.0)
    wx = np.where(has_wind, uw / safe_w, 0.0)
    wy = np.where(has_wind, vw / safe_w, 0.0)

    # JONSWAP fetch-limited with Pierson-Moskowitz fully-developed cap (Hasselmann 1973 / WMO)
    fetch_m = max(float(fetch_km), 1.0) * 1000.0
    x_hat = g * fetch_m / (safe_w**2)
    h_hat = np.minimum(0.0016 * np.sqrt(x_hat), 0.243)
    t_hat = np.minimum(0.2857 * np.cbrt(x_hat), 8.13)

    hs_wind = np.where(invalid, np.nan, np.where(has_wind, h_hat * (safe_w**2) / g, 0.0))
    tp_wind = np.where(invalid, np.nan, np.where(has_wind, t_hat * safe_w / g, 0.0))

    # Combine with 2.5 m Southern Ocean background swell floor (Tp ~ 11.0 s)
    hs_swell = 2.5
    tp_swell = 11.0
    hs_m = np.where(invalid, np.nan, np.hypot(hs_wind, hs_swell))
    e_wind = hs_wind**2
    e_swell = hs_swell**2
    tp_s = np.where(invalid, np.nan, (e_wind * tp_wind + e_swell * tp_swell) / (e_wind + e_swell))

    # Deep-water dispersion relation
    wavelength_m = np.where(invalid, np.nan, g * (tp_s**2) / (2.0 * np.pi))
    cg_ms = np.where(invalid, np.nan, g * tp_s / (4.0 * np.pi))

    # Surface Stokes drift (~1.5% of 10 m wind aligned with wind/wave direction)
    u_stokes_ms = np.where(invalid, np.nan, 0.015 * uw)
    v_stokes_ms = np.where(invalid, np.nan, 0.015 * vw)

    # Opposing current component along wave propagation direction (positive = opposing)
    u_opposing_ms = np.where(invalid, np.nan, np.where(has_wind, -(uc * wx + vc * wy), 0.0))
    u_opp_over_cg = np.where(invalid, np.nan, u_opposing_ms / cg_ms)

    # Exact linear wave-action conservation in deep water (Peregrine 1976):
    # beta = 2 * U_opp / cg_0 (= 4 * U_opp / c_0); wave blocking occurs at beta = 1 (U_opp = cg_0 / 2)
    beta = 2.0 * u_opp_over_cg
    wave_blocking = (~invalid) & (u_opp_over_cg >= 0.45)
    beta_eff = np.clip(np.where(invalid, 0.0, beta), -2.0, 0.96)
    r = 0.5 * (1.0 + np.sqrt(1.0 - beta_eff))
    denom = r * np.sqrt(np.maximum(2.0 * r - 1.0, 1e-4))
    height_amplification = np.where(invalid, np.nan, 1.0 / denom)
    # Steepness ratio (H/L)/(H0/L0) = (H/H0) / r^2
    steepening_factor = np.where(invalid, np.nan, height_amplification / (r**2))

    # Effective current-modified wave height capped by Miche deep-water breaking steepness (H/L <= 0.142)
    wavelength_eff = wavelength_m * (r**2)
    hs_effective_m = np.where(invalid, np.nan, np.minimum(hs_m * height_amplification, 0.142 * wavelength_eff))

    # Flag violent breaking / tide-rip conditions when opposing current strongly steepens waves
    tide_rip_hazard = (~invalid) & ((u_opp_over_cg >= 0.12) | (steepening_factor >= 1.35))

    def _fmt(arr: np.ndarray, as_bool: bool = False) -> float | bool | np.ndarray:
        if is_scalar:
            return bool(arr.item()) if as_bool else float(arr.item())
        return np.asarray(arr, dtype=bool if as_bool else float)

    return {
        "wind_speed_ms": _fmt(w_spd),
        "hs_wind_m": _fmt(hs_wind),
        "hs_m": _fmt(hs_m),
        "hs_effective_m": _fmt(hs_effective_m),
        "tp_s": _fmt(tp_s),
        "wavelength_m": _fmt(wavelength_m),
        "cg_ms": _fmt(cg_ms),
        "u_stokes_ms": _fmt(u_stokes_ms),
        "v_stokes_ms": _fmt(v_stokes_ms),
        "u_opposing_ms": _fmt(u_opposing_ms),
        "u_opp_over_cg": _fmt(u_opp_over_cg),
        "height_amplification": _fmt(height_amplification),
        "steepening_factor": _fmt(steepening_factor),
        "tide_rip_hazard": _fmt(tide_rip_hazard, as_bool=True),
        "wave_blocking": _fmt(wave_blocking, as_bool=True),
    }


def load_real_drifters(dataset: str = "corridor", cache_dir: Path = CACHE) -> pd.DataFrame:
    """Load real NOAA AOML GDP 6-hour satellite-tracked drifters, cleaning sentinels & units row.

    Parameters
    ----------
    dataset:
        Either ``"corridor"`` (`gdp_drifters_corridor_6hr.csv`) or ``"malvinas"``
        (`gdp_drifters_malvinas_6hr.csv`).
    cache_dir:
        Cache directory containing the downloaded ERDDAP CSV files.
    """
    fname_map = {
        "corridor": "gdp_drifters_corridor_6hr.csv",
        "malvinas": "gdp_drifters_malvinas_6hr.csv",
    }
    if dataset not in fname_map:
        raise ValueError(f"Unknown drifter dataset '{dataset}'. Expected one of {sorted(fname_map)}.")
    csv_path = Path(cache_dir) / fname_map[dataset]
    df = pd.read_csv(csv_path, skiprows=[1], low_memory=False)
    df["time_utc"] = pd.to_datetime(df["time"], utc=True)

    # Clean ERDDAP missing-velocity sentinels (-999999.0) and out-of-range SSTs
    for col in ("ve", "vn"):
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        df[col] = np.where(np.abs(vals) > 10.0, np.nan, vals)
    sst_vals = pd.to_numeric(df["sst"], errors="coerce").to_numpy(dtype=float)
    df["sst"] = np.where((sst_vals < -5.0) | (sst_vals > 45.0), np.nan, sst_vals)

    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["speed_ms"] = np.hypot(df["ve"], df["vn"])
    df["speed_kn"] = df["speed_ms"] / KNOT_TO_MS

    df = df.sort_values(["ID", "time_utc"]).reset_index(drop=True)
    return df


def _circular_mean_deg(angles_deg: np.ndarray) -> float:
    if len(angles_deg) == 0:
        return float("nan")
    rad = np.deg2rad(angles_deg)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) % 360.0)


def empirical_drifter_validation(
    gate_lat: float = -55.05,
    gate_lon: float = -65.45,
    radius_km: float = 45.0,
    horizons_hr: Iterable[int] = (24, 48, 72, 96),
    cache_dir: Path = CACHE,
) -> pd.DataFrame:
    """Follow real satellite-tracked drifters entering near Cabo Hall forward 24-96 hours.

    Uses ``gdp_drifters_malvinas_6hr.csv`` to identify all unique drifters passing within
    ``radius_km`` of ``(gate_lat, gate_lon)`` (using each drifter's first crossing episode
    within a 7-day window to prevent mixing multi-year Antarctic Circumpolar returns),
    tracks each forward across ``horizons_hr``, and computes empirical WGS84 displacement
    (nm & km), bearing, proximity to Isla de los Estados, and Malvinas Current advection.

    Exact unique drifter counts at both 45 km and 80 km are recorded in ``result.attrs``.
    """
    df = load_real_drifters("malvinas", cache_dir=cache_dir)
    horizons = tuple(int(h) for h in horizons_hr)

    _, _, dist_m = GEOD.inv(
        np.full(len(df), gate_lon, dtype=float),
        np.full(len(df), gate_lat, dtype=float),
        df["longitude"].to_numpy(dtype=float),
        df["latitude"].to_numpy(dtype=float),
    )
    df["gate_dist_km"] = dist_m / 1000.0

    n_45 = int(df.loc[df["gate_dist_km"] <= 45.0, "ID"].nunique())
    n_80 = int(df.loc[df["gate_dist_km"] <= 80.0, "ID"].nunique())
    gate_ids = df.loc[df["gate_dist_km"] <= radius_km, "ID"].unique()

    rows: list[dict] = []
    for did in gate_ids:
        g = df.loc[df["ID"] == did].reset_index(drop=True)
        in_gate = g.loc[g["gate_dist_km"] <= radius_km]
        t_first = in_gate["time_utc"].iloc[0]
        # Isolate first gate-crossing episode (within 7 days of initial entry)
        episode = in_gate.loc[(in_gate["time_utc"] - t_first).dt.total_seconds() <= 7.0 * 86400.0]
        i0 = int(episode["gate_dist_km"].idxmin())

        t0 = g.loc[i0, "time_utc"]
        lat0 = float(g.loc[i0, "latitude"])
        lon0 = float(g.loc[i0, "longitude"])
        entry_dist_km = float(g.loc[i0, "gate_dist_km"])
        dt_hr = (g["time_utc"] - t0).dt.total_seconds().to_numpy(dtype=float) / 3600.0

        for h in horizons:
            cand = np.where((dt_hr >= h - 6.0) & (dt_hr <= h + 6.0))[0]
            if len(cand) == 0:
                continue
            i_end = int(cand[np.argmin(np.abs(dt_hr[cand] - h))])
            actual_dt = float(dt_hr[i_end])
            lat_end = float(g.loc[i_end, "latitude"])
            lon_end = float(g.loc[i_end, "longitude"])

            az_deg, _, disp_m = GEOD.inv(lon0, lat0, lon_end, lat_end)
            az_deg = float(az_deg % 360.0)
            disp_km = float(disp_m / 1000.0)
            disp_nm = float(disp_m / NM_TO_M)
            net_speed_ms = float(disp_m / (actual_dt * 3600.0)) if actual_dt > 0 else 0.0

            # Segment from gate entry through horizon H
            seg_mask = (dt_hr >= 0.0) & (dt_hr <= actual_dt)
            seg_lats = g.loc[seg_mask, "latitude"].to_numpy(dtype=float)
            seg_lons = g.loc[seg_mask, "longitude"].to_numpy(dtype=float)

            min_ie_km = min(
                float(
                    GEOD.inv(
                        np.full(len(seg_lats), w_lon, dtype=float),
                        np.full(len(seg_lats), w_lat, dtype=float),
                        seg_lons,
                        seg_lats,
                    )[2].min()
                    / 1000.0
                )
                for w_lat, w_lon in _ISLA_ESTADOS_WAYPOINTS
            )
            near_isla_estados = bool(min_ie_km <= 35.0)
            # Passed north through / west of Estrecho de Le Maire
            passed_le_maire = bool(
                np.any((seg_lats >= -54.88) & (seg_lons >= -65.25) & (seg_lons <= -64.65))
            )
            # Advected NE/ENE past Isla de los Estados into Malvinas Current / Patagonian slope
            enters_malvinas_ne = bool(
                (10.0 <= az_deg <= 85.0) and (lon_end > -64.2) and (lat_end > -55.05)
            )

            rows.append(
                {
                    "drifter_id": int(did),
                    "entry_time_utc": t0,
                    "entry_lat": lat0,
                    "entry_lon": lon0,
                    "entry_dist_km": entry_dist_km,
                    "horizon_hr": h,
                    "actual_dt_hr": actual_dt,
                    "end_lat": lat_end,
                    "end_lon": lon_end,
                    "disp_km": disp_km,
                    "disp_nm": disp_nm,
                    "bearing_deg": az_deg,
                    "net_speed_ms": net_speed_ms,
                    "net_speed_kn": net_speed_ms / KNOT_TO_MS,
                    "min_dist_isla_estados_km": min_ie_km,
                    "near_isla_estados": near_isla_estados,
                    "passed_le_maire": passed_le_maire,
                    "enters_malvinas_ne": enters_malvinas_ne,
                }
            )

    out = pd.DataFrame(rows)
    out.attrs["gate_lat"] = float(gate_lat)
    out.attrs["gate_lon"] = float(gate_lon)
    out.attrs["radius_km"] = float(radius_km)
    out.attrs["n_drifters_within_radius"] = int(len(gate_ids))
    out.attrs["n_drifters_45km"] = n_45
    out.attrs["n_drifters_80km"] = n_80
    return out


def summarize_drifter_validation(val_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate empirical drifter validation displacements and pathways by horizon."""
    rows = []
    for h, grp in val_df.groupby("horizon_hr", sort=True):
        rows.append(
            {
                "horizon_hr": int(h),
                "n_drifters": int(len(grp)),
                "median_disp_nm": float(grp["disp_nm"].median()),
                "mean_disp_nm": float(grp["disp_nm"].mean()),
                "p25_disp_nm": float(grp["disp_nm"].quantile(0.25)),
                "p75_disp_nm": float(grp["disp_nm"].quantile(0.75)),
                "median_disp_km": float(grp["disp_km"].median()),
                "circ_mean_bearing_deg": _circular_mean_deg(grp["bearing_deg"].to_numpy(dtype=float)),
                "median_net_speed_kn": float(grp["net_speed_kn"].median()),
                "frac_near_isla_estados": float(grp["near_isla_estados"].mean()),
                "frac_enters_malvinas_ne": float(grp["enters_malvinas_ne"].mean()),
                "frac_passed_le_maire": float(grp["passed_le_maire"].mean()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7. Deterministic 1958 Astronomical Tide Hindcast (UHSLC 600 Ushuaia, 1996-2024)
# ---------------------------------------------------------------------------

USHUAIA_HARMONIC_CONSTITUENTS: tuple[tuple[str, float], ...] = (
    ("M2", 28.9841042),
    ("S2", 30.0000000),
    ("N2", 28.4397295),
    ("K2", 30.0821373),
    ("K1", 15.0410686),
    ("O1", 13.9430356),
    ("P1", 14.9589314),
    ("Q1", 13.3986609),
    ("M4", 57.9682084),
)


def fit_ushuaia_harmonic_hindcast(cache_dir: Path = CACHE) -> tuple[dict, pd.DataFrame]:
    """Fit 9 astronomical tidal constituents to UHSLC Station 600 (Ushuaia, 1996-2024)
    and deterministically hindcast the October 14-17, 1958 astronomical tide curve.

    Because no public hourly tide gauge records survive digitally for Tierra del Fuego in
    October 1958 (UHSLC starts 1996; PSMSL 874 has monthly means only), linear harmonic
    analysis over 28 years (~1.5 nodal cycles) recovers exact astronomical tidal timing
    while leaving only the meteorological surge residual unmeasured.
    """
    path = Path(cache_dir) / "uhslc_h600a_ushuaia.csv"
    df = pd.read_csv(path, header=None, names=["year", "month", "day", "hour", "mm"])
    df = df[df["mm"] > -9000].copy()
    ts = pd.to_datetime(df[["year", "month", "day", "hour"]], utc=True)
    j2000 = pd.Timestamp("2000-01-01T00:00:00Z")
    t_hr = (ts - j2000).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    y_m = (df["mm"].to_numpy(dtype=np.float64) - float(df["mm"].mean())) / 1000.0

    cols = [np.ones_like(t_hr)]
    for _, om_deg_hr in USHUAIA_HARMONIC_CONSTITUENTS:
        ang = np.deg2rad(om_deg_hr * t_hr)
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    X = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(X, y_m, rcond=None)
    pred = X @ beta
    r2 = float(1.0 - np.var(y_m - pred) / np.var(y_m))
    rmse_cm = float(np.sqrt(np.mean((y_m - pred) ** 2)) * 100.0)

    def _eval(th_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        val = np.full_like(th_arr, beta[0], dtype=np.float64)
        dval = np.zeros_like(th_arr, dtype=np.float64)
        for k, (_, om) in enumerate(USHUAIA_HARMONIC_CONSTITUENTS):
            om_r = np.deg2rad(om)
            ang = om_r * th_arr
            c_k = beta[1 + 2 * k]
            s_k = beta[2 + 2 * k]
            val += c_k * np.cos(ang) + s_k * np.sin(ang)
            dval += (-c_k * np.sin(ang) + s_k * np.cos(ang)) * om_r
        return val, dval

    times_58 = pd.date_range("1958-10-14T00:00:00Z", "1958-10-17T18:00:00Z", freq="30min")
    t58_j2000 = (times_58 - j2000).total_seconds().to_numpy(dtype=np.float64) / 3600.0
    h58_m, dh58_m_hr = _eval(t58_j2000)
    hours_since_ref = (times_58 - pd.Timestamp(REF_EPOCH_UTC)).total_seconds().to_numpy(dtype=np.float64) / 3600.0

    hindcast_df = pd.DataFrame(
        {
            "time_utc": times_58,
            "hours_since_ref": hours_since_ref,
            "tide_height_cm": h58_m * 100.0,
            "dh_dt_cm_per_hr": dh58_m_hr * 100.0,
            "phase_state": np.where(dh58_m_hr >= 0.0, "flood_rising", "ebb_falling"),
        }
    )

    t_last = np.array([(pd.Timestamp("1958-10-15T14:35:00Z") - j2000).total_seconds() / 3600.0])
    t_peak = np.array([(pd.Timestamp("1958-10-15T18:00:00Z") - j2000).total_seconds() / 3600.0])
    h_last, dh_last = _eval(t_last)
    h_peak, dh_peak = _eval(t_peak)

    amps_cm = {
        name: float(np.hypot(beta[1 + 2 * k], beta[2 + 2 * k]) * 100.0)
        for k, (name, _) in enumerate(USHUAIA_HARMONIC_CONSTITUENTS)
    }
    summary = {
        "station": "UHSLC 600 Ushuaia",
        "n_valid_hourly_obs": int(len(df)),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "harmonic_r2": r2,
        "harmonic_rmse_cm": rmse_cm,
        "constituent_amplitudes_cm": amps_cm,
        "last_contact_1435z_height_cm": float(h_last[0] * 100.0),
        "last_contact_1435z_dh_dt_cm_hr": float(dh_last[0] * 100.0),
        "last_contact_1435z_state": "ebb_falling" if dh_last[0] < 0 else "flood_rising",
        "front_peak_1800z_height_cm": float(h_peak[0] * 100.0),
        "front_peak_1800z_dh_dt_cm_hr": float(dh_peak[0] * 100.0),
        "front_peak_1800z_state": "ebb_falling" if dh_peak[0] < 0 else "flood_rising",
        "oct15_low_water_cm": float(hindcast_df.loc[hindcast_df["time_utc"].dt.day == 15, "tide_height_cm"].min()),
        "oct15_high_water_cm": float(hindcast_df.loc[hindcast_df["time_utc"].dt.day == 15, "tide_height_cm"].max()),
    }
    return summary, hindcast_df


if __name__ == "__main__":
    print("=== 1. Geostrophic Wind Validation (1958-10-15T18:00Z) ===")
    geo = compute_geostrophic_validation()
    print(
        f"Ushuaia SLP={geo['ushuaia_slp_hpa']:.1f} hPa ({geo['ushuaia_wind_kn']:.1f} kn from {geo['ushuaia_wind_dir_deg']:.0f}°) | "
        f"Río Gallegos SLP={geo['rio_gallegos_slp_hpa']:.1f} hPa ({geo['rio_gallegos_wind_kn']:.1f} kn from {geo['rio_gallegos_wind_dir_deg']:.0f}°)"
    )
    print(
        f"dP={geo['dp_hpa']:.1f} hPa over dy={geo['dy_km']:.1f} km -> dP/dy={geo['dp_dy_pa_m']:.5f} Pa/m "
        f"({geo['dp_dy_hpa_per_100km']:.2f} hPa/100km), f={geo['f_coriolis']:.5e} s^-1"
    )
    print(
        f"Implied geostrophic wind v_g = {geo['v_g_ms']:.2f} m/s ({geo['v_g_kn']:.1f} kn) | "
        f"ERA5 Cabo Hall 18Z={geo['era5_cabo_hall_18z_ms']:.2f} m/s ({geo['era5_cabo_hall_18z_kn']:.1f} kn) | "
        f"ERA5 Oct15 12Z-Oct16 06Z peak={geo['era5_cabo_hall_window_peak_ms']:.2f} m/s "
        f"({geo['era5_cabo_hall_window_peak_kn']:.1f} kn)"
    )
    print(
        f"ERA5 mesoscale ratio (v_g / ERA5 window peak) = {geo['era5_mesoscale_ratio']:.2f}x "
        f"(obs mean / ERA5 peak = {geo['obs_to_era5_peak_ratio']:.2f}x; "
        f"instantaneous 18Z ratio = {geo['era5_instantaneous_ratio_18z']:.2f}x)"
    )

    print("\n=== 2. ERA5 Storm Bias Calibration ===")
    era5 = ERA5WindField()
    cal = era5.storm_bias_calibration()
    for stn_key, st in cal["stations"].items():
        print(
            f"  {stn_key:16s}: obs_max={st['obs_max_storm_kn']:5.1f} kn, "
            f"era5_max={st['era5_max_storm_kn']:5.1f} kn, ratio={st['storm_peak_ratio']:.2f}x, "
            f"SLP RMSE={st['slp_rmse_hpa']:.2f} hPa"
        )
    print(f"  Sensitivity scales: {cal['sensitivity_scales']}")

    print("\n=== 3. NOAA GDP October Currents & Eddy Sigma ===")
    oc = OceanCurrentField()
    for label, key in [
        ("Cabo Hall", "cabo_hall"),
        ("Cabo Buen Suceso", "cabo_buen_suceso"),
        ("Estrecho de Le Maire", "estrecho_le_maire"),
    ]:
        lm = LANDMARKS[key]
        u, v = oc.uv_mean(lm.lat, lm.lon)
        su, sv = oc.eddy_sigma(lm.lat, lm.lon)
        sst = oc.sst(lm.lat, lm.lon)
        dval = oc.distance_to_valid_km(lm.lat, lm.lon)
        spd = float(np.hypot(u, v))
        brg = float(np.rad2deg(np.arctan2(u, v)) % 360.0)
        print(
            f"  {label:22s}: U={float(u):+.3f}, V={float(v):+.3f} m/s "
            f"({spd/KNOT_TO_MS:.2f} kn -> {brg:05.1f}°), SST={float(sst):.2f}°C, "
            f"sigma=({float(su):.2f},{float(sv):.2f}) m/s, dist_valid={float(dval):.1f} km"
        )

    print("\n=== 4. Lunar Spring Tide & Wave-Current Hazard ===")
    tide = TidalStreamModel()
    lunar = tide.lunar_spring_tide_analysis(CASUALTY_DATE)
    print(
        f"  Days since Oct 12 20:52Z eclipse/New Moon: {lunar['days_since_new_moon']:.2f} d | "
        f"phase={lunar['lunar_synodic_phase_deg']:.1f}° | "
        f"spring_neap_factor={lunar['spring_neap_factor']:.3f} (peak spring={lunar['is_peak_spring_tide']})"
    )
    # Example extreme SW gale (30 m/s from 230 deg) vs opposing Le Maire spring ebb (-1.75 m/s along 195 deg)
    uw, vw = met_speed_dir_to_uv(30.0, 230.0)
    uc_ebb = 1.75 * np.sin(np.deg2rad(195.0))
    vc_ebb = 1.75 * np.cos(np.deg2rad(195.0))
    wh = wave_and_hazard_metrics(float(uw), float(vw), float(uc_ebb), float(vc_ebb))
    print(
        f"  58 kn SW gale vs Le Maire ebb: Hs={wh['hs_m']:.2f} m (eff {wh['hs_effective_m']:.2f} m), "
        f"Tp={wh['tp_s']:.1f} s, cg={wh['cg_ms']:.2f} m/s, steepening={wh['steepening_factor']:.2f}x, "
        f"tide_rip_hazard={wh['tide_rip_hazard']}"
    )

    print("\n=== 5. Real Satellite-Tracked GDP Drifter Validation (Cabo Hall Gate) ===")
    val45 = empirical_drifter_validation(radius_km=45.0)
    print(
        f"  Unique Malvinas drifters within 45 km: {val45.attrs['n_drifters_45km']} | "
        f"within 80 km: {val45.attrs['n_drifters_80km']}"
    )
    print(summarize_drifter_validation(val45).round(2).to_string(index=False))
