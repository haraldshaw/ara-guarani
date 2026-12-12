"""GMRT v4.3 bathymetry loader, seabed terrain metrics, multibeam coverage & anomaly audit.

Reads cached GMRT v4.3 NetCDF-3 files using ``scipy.io.netcdf_file`` (no ``netCDF4``
dependency). GMRT stores ``z`` flattened top-to-bottom (``y1`` down to ``y0``),
left-to-right (``x0`` to ``x1``); this module flips rows vertically so ``lats`` is
strictly ascending for ``scipy.interpolate.RegularGridInterpolator``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.io import netcdf_file

from fetch import CACHE
from geodesy import GEOD, build_archival_positions, geodesic_km, project_fix, verified_declination_table

# Priority search corridor spanning Cabo Hall -> Cabo Buen Suceso -> upper/mid continental slope
PRIORITY_CORRIDOR = {
    "lat_min": -55.25,
    "lat_max": -54.94,
    "lon_min": -65.95,
    "lon_max": -65.05,
}

# GMRT high-res topo-mask includes coastal/inland SRTM land DEM bleed down to ~-10.6 m in
# Península Mitre peat depressions, whereas true marine multibeam sonar begins below -30 m
# (zero finite mask cells exist between -15 m and -30 m). Filtering z < -15 m cleanly
# separates true marine multibeam coverage from coastal land-DEM bleed.
MIN_MARINE_MULTIBEAM_DEPTH_M = 15.0

REGION_FILES: dict[str, tuple[str, str | None]] = {
    "regional": ("gmrt_regional_topo.nc", "gmrt_regional_mask.nc"),
    "priority": ("gmrt_priority_topo.nc", "gmrt_priority_mask.nc"),
    "wide": ("gmrt_wide_topo.nc", None),
}


def _compute_cell_spacing_m(lats: np.ndarray, lons: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Compute WGS84 mid-latitude cell width/height (m) and per-row zonal width (m)."""
    mid_lat = float(0.5 * (lats[0] + lats[-1]))
    mid_lon = float(0.5 * (lons[0] + lons[-1]))
    _, _, total_y_m = GEOD.inv(mid_lon, float(lats[0]), mid_lon, float(lats[-1]))
    _, _, total_x_m = GEOD.inv(float(lons[0]), mid_lat, float(lons[-1]), mid_lat)
    dy_m = float(total_y_m / max(len(lats) - 1, 1))
    dx_m = float(total_x_m / max(len(lons) - 1, 1))

    # Row-dependent zonal cell width (accurate across latitude span)
    cos_mid = max(float(np.cos(np.deg2rad(mid_lat))), 1e-6)
    dx_rows_m = dx_m * (np.cos(np.deg2rad(lats)) / cos_mid)
    return dx_m, dy_m, dx_rows_m


def _compute_slope_deg(z_m: np.ndarray, dy_m: float, dx_rows_m: np.ndarray) -> np.ndarray:
    """Compute local seabed slope in degrees from elevation grid ``z_m``."""
    dz_dy, dz_dx_idx = np.gradient(z_m, dy_m, 1.0)
    dz_dx = dz_dx_idx / dx_rows_m[:, None]
    return np.rad2deg(np.arctan(np.hypot(dz_dx, dz_dy)))


def _compute_tri_m(z_m: np.ndarray) -> np.ndarray:
    """Compute Terrain Ruggedness Index (Riley et al. 1999): RMS diff from 8 neighbors (m)."""
    ny, nx = z_m.shape
    zp = np.pad(z_m, 1, mode="edge")
    sq_sum = np.zeros((ny, nx), dtype=np.float64)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            diff = z_m - zp[1 + dr : 1 + dr + ny, 1 + dc : 1 + dc + nx]
            sq_sum += diff * diff
    return np.sqrt(sq_sum / 8.0)


@dataclass
class BathymetryGrid:
    """Structured bathymetry/topography grid with vectorized interpolation and terrain metrics."""

    name: str
    lats: np.ndarray
    lons: np.ndarray
    z_m: np.ndarray
    multibeam_mask: np.ndarray | None = None
    dx_m: float = 0.0
    dy_m: float = 0.0
    slope_deg: np.ndarray | None = None
    tri_m: np.ndarray | None = None

    _z_interp: RegularGridInterpolator = field(init=False, repr=False)
    _slope_interp: RegularGridInterpolator = field(init=False, repr=False)
    _tri_interp: RegularGridInterpolator = field(init=False, repr=False)
    _mb_interp: RegularGridInterpolator | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.lats = np.asarray(self.lats, dtype=np.float64)
        self.lons = np.asarray(self.lons, dtype=np.float64)
        self.z_m = np.asarray(self.z_m, dtype=np.float64)

        if self.lats.ndim != 1 or self.lons.ndim != 1:
            raise ValueError("lats and lons must be 1D arrays")
        if len(self.lats) < 2 or len(self.lons) < 2:
            raise ValueError("BathymetryGrid requires at least 2 latitude and 2 longitude points")
        if not np.all(np.diff(self.lats) > 0):
            raise ValueError("lats must be strictly ascending")
        if not np.all(np.diff(self.lons) > 0):
            raise ValueError("lons must be strictly ascending")
        expected_shape = (len(self.lats), len(self.lons))
        if self.z_m.shape != expected_shape:
            raise ValueError(f"z_m shape {self.z_m.shape} != expected {expected_shape}")

        if self.multibeam_mask is not None:
            self.multibeam_mask = np.asarray(self.multibeam_mask, dtype=bool)
            if self.multibeam_mask.shape != expected_shape:
                raise ValueError(
                    f"multibeam_mask shape {self.multibeam_mask.shape} != expected {expected_shape}"
                )

        dx_calc, dy_calc, dx_rows_m = _compute_cell_spacing_m(self.lats, self.lons)
        if self.dx_m <= 0.0:
            self.dx_m = dx_calc
        if self.dy_m <= 0.0:
            self.dy_m = dy_calc

        if self.slope_deg is None:
            self.slope_deg = _compute_slope_deg(self.z_m, self.dy_m, dx_rows_m)
        else:
            self.slope_deg = np.asarray(self.slope_deg, dtype=np.float64)

        if self.tri_m is None:
            self.tri_m = _compute_tri_m(self.z_m)
        else:
            self.tri_m = np.asarray(self.tri_m, dtype=np.float64)

        self._z_interp = RegularGridInterpolator(
            (self.lats, self.lons),
            self.z_m,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        self._slope_interp = RegularGridInterpolator(
            (self.lats, self.lons),
            self.slope_deg,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        self._tri_interp = RegularGridInterpolator(
            (self.lats, self.lons),
            self.tri_m,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        if self.multibeam_mask is not None:
            self._mb_interp = RegularGridInterpolator(
                (self.lats, self.lons),
                self.multibeam_mask.astype(np.float64),
                method="nearest",
                bounds_error=False,
                fill_value=0.0,
            )
        else:
            self._mb_interp = None

    @staticmethod
    def _eval_interp(
        interp: RegularGridInterpolator, lat: float | np.ndarray, lon: float | np.ndarray
    ) -> np.ndarray:
        lat_arr, lon_arr = np.broadcast_arrays(
            np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        )
        pts = np.column_stack([lat_arr.ravel(), lon_arr.ravel()])
        vals = interp(pts).reshape(lat_arr.shape)
        return np.asarray(vals, dtype=np.float64)

    def elevation(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Vectorized bilinear elevation (m; negative = ocean, positive = land)."""
        return self._eval_interp(self._z_interp, lat, lon)

    def depth_m(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Positive ocean water depth (m); 0 on land, NaN outside grid bounds."""
        return np.maximum(0.0, -self.elevation(lat, lon))

    def is_land(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Boolean mask where elevation >= 0.0 m (False outside grid bounds)."""
        elev = self.elevation(lat, lon)
        return np.asarray(np.isfinite(elev) & (elev >= 0.0), dtype=bool)

    def slope_at(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Vectorized bilinear seabed slope (degrees)."""
        return self._eval_interp(self._slope_interp, lat, lon)

    def tri_at(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Vectorized bilinear Terrain Ruggedness Index (m)."""
        return self._eval_interp(self._tri_interp, lat, lon)

    def has_multibeam(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Boolean mask indicating public multibeam sonar coverage at (lat, lon)."""
        lat_arr, lon_arr = np.broadcast_arrays(
            np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        )
        if self._mb_interp is None:
            return np.zeros(lat_arr.shape, dtype=bool)
        vals = self._eval_interp(self._mb_interp, lat_arr, lon_arr)
        return np.asarray(vals >= 0.5, dtype=bool)

    def in_bounds(self, lat: float | np.ndarray, lon: float | np.ndarray) -> np.ndarray:
        """Boolean mask indicating whether coordinates lie inside the grid extent."""
        lat_arr, lon_arr = np.broadcast_arrays(
            np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        )
        return np.asarray(
            (lat_arr >= self.lats[0])
            & (lat_arr <= self.lats[-1])
            & (lon_arr >= self.lons[0])
            & (lon_arr <= self.lons[-1]),
            dtype=bool,
        )


def _read_gmrt_netcdf(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a GMRT NetCDF-3 grid via scipy, returning ascending (lats, lons, z)."""
    if not path.exists():
        raise FileNotFoundError(f"GMRT NetCDF file not found: {path}")
    with netcdf_file(str(path), "r", mmap=False) as nc:
        x0, x1 = (float(v) for v in nc.variables["x_range"].data)
        y0, y1 = (float(v) for v in nc.variables["y_range"].data)
        nx, ny = (int(v) for v in nc.variables["dimension"].data)
        z_raw = np.asarray(nc.variables["z"].data, dtype=np.float64)
    # GMRT stores z top-to-bottom (y1 -> y0); flip rows so lats are strictly ascending
    z = z_raw.reshape((ny, nx))[::-1, :].copy()
    lons = np.linspace(x0, x1, nx, dtype=np.float64)
    lats = np.linspace(y0, y1, ny, dtype=np.float64)
    return lats, lons, z


def _fill_isolated_nans(z: np.ndarray) -> np.ndarray:
    """Fill any isolated non-finite cells by nearest valid neighbor."""
    finite = np.isfinite(z)
    if finite.all():
        return z
    _, nearest_idx = ndimage.distance_transform_edt(~finite, return_indices=True)
    return z[nearest_idx[0], nearest_idx[1]]


def load_gmrt(region: str = "regional", cache_dir: Path = CACHE) -> BathymetryGrid:
    """Load a cached GMRT v4.3 bathymetry grid ('regional', 'priority', or 'wide')."""
    if region not in REGION_FILES:
        raise ValueError(f"Unknown GMRT region '{region}'; expected one of {tuple(REGION_FILES)}")

    topo_fname, mask_fname = REGION_FILES[region]
    cache_path = Path(cache_dir)
    lats, lons, z = _read_gmrt_netcdf(cache_path / topo_fname)

    zm: np.ndarray | None = None
    if mask_fname is not None:
        m_lats, m_lons, zm = _read_gmrt_netcdf(cache_path / mask_fname)
        if zm.shape != z.shape or not (
            np.allclose(m_lats, lats, atol=1e-6) and np.allclose(m_lons, lons, atol=1e-6)
        ):
            raise ValueError(f"GMRT mask grid {mask_fname} does not match topo grid {topo_fname}")

    # Trim all-NaN outer border rows/columns produced by GMRT tile resampling
    valid_rows = ~np.all(~np.isfinite(z), axis=1)
    valid_cols = ~np.all(~np.isfinite(z), axis=0)
    lats = lats[valid_rows]
    lons = lons[valid_cols]
    z = z[np.ix_(valid_rows, valid_cols)]
    if zm is not None:
        zm = zm[np.ix_(valid_rows, valid_cols)]

    raw_ocean_mask = np.isfinite(z) & (z < -MIN_MARINE_MULTIBEAM_DEPTH_M)
    z = _fill_isolated_nans(z)

    multibeam_mask: np.ndarray | None = None
    if zm is not None:
        # True marine multibeam sonar cells (finite topo-mask in ocean below coastal DEM bleed)
        multibeam_mask = np.isfinite(zm) & raw_ocean_mask

    return BathymetryGrid(
        name=f"gmrt_{region}",
        lats=lats,
        lons=lons,
        z_m=z,
        multibeam_mask=multibeam_mask,
    )


def multibeam_coverage_report(
    bathy_priority: BathymetryGrid, pos_df: pd.DataFrame
) -> tuple[dict, pd.DataFrame]:
    """Audit public multibeam sonar coverage in the Cabo Hall–Cabo Buen Suceso priority corridor.

    Computes exact % of ocean cells mapped in ``lat in [-55.25, -54.94], lon in [-65.95, -65.05]``
    plus depth-band breakdown and terrain/coverage status at every archival fix
    (True & 1958 Magnetic nautical-mile conventions).
    """
    lat_mask = (bathy_priority.lats >= PRIORITY_CORRIDOR["lat_min"]) & (
        bathy_priority.lats <= PRIORITY_CORRIDOR["lat_max"]
    )
    lon_mask = (bathy_priority.lons >= PRIORITY_CORRIDOR["lon_min"]) & (
        bathy_priority.lons <= PRIORITY_CORRIDOR["lon_max"]
    )
    z_cor = bathy_priority.z_m[np.ix_(lat_mask, lon_mask)]
    ocean_cor = z_cor < 0.0
    if bathy_priority.multibeam_mask is not None:
        mb_cor = bathy_priority.multibeam_mask[np.ix_(lat_mask, lon_mask)] & ocean_cor
        mb_full = bathy_priority.multibeam_mask & (bathy_priority.z_m < 0.0)
        dist_to_mb_km_grid = (
            ndimage.distance_transform_edt(
                ~bathy_priority.multibeam_mask,
                sampling=(bathy_priority.dy_m, bathy_priority.dx_m),
            )
            / 1000.0
        )
        dist_interp = RegularGridInterpolator(
            (bathy_priority.lats, bathy_priority.lons),
            dist_to_mb_km_grid,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
    else:
        mb_cor = np.zeros_like(ocean_cor, dtype=bool)
        mb_full = np.zeros_like(bathy_priority.z_m, dtype=bool)
        dist_interp = None

    # Exact row-weighted cell area inside the priority corridor
    _, _, dx_rows_m = _compute_cell_spacing_m(bathy_priority.lats, bathy_priority.lons)
    cell_area_km2_cor = (dx_rows_m[lat_mask, None] * bathy_priority.dy_m) / 1e6
    ocean_area_km2 = float(np.broadcast_to(cell_area_km2_cor, z_cor.shape)[ocean_cor].sum())
    mb_area_km2 = float(np.broadcast_to(cell_area_km2_cor, z_cor.shape)[mb_cor].sum())

    n_ocean_cor = int(ocean_cor.sum())
    n_mb_cor = int(mb_cor.sum())
    cor_pct = float(100.0 * n_mb_cor / n_ocean_cor) if n_ocean_cor > 0 else 0.0

    ocean_full = bathy_priority.z_m < 0.0
    full_pct = float(100.0 * mb_full.sum() / ocean_full.sum()) if ocean_full.any() else 0.0

    # Depth-band coverage breakdown in the corridor
    depth_cor = -z_cor
    band_stats: dict[str, float] = {}
    for band_key, d0, d1 in (
        ("shelf_0_200m_pct", 0.0, 200.0),
        ("upper_slope_200_500m_pct", 200.0, 500.0),
        ("shelf_upper_slope_0_500m_pct", 0.0, 500.0),
        ("mid_slope_500_1000m_pct", 500.0, 1000.0),
        ("deep_gt_1000m_pct", 1000.0, 10000.0),
    ):
        band = ocean_cor & (depth_cor >= d0) & (depth_cor < d1)
        band_stats[band_key] = float(100.0 * (mb_cor & band).sum() / band.sum()) if band.any() else 0.0

    # Evaluate every archival fix under True & 1958 Magnetic nautical conventions
    naut_df = pos_df[
        (pos_df["mile_unit"] == "nautical")
        & (pos_df["convention"].isin(["true", "1958_magnetic"]))
    ].copy()

    rows = []
    for _, r in naut_df.iterrows():
        lat = float(r["lat"])
        lon = float(r["lon"])
        in_grid = bool(bathy_priority.in_bounds(lat, lon))
        elev = float(bathy_priority.elevation(lat, lon)) if in_grid else float("nan")
        depth = float(bathy_priority.depth_m(lat, lon)) if in_grid else float("nan")
        slope = float(bathy_priority.slope_at(lat, lon)) if in_grid else float("nan")
        tri = float(bathy_priority.tri_at(lat, lon)) if in_grid else float("nan")
        mapped = bool(bathy_priority.has_multibeam(lat, lon)) if in_grid else False
        if in_grid and dist_interp is not None:
            nearest_mb_km = float(dist_interp([[lat, lon]])[0])
        else:
            nearest_mb_km = float("nan")

        rows.append(
            {
                "fix_key": str(r["fix_key"]),
                "label": str(r["label"]),
                "evidence_type": str(r["evidence_type"]),
                "convention": str(r["convention"]),
                "lat": lat,
                "lon": lon,
                "in_priority_grid": in_grid,
                "elevation_m": elev,
                "depth_m": depth,
                "slope_deg": slope,
                "tri_m": tri,
                "has_multibeam": mapped,
                "nearest_multibeam_km": nearest_mb_km,
            }
        )

    fixes_df = pd.DataFrame(rows)
    in_grid_fixes = fixes_df[fixes_df["in_priority_grid"]]

    summary = {
        "corridor_lat_min": PRIORITY_CORRIDOR["lat_min"],
        "corridor_lat_max": PRIORITY_CORRIDOR["lat_max"],
        "corridor_lon_min": PRIORITY_CORRIDOR["lon_min"],
        "corridor_lon_max": PRIORITY_CORRIDOR["lon_max"],
        "corridor_total_cells": int(z_cor.size),
        "corridor_ocean_cells": n_ocean_cor,
        "corridor_multibeam_cells": n_mb_cor,
        "corridor_multibeam_pct": cor_pct,
        "corridor_ocean_area_km2": ocean_area_km2,
        "corridor_multibeam_area_km2": mb_area_km2,
        "full_grid_multibeam_pct": full_pct,
        **band_stats,
        "fixes_in_priority_grid": int(len(in_grid_fixes)),
        "fixes_mapped_count": int(in_grid_fixes["has_multibeam"].sum()) if len(in_grid_fixes) else 0,
    }
    return summary, fixes_df


def _classify_anomaly(
    peak_relief_m: float,
    plane_relief_m: float,
    background_rms_m: float,
    footprint_m2: float,
    depth_m: float,
    dist_km: float,
) -> tuple[int, str]:
    """Candidly distinguish geological ridges/hummocks from plausible wreck-scale anomalies.

    ARA Guaraní is 45.4 m x 10.2 m (~6-10 m hull + superstructure relief), which on a 35 m
    GMRT grid manifests as a compact <=15,000 m² mound protruding 3.5-15 m above a relatively
    smooth background seabed (annular RMS <= 2.5 m, SNR >= 3.0).
    """
    snr = plane_relief_m / max(background_rms_m, 0.5) if np.isfinite(background_rms_m) else peak_relief_m
    if footprint_m2 > 20000.0 or peak_relief_m > 15.0:
        return 3, "Geological ridge/knoll (footprint or relief exceeds 45 m tug scale)"
    if (np.isfinite(background_rms_m) and background_rms_m > 2.5) or snr < 3.0 or plane_relief_m < 3.0:
        return 2, "Likely geological hummock/outcrop (rough surrounding terrain or low local SNR)"
    if dist_km > 18.0 or depth_m > 800.0:
        return 1, "Compact unverified mound (geological outcrop likely; outside primary shelf corridor)"
    return 0, "Wreck-scale seabed anomaly (compact high-SNR target; priority verification)"


def scan_multibeam_anomalies(
    bathy_priority: BathymetryGrid,
    min_relief_m: float = 3.5,
    max_slope_deg: float = 10.0,
) -> pd.DataFrame:
    """Vetamore-style seabed relief audit over already-mapped GMRT multibeam ocean cells.

    Operates strictly on interior multibeam-mapped ocean cells
    (``eroded(multibeam_mask, 3 px) & (z_m < -30) & (z_m > -1200)``):
    1. Computes a normalized masked Gaussian background ``smooth_bg`` at ~300 m scale
       (``sigma = 140 m``, FWHM ~330 m) strictly zero-weighted outside ``multibeam_mask``
       so unmapped edges never bleed into the background or cause false edge positives.
    2. Filters out steep canyon walls/rims (``slope_deg > max_slope_deg`` or background
       slope ``> max_slope_deg``).
    3. Clusters connected positive residual peaks ``h_m = z_m - smooth_bg >= min_relief_m``
       via ``scipy.ndimage.label`` and evaluates a local annular tilted-plane fit
       (120-350 m ring) at each peak to candidly separate geological ridges/hummocks
       from compact wreck-scale targets.
    """
    cols = [
        "lat",
        "lon",
        "depth_m",
        "peak_relief_m",
        "local_slope_deg",
        "footprint_m2",
        "dist_to_cabo_hall_fix_km",
        "interpretation",
        "plane_relief_m",
        "background_rms_m",
        "snr",
        "n_cells",
    ]
    if bathy_priority.multibeam_mask is None or not bathy_priority.multibeam_mask.any():
        return pd.DataFrame(columns=cols)

    z = bathy_priority.z_m
    mb = bathy_priority.multibeam_mask & np.isfinite(z) & (z < 0.0)
    slope = bathy_priority.slope_deg
    assert slope is not None

    # Erode multibeam mask by 3 pixels (8-connected) so swath edges never trigger false positives
    struct8 = np.ones((3, 3), dtype=bool)
    mb_eroded = ndimage.binary_erosion(mb, structure=struct8, iterations=3)
    if not mb_eroded.any():
        return pd.DataFrame(columns=cols)

    # Normalized masked Gaussian background (~330 m FWHM, sigma = 140 m) strictly within
    # gentle multibeam terrain (slope <= max_slope_deg) so neither unmapped edges nor
    # adjacent steep canyon walls bias the shelf background and create rim ghost artifacts.
    bg_valid = mb & (slope <= max_slope_deg)
    sigma_m = 140.0
    sy = max(sigma_m / bathy_priority.dy_m, 1.0)
    sx = max(sigma_m / bathy_priority.dx_m, 1.0)
    weights = bg_valid.astype(np.float64)
    z_zeroed = np.where(bg_valid, z, 0.0)
    num = ndimage.gaussian_filter(z_zeroed, sigma=(sy, sx), mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(weights, sigma=(sy, sx), mode="constant", cval=0.0)
    smooth_bg = np.full_like(z, np.nan, dtype=np.float64)
    np.divide(num, den, out=smooth_bg, where=den > 0.5)

    h_m = z - smooth_bg

    # Background slope prevents canyon rims/shoulders from registering as isolated mounds
    _, _, dx_rows_m = _compute_cell_spacing_m(bathy_priority.lats, bathy_priority.lons)
    bg_for_grad = np.where(np.isfinite(smooth_bg), smooth_bg, z)
    bg_slope = _compute_slope_deg(bg_for_grad, bathy_priority.dy_m, dx_rows_m)

    candidate = (
        mb_eroded
        & (z < -30.0)
        & (z > -1200.0)
        & np.isfinite(h_m)
        & (slope <= max_slope_deg)
        & (bg_slope <= max_slope_deg)
        & (h_m >= min_relief_m)
    )
    if not candidate.any():
        return pd.DataFrame(columns=cols)

    labels, n_feat = ndimage.label(candidate, structure=struct8)
    objs = ndimage.find_objects(labels)

    ch_lat, ch_lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0)
    ny, nx = z.shape
    cell_area_m2 = bathy_priority.dx_m * bathy_priority.dy_m
    ann_outer_m = 350.0
    ann_inner_m = max(120.0, 2.5 * max(bathy_priority.dx_m, bathy_priority.dy_m))
    rad_y = max(3, int(np.ceil(ann_outer_m / bathy_priority.dy_m)))
    rad_x = max(3, int(np.ceil(ann_outer_m / bathy_priority.dx_m)))

    records: list[tuple[int, dict]] = []
    for k, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sub_mask = labels[sl] == k
        sub_h = h_m[sl]
        flat_idx = int(np.argmax(np.where(sub_mask, sub_h, -np.inf)))
        rr, cc = np.unravel_index(flat_idx, sub_mask.shape)
        r = sl[0].start + int(rr)
        c = sl[1].start + int(cc)

        peak_lat = float(bathy_priority.lats[r])
        peak_lon = float(bathy_priority.lons[c])
        peak_depth = float(-z[r, c])
        peak_relief = float(h_m[r, c])
        peak_slope = float(slope[r, c])
        n_cells = int(sub_mask.sum())
        footprint_m2 = float(n_cells * cell_area_m2)
        dist_km, _ = geodesic_km(peak_lat, peak_lon, ch_lat, ch_lon)

        # Local tilted-plane fit on surrounding gentle multibeam annulus (removes linear slope bias)
        r0, r1 = max(0, r - rad_y), min(ny, r + rad_y + 1)
        c0, c1 = max(0, c - rad_x), min(nx, c + rad_x + 1)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        dy_loc = (yy - r) * bathy_priority.dy_m
        dx_loc = (xx - c) * bathy_priority.dx_m
        dist_loc = np.hypot(dx_loc, dy_loc)
        ann = (dist_loc >= ann_inner_m) & (dist_loc <= ann_outer_m) & bg_valid[r0:r1, c0:c1]

        if int(ann.sum()) >= 12:
            z_ann = z[r0:r1, c0:c1][ann]
            A = np.column_stack([dx_loc[ann], dy_loc[ann], np.ones(len(z_ann))])
            coef, *_ = np.linalg.lstsq(A, z_ann, rcond=None)
            plane_relief = float(z[r, c] - coef[2])
            bg_rms = float(np.sqrt(np.mean((z_ann - A @ coef) ** 2)))
            snr = float(plane_relief / max(bg_rms, 0.5))
            # Reject one-sided slope truncation artifacts that vanish under a local tilted plane
            if plane_relief < min_relief_m:
                continue
        else:
            plane_relief = peak_relief
            bg_rms = float("nan")
            snr = float(peak_relief)

        rank, interp = _classify_anomaly(
            peak_relief_m=peak_relief,
            plane_relief_m=plane_relief,
            background_rms_m=bg_rms,
            footprint_m2=footprint_m2,
            depth_m=peak_depth,
            dist_km=dist_km,
        )
        records.append(
            (
                rank,
                {
                    "lat": peak_lat,
                    "lon": peak_lon,
                    "depth_m": peak_depth,
                    "peak_relief_m": peak_relief,
                    "local_slope_deg": peak_slope,
                    "footprint_m2": footprint_m2,
                    "dist_to_cabo_hall_fix_km": dist_km,
                    "interpretation": interp,
                    "plane_relief_m": plane_relief,
                    "background_rms_m": bg_rms,
                    "snr": snr,
                    "n_cells": n_cells,
                },
            )
        )

    records.sort(key=lambda item: (item[0], item[1]["dist_to_cabo_hall_fix_km"], -item[1]["peak_relief_m"]))
    return pd.DataFrame([rec for _, rec in records], columns=cols)


def _geotiff_raster_type(im) -> int:
    """Return GeoTIFF GTRasterTypeGeoKey (1025): 1 = RasterPixelIsArea, 2 = RasterPixelIsPoint."""
    gkd = im.tag_v2.get(34735)
    if gkd is not None and len(gkd) >= 4:
        n_keys = int(gkd[3])
        for k in range(n_keys):
            base = 4 + 4 * k
            if base + 3 < len(gkd) and int(gkd[base]) == 1025:
                return int(gkd[base + 3])
    return 1  # Default GeoTIFF convention: RasterPixelIsArea


def _geotiff_latlon_to_rc(
    lat: float,
    lon: float,
    lat0: float,
    lon0: float,
    dlat: float,
    dlon: float,
    raster_type: int = 1,
) -> tuple[int, int]:
    """Map WGS84 `(lat, lon)` to exact GeoTIFF `(row, col)` respecting PixelIsArea vs PixelIsPoint."""
    import math

    if raster_type == 1:
        # RasterPixelIsArea: tiepoint (0, 0) is upper-left corner of pixel (0, 0);
        # pixel (r, c) spans [lon0 + c*dlon, lon0 + (c+1)*dlon) x (lat0 - (r+1)*dlat, lat0 - r*dlat].
        c = math.floor((lon - lon0) / dlon)
        r = math.floor((lat0 - lat) / dlat)
    else:
        # RasterPixelIsPoint: tiepoint (0, 0) is center of pixel (0, 0).
        c = int(round((lon - lon0) / dlon))
        r = int(round((lat0 - lat) / dlat))
    return r, c


def ibcso_coverage_audit(
    bathy_priority: BathymetryGrid,
    pos_df: pd.DataFrame,
    cache_dir: Path = CACHE,
    extra_points: list[tuple[str, str, float, float]] | None = None,
    boxes_df: pd.DataFrame | None = None,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Cross-check GMRT v4.3 coverage against IBCSO v2 (Dorschel et al. 2022) TID/RID rasters.

    Properly honors GeoTIFF `GTRasterTypeGeoKey (1025) = 1` (`RasterPixelIsArea`), using
    `floor()` for point lookups and `+0.5` pixel centers for gridded depth-band classification.
    Returns `(summary_dict, fixes_df, boxes_audit_df)`.
    """
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    rid_path = Path(cache_dir) / "ibcso_v2_rid.tif"
    tid_path = Path(cache_dir) / "ibcso_v2_tid.tif"
    tid_labels = {
        0: "Land",
        10: "Singlebeam",
        11: "Multibeam (PS97/GAP98/EW9101)",
        17: "Olex.xyz trawler grid (~500-1000m)",
        41: "Interpolated (NO direct soundings)",
    }

    with Image.open(rid_path) as im_rid, Image.open(tid_path) as im_tid:
        scale = im_rid.tag_v2[33550]
        tie = im_rid.tag_v2[33922]
        raster_type = _geotiff_raster_type(im_rid)
        lon0, lat0 = float(tie[3]), float(tie[4])
        dlon, dlat = float(scale[0]), float(scale[1])
        center_off = 0.5 if raster_type == 1 else 0.0

        def _px(lat: float, lon: float) -> tuple[int, int]:
            return _geotiff_latlon_to_rc(lat, lon, lat0, lon0, dlat, dlon, raster_type)

        img_w, img_h = im_tid.size
        c_lat_min = float(PRIORITY_CORRIDOR["lat_min"])
        c_lat_max = float(PRIORITY_CORRIDOR["lat_max"])
        c_lon_min = float(PRIORITY_CORRIDOR["lon_min"])
        c_lon_max = float(PRIORITY_CORRIDOR["lon_max"])

        # Evaluate IBCSO v2 over the EXACT same PRIORITY_CORRIDOR as GMRT v4.3 multibeam_coverage_report
        r0, c0 = _px(c_lat_max, c_lon_min)
        r1, c1 = _px(c_lat_min, c_lon_max)
        rid = np.array(im_rid.crop((c0, r0, c1 + 1, r1 + 1)))
        tid = np.array(im_tid.crop((c0, r0, c1 + 1, r1 + 1)))

        rr = np.arange(r0, r1 + 1, dtype=np.float64)
        cc = np.arange(c0, c1 + 1, dtype=np.float64)
        lats_sub = lat0 - (rr + center_off) * dlat
        lons_sub = lon0 + (cc + center_off) * dlon
        la2d, lo2d = np.meshgrid(lats_sub, lons_sub, indexing="ij")
        depth = bathy_priority.depth_m(la2d, lo2d)
        # Pixel centers must lie strictly inside PRIORITY_CORRIDOR bbox and ocean
        in_box = (la2d >= c_lat_min) & (la2d <= c_lat_max) & (lo2d >= c_lon_min) & (lo2d <= c_lon_max)
        ocean = in_box & (~bathy_priority.is_land(la2d, lo2d)) & (depth > 0.0) & (tid != 0)

        def _band_stats(mask: np.ndarray) -> dict:
            n = int(mask.sum())
            if n == 0:
                return {"n_px": 0, "multibeam_pct": 0.0, "singlebeam_pct": 0.0, "olex_pct": 0.0, "direct_any_pct": 0.0, "unmapped_interp_pct": 0.0}
            t_m = tid[mask]
            r_m = rid[mask]
            mb = (t_m == 11).sum()
            sb = (t_m == 10).sum()
            olex = ((t_m == 17) | (r_m == 11019)).sum()
            direct = np.isin(t_m, [10, 11, 12, 13, 14, 15, 16, 17]).sum()
            unm = (t_m >= 40).sum()
            return {
                "n_px": n,
                "multibeam_pct": float(100.0 * mb / n),
                "singlebeam_pct": float(100.0 * sb / n),
                "olex_pct": float(100.0 * olex / n),
                "direct_any_pct": float(100.0 * direct / n),
                "unmapped_interp_pct": float(100.0 * unm / n),
            }

        s_0_200 = _band_stats(ocean & (depth <= 200.0))
        s_200_500 = _band_stats(ocean & (depth > 200.0) & (depth <= 500.0))
        s_0_500 = _band_stats(ocean & (depth <= 500.0))
        s_gt500 = _band_stats(ocean & (depth > 500.0))

        # Check exact archival fixes (True Nautical) + any extra points (MAP, Tier centers)
        fix_rows = []
        sub_pos = pos_df[(pos_df["convention"] == "true") & (pos_df["mile_unit"] == "nautical")]
        query_pts: list[tuple[str, str, float, float]] = [
            (str(row.fix_key), str(row.label), float(row.lat), float(row.lon))
            for row in sub_pos.itertuples()
        ]
        if extra_points:
            query_pts.extend(extra_points)

        for key, label, lat_q, lon_q in query_pts:
            r_f, c_f = _px(lat_q, lon_q)
            if 0 <= r_f < im_tid.size[1] and 0 <= c_f < im_tid.size[0]:
                tv = int(im_tid.getpixel((c_f, r_f)))
                rv = int(im_rid.getpixel((c_f, r_f)))
            else:
                tv, rv = -1, -1
            fix_rows.append(
                {
                    "fix_key": key,
                    "label": label,
                    "lat": lat_q,
                    "lon": lon_q,
                    "ibcso_tid": tv,
                    "ibcso_rid": rv,
                    "ibcso_source": tid_labels.get(tv, f"TID {tv}"),
                }
            )

        # Optional per-box IBCSO exact RasterPixelIsArea fractional overlap-area audit for Tier 1A..3
        # Uses exact intersection rectangle of each IBCSO pixel [lat0-(r+1)*dlat, lat0-r*dlat] x
        # [lon0+c*dlon, lon0+(c+1)*dlon] with the sonar box, eliminating boundary inflation and
        # cross-box double-counting while conserving exact spherical ocean area (km²).
        box_rows = []
        if boxes_df is not None and len(boxes_df) > 0:
            for brow in boxes_df.itertuples():
                lat_lo = float(brow.lat_min)
                lat_hi = float(brow.lat_max)
                lon_lo = float(brow.lon_min)
                lon_hi = float(brow.lon_max)
                center_lat = float(brow.center_lat)
                center_lon = float(brow.center_lon)
                if not all(np.isfinite([lat_lo, lat_hi, lon_lo, lon_hi, center_lat, center_lon])):
                    raise ValueError(f"Non-finite coordinates in box {getattr(brow, 'tier', '?')}")
                if lat_lo >= lat_hi or lon_lo >= lon_hi:
                    raise ValueError(
                        f"Box {getattr(brow, 'tier', '?')} must satisfy lat_min < lat_max and lon_min < lon_max; "
                        f"got lat=[{lat_lo}, {lat_hi}], lon=[{lon_lo}, {lon_hi}]"
                    )

                c_r, c_c = _px(center_lat, center_lon)
                if 0 <= c_r < img_h and 0 <= c_c < img_w:
                    c_tid = int(im_tid.getpixel((c_c, c_r)))
                    c_rid = int(im_rid.getpixel((c_c, c_r)))
                    c_source = tid_labels.get(c_tid, f"TID {c_tid}")
                else:
                    c_tid, c_rid, c_source = -1, -1, "Out of IBCSO bounds"

                br0_raw, bc0_raw = _px(lat_hi, lon_lo)
                br1_raw, bc1_raw = _px(lat_lo, lon_hi)
                br0, br1 = max(0, br0_raw), min(img_h - 1, br1_raw)
                bc0, bc1 = max(0, bc0_raw), min(img_w - 1, bc1_raw)

                if br0 > br1 or bc0 > bc1:
                    box_rows.append(
                        {
                            "tier": str(brow.tier),
                            "ibcso_eq_px": 0.0,
                            "area_km2_checked": 0.0,
                            "multibeam_pct": 0.0,
                            "polarstern_ps97_pct": 0.0,
                            "gap98_pct": 0.0,
                            "singlebeam_pct": 0.0,
                            "olex_pct": 0.0,
                            "interp_unmapped_pct": 0.0,
                            "center_ibcso_tid": c_tid,
                            "center_ibcso_rid": c_rid,
                            "center_ibcso_source": c_source,
                        }
                    )
                    continue

                b_tid = np.array(im_tid.crop((bc0, br0, bc1 + 1, br1 + 1)))
                b_rid = np.array(im_rid.crop((bc0, br0, bc1 + 1, br1 + 1)))

                r_idx = np.arange(br0, br1 + 1, dtype=np.float64)
                c_idx = np.arange(bc0, bc1 + 1, dtype=np.float64)
                if raster_type == 1:
                    pix_lat_hi = lat0 - r_idx * dlat
                    pix_lat_lo = lat0 - (r_idx + 1.0) * dlat
                    pix_lon_lo = lon0 + c_idx * dlon
                    pix_lon_hi = lon0 + (c_idx + 1.0) * dlon
                else:
                    pix_lat_hi = lat0 - (r_idx - 0.5) * dlat
                    pix_lat_lo = lat0 - (r_idx + 0.5) * dlat
                    pix_lon_lo = lon0 + (c_idx - 0.5) * dlon
                    pix_lon_hi = lon0 + (c_idx + 0.5) * dlon

                ov_lat = np.maximum(0.0, np.minimum(pix_lat_hi, lat_hi) - np.maximum(pix_lat_lo, lat_lo))
                ov_lon = np.maximum(0.0, np.minimum(pix_lon_hi, lon_hi) - np.maximum(pix_lon_lo, lon_lo))
                ov_lat_mid = 0.5 * (np.minimum(pix_lat_hi, lat_hi) + np.maximum(pix_lat_lo, lat_lo))
                ov_dy_km = ov_lat * (111320.0 / 1000.0)
                ov_dx_km = ov_lon[None, :] * (111320.0 / 1000.0) * np.cos(np.deg2rad(ov_lat_mid))[:, None]
                ov_area_km2 = ov_dy_km[:, None] * ov_dx_km
                frac_px = (ov_lat / dlat)[:, None] * (ov_lon / dlon)[None, :]

                b_ocean = (b_tid != 0) & (ov_area_km2 > 0.0)
                tot_area = float(ov_area_km2[b_ocean].sum())
                tot_eq_px = float(frac_px[b_ocean].sum())
                denom_a = max(tot_area, 1e-12)

                mb_mask = b_ocean & (b_tid == 11)
                ps97_mask = b_ocean & (b_rid == 10857)
                gap98_mask = b_ocean & (b_rid == 10847)
                sb_mask = b_ocean & (b_tid == 10)
                olex_mask = b_ocean & ((b_tid == 17) | (b_rid == 11019))
                unm_mask = b_ocean & (b_tid >= 40)

                box_rows.append(
                    {
                        "tier": str(brow.tier),
                        "ibcso_eq_px": tot_eq_px,
                        "area_km2_checked": tot_area,
                        "multibeam_pct": float(100.0 * ov_area_km2[mb_mask].sum() / denom_a),
                        "polarstern_ps97_pct": float(100.0 * ov_area_km2[ps97_mask].sum() / denom_a),
                        "gap98_pct": float(100.0 * ov_area_km2[gap98_mask].sum() / denom_a),
                        "singlebeam_pct": float(100.0 * ov_area_km2[sb_mask].sum() / denom_a),
                        "olex_pct": float(100.0 * ov_area_km2[olex_mask].sum() / denom_a),
                        "interp_unmapped_pct": float(100.0 * ov_area_km2[unm_mask].sum() / denom_a),
                        "center_ibcso_tid": c_tid,
                        "center_ibcso_rid": c_rid,
                        "center_ibcso_source": c_source,
                    }
                )

    summary = {
        "geotiff_raster_type": int(raster_type),
        "geotiff_pixel_convention": "RasterPixelIsArea" if raster_type == 1 else "RasterPixelIsPoint",
        "corridor_bbox": [c_lat_min, c_lat_max, c_lon_min, c_lon_max],
        "shelf_0_200m": s_0_200,
        "upper_slope_200_500m": s_200_500,
        "shelf_upper_slope_0_500m": s_0_500,
        "deep_gt500m": s_gt500,
        "polarstern_ps97_px": int((rid[ocean] == 10857).sum()),
        "gap98_px": int((rid[ocean] == 10847).sum()),
        "ew9101_px": int((rid[ocean] == 10888).sum()),
        "olex_px": int((rid[ocean] == 11019).sum()),
    }
    return summary, pd.DataFrame(fix_rows), pd.DataFrame(box_rows)


if __name__ == "__main__":
    print("Loading GMRT v4.3 regional and priority bathymetry...")
    b_reg = load_gmrt("regional")
    b_pri = load_gmrt("priority")
    print(
        f"  regional: shape={b_reg.z_m.shape}, dx={b_reg.dx_m:.1f} m, dy={b_reg.dy_m:.1f} m, "
        f"z=[{b_reg.z_m.min():.1f}, {b_reg.z_m.max():.1f}] m"
    )
    print(
        f"  priority: shape={b_pri.z_m.shape}, dx={b_pri.dx_m:.1f} m, dy={b_pri.dy_m:.1f} m, "
        f"z=[{b_pri.z_m.min():.1f}, {b_pri.z_m.max():.1f}] m"
    )

    print("\n=== Physical Orientation & Depth Sanity Checks ===")
    checks = [
        ("Inland Península Mitre", -54.75, -66.2, b_reg),
        ("7 nm S Cabo Hall (True)", -55.0635, -65.5559, b_pri),
        ("8 nm SW Cabo Buen Suceso (True)", -55.0345, -65.5569, b_pri),
        ("6.5 nm Mv 161° CBS (B.N.P. 62/919)", -55.0427, -65.3323, b_pri),
    ]
    for label, la, lo, g in checks:
        print(
            f"  {label:36s}: elev={float(g.elevation(la, lo)):8.2f} m, "
            f"depth={float(g.depth_m(la, lo)):6.2f} m, slope={float(g.slope_at(la, lo)):4.2f}°, "
            f"MB={bool(g.has_multibeam(la, lo))}"
        )

    decl_df = verified_declination_table()
    pos_df = build_archival_positions(decl_df)
    summary, fixes_df = multibeam_coverage_report(b_pri, pos_df)

    print("\n=== Priority Corridor Multibeam Coverage Audit ===")
    for k in (
        "corridor_multibeam_pct",
        "corridor_ocean_area_km2",
        "corridor_multibeam_area_km2",
        "shelf_0_200m_pct",
        "upper_slope_200_500m_pct",
        "shelf_upper_slope_0_500m_pct",
        "mid_slope_500_1000m_pct",
        "deep_gt_1000m_pct",
        "full_grid_multibeam_pct",
        "fixes_in_priority_grid",
        "fixes_mapped_count",
    ):
        v = summary[k]
        print(f"  {k:32s}: {v:.2f}" if isinstance(v, float) else f"  {k:32s}: {v}")

    print("\n=== Archival Fix Depths, Slopes & Multibeam Status ===")
    print(
        fixes_df[
            [
                "fix_key",
                "convention",
                "lat",
                "lon",
                "depth_m",
                "slope_deg",
                "tri_m",
                "has_multibeam",
                "nearest_multibeam_km",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== Multibeam Seabed Relief Anomaly Scan ===")
    anom_df = scan_multibeam_anomalies(b_pri)
    print(f"  Total clusters above threshold: {len(anom_df)}")
    if len(anom_df):
        print("  Counts by interpretation:")
        for interp, cnt in anom_df["interpretation"].value_counts().items():
            print(f"    [{cnt:3d}] {interp}")
        print("\n  Top 10 prioritized features:")
        print(
            anom_df[
                [
                    "lat",
                    "lon",
                    "depth_m",
                    "peak_relief_m",
                    "plane_relief_m",
                    "background_rms_m",
                    "local_slope_deg",
                    "footprint_m2",
                    "dist_to_cabo_hall_fix_km",
                    "interpretation",
                ]
            ]
            .head(10)
            .round(2)
            .to_string(index=False)
        )
