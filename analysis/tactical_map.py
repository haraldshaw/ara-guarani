"""Generate a self-contained interactive HTML tactical map for the ARA Guaraní (1958) search plan.

Uses Leaflet 1.9.4 (loaded via unpkg CDN with SHA-256 SRI integrity when online; displays a clear
layout-neutral offline fallback with clickable links to the static plates in `../figures/` when
opened completely offline, while keeping scenario KPI switching active and disabling map-only controls).

Key design features:
- Zero-API-key seamless dark naval basemap: a single Mercator-warped GMRT v4.3 shaded-relief
  mosaic compositing regional + high-resolution priority bathymetry/terrain using physical meter
  cell spacing (zero internal seams), rendered inside a dedicated Leaflet `bathyBasePane`
  (zIndex 250) strictly below `heatPane` (320) and `mbPane` (350) so basemap roundtrips can
  never occlude active Bayesian heatmaps.
- Alternate keyless Esri Ocean basemap (`maxNativeZoom: 10`, Ocean Reference labels capped at
  `maxZoom: 11` to prevent blurry z12–z14 raster text) with full light-mode contrast restyling
  (including drifter tracks, contours, boxes, and pale-blue fallback ocean background).
- Mutually exclusive Scenario selector (C Consensus, A Rapid Founder, B Crippled Drift, D + B.N.P.)
  synchronizing heatmap, matching 50/80/90% HPD contours, active MAP marker, header depth/coords,
  per-scenario multibeam 90% KPI, and scientifically accurate B.N.P. independence/prior caption.
- Mobile-first zero-clipping layout: 7-column priority table fits cleanly even at 360px width,
  fixed full-height mobile layers drawer, >=44 px tap targets, autoPan popup clearance, valid
  ARIA 1.2 landmarks/controls, Spanish localization, OpenGraph/Twitter Cards, and SVG favicon.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, LinearSegmentedColormap
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

try:
    from bathymetry import BathymetryGrid, load_gmrt
    from bayesian import hpd_level_map
    from data_catalog import LANDMARKS
    from metocean import load_real_drifters
except ImportError:  # pragma: no cover
    from .bathymetry import BathymetryGrid, load_gmrt
    from .bayesian import hpd_level_map
    from .data_catalog import LANDMARKS
    from .metocean import load_real_drifters

# Verified SHA-256 SRI hashes for Leaflet 1.9.4 (identical on unpkg & jsDelivr)
LEAFLET_CSS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
LEAFLET_CSS_SRI = "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="
LEAFLET_JS_URL = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
LEAFLET_JS_SRI = "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="

SITE_BASE_URL = "https://haraldshaw.github.io/ara-guarani"
OG_IMAGE_URL = f"{SITE_BASE_URL}/figures/04-bayesian-wreck-map.png"
FAVICON_DATA_URI = (
    "data:image/svg+xml,"
    "%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2064%2064'%3E"
    "%3Crect%20width='64'%20height='64'%20rx='14'%20fill='%23071926'/%3E"
    "%3Ccircle%20cx='32'%20cy='32'%20r='22'%20fill='none'%20stroke='%2366e4cd'%20stroke-width='3'/%3E"
    "%3Ccircle%20cx='32'%20cy='32'%20r='12'%20fill='none'%20stroke='%23ffd166'%20stroke-width='2'%20stroke-dasharray='4%203'/%3E"
    "%3Ccircle%20cx='32'%20cy='32'%20r='4.5'%20fill='%23ff4d4d'/%3E"
    "%3C/svg%3E"
)

SPANISH_FIX_LABELS: dict[tuple[str, str], str] = {
    ("isla_nueva_emergency", "true"): "10 mn SW de Isla Nueva (primer reporte de emergencia · Verdadero)",
    ("cabo_hall_last_contact", "true"): "7 mn S de Cabo Hall (último contacto 11:35 ART · Verdadero)",
    ("cabo_hall_last_contact", "1958_magnetic"): "7 mn S de Cabo Hall (hipótesis magnética 1958 — falsada)",
    ("oil_slick_cbs_sw", "true"): "8 mn SW de Cabo Buen Suceso (afloramiento Bunker C · Verdadero)",
    ("oil_slick_cbs_220", "true"): "8 mn 220° de Cabo Buen Suceso (afloramiento Bunker C · Verdadero)",
    ("bnp_62_919_honors", "true"): "6,5 mn Mv. 161° de Cabo Buen Suceso (B.N.P. 62/919 · Verdadero)",
}

SPANISH_BOX_NAMES: dict[str, str] = {
    "Tier 1A": "Núcleo plataforma exterior Cabo Hall–CBS",
    "Tier 1B": "Flanco este · borde de plataforma / talud",
    "Tier 2": "Flanco norte · plataforma interna",
    "Tier 3": "Flanco oeste · plataforma media",
}

SPANISH_LANDMARK_DISPLAY: dict[str, dict[str, Any]] = {
    "isla_nueva_center": {"name": "Isla Nueva", "permanent": True, "min_zoom": 6, "anchor": [34, 16]},
    "cabo_san_pio": {"name": "Cabo San Pío", "permanent": False, "min_zoom": 10, "anchor": [-6, 12]},
    "bahia_aguirre": {"name": "Bahía Aguirre", "permanent": False, "min_zoom": 10, "anchor": [-6, 12]},
    "cabo_hall": {"name": "Cabo Hall", "permanent": True, "min_zoom": 6, "anchor": [68, 12]},
    "bahia_valentin": {"name": "Bahía Valentín", "permanent": True, "min_zoom": 11, "anchor": [-6, 14]},
    "cabo_buen_suceso": {"name": "Cabo Buen Suceso", "permanent": True, "min_zoom": 6, "anchor": [-6, 16]},
    "bahia_buen_suceso": {"name": "Bahía Buen Suceso", "permanent": False, "min_zoom": 10, "anchor": [-6, 12]},
    "estrecho_le_maire": {
        "name": "Estrecho de Le Maire",
        "permanent": True,
        "min_zoom": 9,
        "anchor": [126, 10],
        "lat_override": -54.83,
        "lon_override": -65.16,
    },
    "bahia_franklin": {"name": "Bahía Franklin", "permanent": False, "min_zoom": 10, "anchor": [-6, 12]},
    "isla_de_los_estados_e": {
        "name": "Isla de los Estados",
        "permanent": True,
        "min_zoom": 6,
        "anchor": [58, 16],
        "lat_override": -54.77,
        "lon_override": -64.26,
    },
}


def _fmt_es(val: float, decimals: int = 1) -> str:
    """Format numeric scalar with Spanish decimal comma."""
    return f"{val:.{decimals}f}".replace(".", ",")


def _mercator_y(lat_deg: np.ndarray | float) -> np.ndarray:
    rad = np.deg2rad(np.clip(lat_deg, -85.0, 85.0))
    return np.log(np.tan(np.pi / 4.0 + rad / 2.0))


def _resample_rows_to_mercator(arr_asc_lat: np.ndarray, lats_asc: np.ndarray, out_h: int | None = None) -> np.ndarray:
    """Warp an ascending-latitude 2D/3D raster to North-up linear Web Mercator rows for exact Leaflet alignment."""
    h_in = arr_asc_lat.shape[0]
    h_out = int(out_h) if out_h is not None else h_in
    y_min = float(_mercator_y(float(lats_asc[0])))
    y_max = float(_mercator_y(float(lats_asc[-1])))
    y_grid = np.linspace(y_max, y_min, h_out)
    lat_grid = np.rad2deg(2.0 * np.arctan(np.exp(y_grid)) - np.pi / 2.0)
    idx_f = np.interp(lat_grid, lats_asc, np.arange(h_in, dtype=np.float64))
    idx_lo = np.clip(np.floor(idx_f).astype(int), 0, h_in - 1)
    idx_hi = np.clip(idx_lo + 1, 0, h_in - 1)
    w = (idx_f - idx_lo).astype(np.float64)
    if arr_asc_lat.ndim == 2:
        return (1.0 - w)[:, None] * arr_asc_lat[idx_lo] + w[:, None] * arr_asc_lat[idx_hi]
    return (1.0 - w)[:, None, None] * arr_asc_lat[idx_lo] + w[:, None, None] * arr_asc_lat[idx_hi]


def _extract_contour_geojson(
    lats: np.ndarray,
    lons: np.ndarray,
    field: np.ndarray,
    levels: list[float],
    prop_name: str,
    labels: dict[float, str] | None = None,
) -> dict:
    """Extract matplotlib 2D contour lines as RFC 7946 GeoJSON LineString/MultiLineString features."""
    fig, ax = plt.subplots(figsize=(4, 4))
    cs = ax.contour(lons, lats, field, levels=levels)
    features = []
    for lv, segs in zip(cs.levels, cs.allsegs):
        lines = []
        for seg in segs:
            if len(seg) < 3:
                continue
            step = max(1, len(seg) // 160)
            pts = seg[::step]
            if not np.allclose(pts[-1], seg[-1]):
                pts = np.vstack([pts, seg[-1:]])
            lines.append([[round(float(x), 5), round(float(y), 5)] for x, y in pts])
        if lines:
            lv_f = float(lv)
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        prop_name: lv_f,
                        "label": labels.get(lv_f, f"{lv_f:g}") if labels else f"{lv_f:g}",
                    },
                    "geometry": {"type": "MultiLineString", "coordinates": lines},
                }
            )
    plt.close(fig)
    return {"type": "FeatureCollection", "features": features}


def _grid_to_data_uri_png(
    grid: np.ndarray,
    lats: np.ndarray,
    cmap_colors: list[tuple[float, str]],
    alpha_power: float = 0.72,
    mask: np.ndarray | None = None,
) -> str:
    """Render a 2D scalar array (ascending lat rows) into a Mercator-warped transparent base64 PNG."""
    arr = np.asarray(grid, dtype=np.float64)
    if mask is not None:
        arr = np.where(mask, arr, 0.0)
    mx = float(np.nanmax(arr)) if arr.size else 0.0
    norm_asc = np.clip(arr / mx, 0.0, 1.0) if mx > 0 else np.zeros_like(arr)
    norm_merc = np.clip(_resample_rows_to_mercator(norm_asc, lats), 0.0, 1.0)
    cmap = LinearSegmentedColormap.from_list("custom_heat", cmap_colors)
    rgba = cmap(norm_merc)
    alpha = np.where(norm_merc > 0.015, np.power(norm_merc, alpha_power) * 0.86, 0.0)
    rgba[..., 3] = alpha

    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _multibeam_mask_png(bathy_priority: BathymetryGrid) -> str:
    """Render real public GMRT multibeam coverage cells into a Mercator-warped transparent cyan PNG."""
    mb = bathy_priority.multibeam_mask
    if mb is None:
        return ""
    sub_f = mb[::4, ::4].astype(np.float64)
    lats_sub = bathy_priority.lats[::4]
    warped = _resample_rows_to_mercator(sub_f, lats_sub) >= 0.45
    rgba = np.zeros(warped.shape + (4,), dtype=np.float32)
    rgba[warped] = [0.22, 0.86, 0.82, 0.50]
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _seamless_dark_bathy_mosaic_png(
    bathy_regional: BathymetryGrid | None,
    bathy_priority: BathymetryGrid,
    out_width: int = 1120,
) -> tuple[str, list[list[float]]]:
    """Render a SINGLE seamless Mercator-warped dark naval GMRT v4.3 bathymetry/terrain mosaic.

    Composites high-resolution `bathy_priority` into `bathy_regional` *before* physical-meter
    hillshading, then feathers the outer 28 pixels smoothly to alpha=0 so there are ZERO internal
    or outer rectangular seams at any zoom level.
    """
    base = bathy_regional if bathy_regional is not None else bathy_priority
    lat_min, lat_max = float(base.lats[0]), float(base.lats[-1])
    lon_min, lon_max = float(base.lons[0]), float(base.lons[-1])

    y_min, y_max = float(_mercator_y(lat_min)), float(_mercator_y(lat_max))
    lon_span_rad = np.deg2rad(lon_max - lon_min)
    aspect = (y_max - y_min) / max(lon_span_rad, 1e-6)
    out_h = max(320, int(round(out_width * aspect)))

    # Uniform Mercator pixel grid (row 0 = North, col 0 = West)
    y_vec = np.linspace(y_max, y_min, out_h)
    lat_vec = np.rad2deg(2.0 * np.arctan(np.exp(y_vec)) - np.pi / 2.0)
    lon_vec = np.linspace(lon_min, lon_max, out_width)
    la2d, lo2d = np.meshgrid(lat_vec, lon_vec, indexing="ij")

    interp_base = RegularGridInterpolator(
        (base.lats, base.lons),
        base.z_m.astype(np.float64),
        bounds_error=False,
        fill_value=np.nan,
    )
    z_mosaic = interp_base(np.stack([la2d, lo2d], axis=-1))

    # Blend high-resolution priority bathymetry seamlessly inside the corridor BEFORE shading
    if bathy_regional is not None:
        p_lat0, p_lat1 = float(bathy_priority.lats[0]), float(bathy_priority.lats[-1])
        p_lon0, p_lon1 = float(bathy_priority.lons[0]), float(bathy_priority.lons[-1])
        in_p = (la2d >= p_lat0) & (la2d <= p_lat1) & (lo2d >= p_lon0) & (lo2d <= p_lon1)
        if np.any(in_p):
            interp_pri = RegularGridInterpolator(
                (bathy_priority.lats, bathy_priority.lons),
                bathy_priority.z_m.astype(np.float64),
                bounds_error=False,
                fill_value=np.nan,
            )
            z_pri = interp_pri(np.stack([la2d[in_p], lo2d[in_p]], axis=-1))
            # Smooth 0.04° feather at priority perimeter
            margin = 0.04
            w_lat = np.clip(np.minimum(la2d[in_p] - p_lat0, p_lat1 - la2d[in_p]) / margin, 0.0, 1.0)
            w_lon = np.clip(np.minimum(lo2d[in_p] - p_lon0, p_lon1 - lo2d[in_p]) / margin, 0.0, 1.0)
            w_blend = 0.5 * (1.0 - np.cos(np.pi * np.minimum(w_lat, w_lon)))
            valid = np.isfinite(z_pri)
            z_cur = z_mosaic[in_p]
            z_mosaic[in_p] = np.where(valid, w_blend * z_pri + (1.0 - w_blend) * z_cur, z_cur)

    z_mosaic = np.nan_to_num(z_mosaic, nan=-2000.0)
    ocean = z_mosaic < 0.0
    depth = np.where(ocean, -z_mosaic, 0.0)
    elev = np.where(~ocean, z_mosaic, 0.0)

    # Physical meter cell size so hillshading is realistic and uniform
    mid_lat = 0.5 * (lat_min + lat_max)
    dx_m = float((lon_max - lon_min) * 111320.0 * np.cos(np.deg2rad(mid_lat)) / max(out_width - 1, 1))
    dy_m = float((lat_max - lat_min) * 111320.0 / max(out_h - 1, 1))

    ocean_cmap = LinearSegmentedColormap.from_list(
        "dark_naval_bathy",
        [
            (0.00, "#195a73"),
            (0.14, "#11435c"),
            (0.32, "#0b2e43"),
            (0.62, "#071e30"),
            (1.00, "#04121f"),
        ],
    )
    land_cmap = LinearSegmentedColormap.from_list(
        "dark_naval_land",
        [
            (0.00, "#1f2c34"),
            (0.45, "#2a3a43"),
            (1.00, "#41555f"),
        ],
    )

    ls = LightSource(azdeg=315, altdeg=38)
    ocean_norm = mcolors.PowerNorm(gamma=0.58, vmin=0.0, vmax=2200.0)
    land_norm = mcolors.Normalize(vmin=0.0, vmax=900.0)

    rgb_ocean = ls.shade(depth, cmap=ocean_cmap, norm=ocean_norm, vert_exag=3.5, dx=dx_m, dy=dy_m, blend_mode="soft")[:, :, :3]
    rgb_land = ls.shade(elev, cmap=land_cmap, norm=land_norm, vert_exag=4.0, dx=dx_m, dy=dy_m, blend_mode="soft")[:, :, :3]
    rgb = np.where(ocean[:, :, None], rgb_ocean, rgb_land)

    # Crisp subtle sand shoreline
    coast = np.zeros_like(ocean)
    coast[1:, :] |= ocean[1:, :] != ocean[:-1, :]
    coast[:, 1:] |= ocean[:, 1:] != ocean[:, :-1]
    rgb[coast] = [0.72, 0.67, 0.58]

    # Smooth 42-px cosine alpha feather on outer mosaic edges so it melts softly into outer Esri dark tiles
    edge_px = 42
    ry = np.minimum(np.arange(out_h), np.arange(out_h)[::-1])
    rx = np.minimum(np.arange(out_width), np.arange(out_width)[::-1])
    fy = 0.5 * (1.0 - np.cos(np.pi * np.clip(ry / edge_px, 0.0, 1.0)))
    fx = 0.5 * (1.0 - np.cos(np.pi * np.clip(rx / edge_px, 0.0, 1.0)))
    alpha = (fy[:, None] * fx[None, :])

    rgba_u8 = np.empty((out_h, out_width, 4), dtype=np.uint8)
    rgba_u8[:, :, :3] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    rgba_u8[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    img = Image.fromarray(rgba_u8, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=86, method=4)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{b64}", [[lat_min, lon_min], [lat_max, lon_max]]


def _real_drifter_tracks_geojson(drifter_val_df: pd.DataFrame, max_tracks: int = 50) -> dict:
    """Extract up to `max_tracks` real NOAA GDP satellite drifter 96-hr track segments as GeoJSON."""
    raw = load_real_drifters("malvinas")
    id_col = "ID" if "ID" in raw.columns else "drifter_id"
    d96 = drifter_val_df[drifter_val_df["horizon_hr"] == 96].head(max_tracks)
    features = []
    for row in d96.itertuples():
        sub = raw[raw[id_col] == row.drifter_id]
        t0 = row.entry_time_utc
        t1 = t0 + pd.Timedelta(hours=96)
        seg = sub[(sub["time_utc"] >= t0) & (sub["time_utc"] <= t1)].sort_values("time_utc")
        if len(seg) < 2:
            continue
        coords = [[round(float(lo), 4), round(float(la), 4)] for lo, la in zip(seg["longitude"], seg["latitude"])]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "drifter_id": str(row.drifter_id),
                    "disp_nm": round(float(row.disp_nm), 1),
                    "bearing_deg": round(float(row.bearing_deg), 1),
                    "near_isla_estados": bool(row.near_isla_estados),
                },
                "geometry": {"type": "LineString", "coordinates": coords},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def build_tactical_map(
    pos_df: pd.DataFrame,
    bathy_priority: BathymetryGrid,
    bundle: dict[str, Any],
    boxes_df: pd.DataFrame,
    boxes_geojson: dict,
    tracks_geojson: dict,
    drifter_val_df: pd.DataFrame,
    out_path: Path,
    mb_summary: dict[str, Any] | None = None,
    bathy_regional: BathymetryGrid | None = None,
) -> Path:
    """Write interactive self-contained HTML tactical map to `out_path`."""
    grid_lats = bundle["grid_lats"]
    grid_lons = bundle["grid_lons"]
    post_c = bundle["posteriors"]["scenario_C_consensus"]
    post_a = bundle["posteriors"]["scenario_A_rapid_founder"]
    post_b = bundle["posteriors"]["scenario_B_crippled_drift"]
    post_d = bundle["posteriors"]["scenario_D_with_bnp161"]
    stats_c = bundle["stats_by_scenario"]["scenario_C_consensus"]
    stats_a = bundle["stats_by_scenario"]["scenario_A_rapid_founder"]
    stats_b = bundle["stats_by_scenario"]["scenario_B_crippled_drift"]
    stats_d = bundle["stats_by_scenario"]["scenario_D_with_bnp161"]
    n_drifters_96 = int((drifter_val_df["horizon_hr"] == 96).sum())
    gmrt_0_500_pct = float(mb_summary["shelf_upper_slope_0_500m_pct"]) if mb_summary else 0.48
    scen_b_dist_bnp_km = float(stats_b["dist_map_to_bnp161_km"])

    if bathy_regional is None:
        try:
            bathy_regional = load_gmrt("regional")
        except Exception:
            bathy_regional = None

    # Single seamless dark naval GMRT mosaic (ZERO internal seams, feathered outer edges!)
    mosaic_uri, mosaic_bounds = _seamless_dark_bathy_mosaic_png(bathy_regional, bathy_priority, out_width=1120)

    # Heatmaps as Mercator-warped transparent PNG data URIs
    heat_colors = [(0.0, "#0a2233"), (0.35, "#006961"), (0.70, "#e89a2c"), (1.0, "#af4230")]
    heat_c_uri = _grid_to_data_uri_png(post_c, grid_lats, heat_colors, alpha_power=0.62)
    heat_a_uri = _grid_to_data_uri_png(post_a, grid_lats, [(0.0, "#102b3d"), (0.5, "#2b8cbe"), (1.0, "#66e4cd")], alpha_power=0.65)
    heat_b_uri = _grid_to_data_uri_png(post_b, grid_lats, [(0.0, "#2b1630"), (0.5, "#c55a11"), (1.0, "#ffd166")], alpha_power=0.65)
    heat_d_uri = _grid_to_data_uri_png(post_d, grid_lats, [(0.0, "#240a14"), (0.5, "#a61c3c"), (1.0, "#ff9b85")], alpha_power=0.65)
    mb_uri = _multibeam_mask_png(bathy_priority)

    # Per-scenario HPD credible contours
    hpd_labels = {0.50: "50% HPD", 0.80: "80% HPD", 0.90: "90% HPD"}
    hpd_by_scenario = {
        "C": _extract_contour_geojson(grid_lats, grid_lons, hpd_level_map(post_c), [0.50, 0.80, 0.90], "hpd_level", hpd_labels),
        "A": _extract_contour_geojson(grid_lats, grid_lons, hpd_level_map(post_a), [0.50, 0.80, 0.90], "hpd_level", hpd_labels),
        "B": _extract_contour_geojson(grid_lats, grid_lons, hpd_level_map(post_b), [0.50, 0.80, 0.90], "hpd_level", hpd_labels),
        "D": _extract_contour_geojson(grid_lats, grid_lons, hpd_level_map(post_d), [0.50, 0.80, 0.90], "hpd_level", hpd_labels),
    }

    # Bathymetry isobaths (clean Spanish labels)
    isobaths_geo = _extract_contour_geojson(
        bathy_priority.lats[::4], bathy_priority.lons[::4], bathy_priority.z_m[::4, ::4],
        levels=[-1000.0, -500.0, -200.0, -100.0, -50.0, 0.0],
        prop_name="elevation_m",
        labels={-1000.0: "1000 m", -500.0: "500 m", -200.0: "200 m", -100.0: "100 m", -50.0: "50 m", 0.0: "Línea de costa"},
    )

    boxes_geo_es = {
        "type": "FeatureCollection",
        "features": [
            {
                **feat,
                "properties": {
                    **feat["properties"],
                    "name_es": SPANISH_BOX_NAMES.get(feat["properties"].get("tier", ""), feat["properties"].get("name", "")),
                },
            }
            for feat in boxes_geojson.get("features", [])
        ],
    }

    # Archival fixes (True Nautical + Magnetic counterfactual for Cabo Hall); active MAP marker is managed dynamically!
    true_nm = pos_df[(pos_df["convention"] == "true") & (pos_df["mile_unit"] == "nautical")]
    mag_ch = pos_df[
        (pos_df["fix_key"] == "cabo_hall_last_contact")
        & (pos_df["convention"] == "1958_magnetic")
        & (pos_df["mile_unit"] == "nautical")
    ]
    fix_points = []
    for row in pd.concat([true_nm, mag_ch], ignore_index=True).itertuples():
        es_label = SPANISH_FIX_LABELS.get(
            (str(row.fix_key), str(row.convention)),
            f"{row.label} ({'Magnético 1958' if 'magnetic' in str(row.convention) else 'Verdadero'})",
        )
        fix_points.append(
            {
                "key": row.fix_key,
                "label": es_label,
                "type": row.evidence_type,
                "convention": row.convention,
                "lat": round(float(row.lat), 5),
                "lon": round(float(row.lon), 5),
            }
        )

    landmarks_list = []
    for k, cfg in SPANISH_LANDMARK_DISPLAY.items():
        if k not in LANDMARKS:
            continue
        lm = LANDMARKS[k]
        landmarks_list.append(
            {
                "key": k,
                "name": cfg["name"],
                "lat": round(float(cfg.get("lat_override", lm.lat)), 5),
                "lon": round(float(cfg.get("lon_override", lm.lon)), 5),
                "permanent": bool(cfg["permanent"]),
                "minZoom": int(cfg["min_zoom"]),
                "anchor": list(cfg["anchor"]),
            }
        )

    drifters_geo = _real_drifter_tracks_geojson(drifter_val_df, max_tracks=50)

    # Compact 7-column table fitting cleanly at 336 px (ZERO horizontal clipping on desktop OR 360px Android!)
    # Uses a real <button> inside <td> instead of role="button" on <tr> (ARIA 1.2 compliant!)
    box_rows_html = []
    for r in boxes_df.itertuples():
        box_rows_html.append(
            f'<tr class="box-row" data-tier="{r.tier}">'
            f'<td class="tier-cell"><button type="button" class="tier-btn" data-tier="{r.tier}" '
            f'aria-label="Enfocar {r.tier} en el mapa">'
            f'<span class="tier-name">{r.tier}</span>'
            f'<span class="tier-coord">{r.center_lat:.3f}, {r.center_lon:.3f}</span>'
            f"</button></td>"
            f'<td class="nowrap">{r.depth_min_m:.0f}–{r.depth_max_m:.0f}</td>'
            f'<td class="nowrap">{_fmt_es(r.ocean_area_km2, 1)}</td>'
            f'<td class="nowrap">{_fmt_es(100*r.poc, 1)}%</td>'
            f'<td class="nowrap"><b>{_fmt_es(100*r.pos, 1)}%</b></td>'
            f'<td class="nowrap">{_fmt_es(r.auv_survey_hours, 1)}</td>'
            f'<td class="nowrap">{_fmt_es(r.multibeam_mapped_pct, 0)}%</td>'
            f"</tr>"
        )

    def _scen_entry(
        code: str,
        st: dict[str, Any],
        name: str,
        short_label: str,
        depth_sub: str,
        bnp_label: str,
    ) -> dict[str, Any]:
        return {
            "code": code,
            "name": name,
            "shortLabel": short_label,
            "depth": f"{st['map_depth_m']:.0f} m",
            "depthSub": depth_sub,
            "lt500": f"{_fmt_es(100*(st['p_shelf_lt200m']+st['p_upper_200_500m']), 1)}%",
            "mb90": f"{_fmt_es(st['mb_mapped_90_pct'], 2)}%",
            "hpd90_km2": f"{_fmt_es(st['area_90_km2'], 1)} km²",
            "bnp_hpd": f"{_fmt_es(100*st['bnp161_hpd_level'], 1)}% HPD",
            "bnpLabel": bnp_label,
            "mapLat": round(float(st["map_lat"]), 5),
            "mapLon": round(float(st["map_lon"]), 5),
            "mapCoord": f"{st['map_lat']:.4f}°, {st['map_lon']:.4f}°",
        }

    scenario_meta = {
        "C": _scen_entry(
            "C", stats_c,
            "Escenario C · Consenso (sin B.N.P. 62/919)",
            "MAP Consenso:",
            "Profundidad MAP (borde plataforma)",
            "Posición B.N.P. 62/919 (indep.)",
        ),
        "A": _scen_entry(
            "A", stats_a,
            "Escenario A · Hundimiento rápido (0–1,5 h)",
            "MAP Esc. A:",
            "Profundidad MAP (borde plataforma)",
            "Posición B.N.P. 62/919 (indep.)",
        ),
        "B": _scen_entry(
            "B", stats_b,
            "Escenario B · Deriva/navegación averiada (0,5–5 h)",
            "MAP Esc. B:",
            "Profundidad MAP (talud superior)",
            "Posición B.N.P. 62/919 (indep.)",
        ),
        "D": _scen_entry(
            "D", stats_d,
            "Escenario D · Consenso + prior B.N.P. 62/919",
            "MAP Esc. D:",
            "Profundidad MAP (talud superior)",
            "Posición B.N.P. 62/919 (con prior)",
        ),
    }

    payload = {
        "postBounds": [[float(grid_lats[0]), float(grid_lons[0])], [float(grid_lats[-1]), float(grid_lons[-1])]],
        "bathyBounds": [
            [float(bathy_priority.lats[0]), float(bathy_priority.lons[0])],
            [float(bathy_priority.lats[-1]), float(bathy_priority.lons[-1])],
        ],
        "mosaicBounds": mosaic_bounds,
        "darkMosaic": mosaic_uri,
        "heat": {"C": heat_c_uri, "A": heat_a_uri, "B": heat_b_uri, "D": heat_d_uri},
        "hpd": hpd_by_scenario,
        "scenarioMeta": scenario_meta,
        "mbMask": mb_uri,
        "isobaths": isobaths_geo,
        "boxes": boxes_geo_es,
        "tracks": tracks_geojson,
        "drifters": drifters_geo,
        "fixes": fix_points,
        "landmarks": landmarks_list,
    }

    meta_desc = (
        "Reconstrucción cuantitativa abierta del naufragio del ARA Guaraní (15 oct 1958, 38 tripulantes): "
        "posterior bayesiano sin circularidad, auditoría batimétrica GMRT/IBCSO y plan de sonar AUV de 48 h."
    )

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ARA Guaraní (R-7, 1958) · Mapa Táctico Bayesiano y Plan de Sonar</title>
  <meta name="description" content="{meta_desc}" />
  <link rel="canonical" href="{SITE_BASE_URL}/" />
  <link rel="icon" type="image/svg+xml" href="{FAVICON_DATA_URI}" />
  <meta property="og:type" content="website" />
  <meta property="og:title" content="ARA Guaraní (R-7, 1958) · Mapa Táctico Bayesiano y Plan de Sonar" />
  <meta property="og:description" content="{meta_desc}" />
  <meta property="og:url" content="{SITE_BASE_URL}/" />
  <meta property="og:image" content="{OG_IMAGE_URL}" />
  <meta property="og:image:width" content="2240" />
  <meta property="og:image:height" content="1408" />
  <meta property="og:image:alt" content="Mapa bayesiano multi-escenario del naufragio del ARA Guaraní sobre batimetría GMRT v4.3" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="ARA Guaraní (R-7, 1958) · Mapa Táctico Bayesiano y Plan de Sonar" />
  <meta name="twitter:description" content="{meta_desc}" />
  <meta name="twitter:image" content="{OG_IMAGE_URL}" />
  <meta name="twitter:image:alt" content="Mapa bayesiano multi-escenario del naufragio del ARA Guaraní sobre batimetría GMRT v4.3" />
  <link rel="stylesheet" href="{LEAFLET_CSS_URL}" integrity="{LEAFLET_CSS_SRI}" crossorigin="" />
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; background: #071926; color: #eef4f6; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex; flex-direction: column; height: 100dvh; overflow: hidden;
    }}
    header {{
      padding: 9px 16px; background: #061520; border-bottom: 1px solid #1e3b4e;
      display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-shrink: 0;
    }}
    header h1 {{ margin: 0; font-size: 15px; letter-spacing: 0.35px; color: #66e4cd; line-height: 1.25; }}
    header .sub {{ font-size: 11.5px; color: #b4c9d2; margin-top: 2px; }}
    header .hdr-right {{ text-align: right; white-space: nowrap; }}

    /* Top-level semantic layout: <main> (map) + sibling <aside> (complementary) */
    .layout {{ display: flex; flex: 1; min-height: 0; }}
    main.map-wrap {{ flex: 1; display: flex; min-width: 0; min-height: 0; }}
    #map {{ flex: 1; background: #051624; min-height: 360px; position: relative; }}
    #map.light-basemap {{ background: #cfe2ec; }}
    #map.offline-mode {{ height: auto !important; min-height: 0 !important; max-height: none !important; overflow: visible !important; }}
    body.offline-mode tr.box-row {{ cursor: default; }}
    body.offline-mode tr.box-row:hover {{ background: transparent; }}
    aside.sidebar {{
      width: 420px; max-width: 44vw; background: #0a1f2e; border-left: 1px solid #1e3b4e;
      overflow-y: auto; padding: 12px 14px 18px; font-size: 12.5px; line-height: 1.45;
    }}
    aside h2 {{
      font-size: 12px; text-transform: uppercase; letter-spacing: 0.75px; color: #66e4cd;
      margin: 14px 0 6px; border-bottom: 1px solid #1c394c; padding-bottom: 4px;
    }}
    aside h2:first-of-type {{ margin-top: 6px; }}
    .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }}
    .kpi {{ background: #0f2a3e; border: 1px solid #1f445c; border-radius: 6px; padding: 7px 9px; }}
    .kpi .v {{ font-size: 15.5px; font-weight: 700; color: #ffa374; line-height: 1.2; }}
    .kpi .k {{ font-size: 11px; color: #b7ccd5; margin-top: 2px; }}

    /* Accessible focus outlines across ALL controls */
    button:focus-visible, input:focus-visible, a:focus-visible {{
      outline: 2px solid #66e4cd !important; outline-offset: 2px !important;
    }}

    /* Scenario segmented switcher & opacity control */
    .scen-bar {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; margin: 6px 0 8px; }}
    .scen-btn {{
      appearance: none; background: #0f2a3e; color: #d5e5ec; border: 1px solid #244a63;
      border-radius: 6px; padding: 7px 4px; font-size: 11.5px; font-weight: 600;
      cursor: pointer; text-align: center; min-height: 36px; transition: background 0.12s, border-color 0.12s;
    }}
    .scen-btn:hover {{ background: #163a54; border-color: #66e4cd; }}
    .scen-btn.active {{ background: #144d5c; border-color: #66e4cd; color: #ffffff; box-shadow: inset 0 0 0 1px #66e4cd; }}
    .scen-caption {{ font-size: 11px; color: #a7c3cf; margin-bottom: 8px; }}
    .slider-row {{
      display: flex; align-items: center; gap: 8px; font-size: 11.5px; color: #b7ccd5;
      margin-bottom: 6px;
    }}
    .slider-row input[type="range"] {{ flex: 1; accent-color: #66e4cd; cursor: pointer; min-height: 32px; }}
    .view-actions {{ display: flex; gap: 6px; margin: 8px 0 4px; }}
    .view-btn {{
      flex: 1; background: #102e42; color: #dff2f7; border: 1px solid #264d66; border-radius: 6px;
      padding: 7px 8px; font-size: 11.5px; font-weight: 600; cursor: pointer; min-height: 36px;
    }}
    .view-btn:hover:not(:disabled) {{ background: #18425e; border-color: #66e4cd; }}
    button:disabled, input:disabled {{ opacity: 0.42; cursor: not-allowed !important; }}

    /* Zero-clipping 7-column priority sonar table */
    .table-wrap {{ width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
    th, td {{ border-bottom: 1px solid #1b3648; padding: 5px 3px; text-align: left; vertical-align: middle; }}
    th {{ color: #66e4cd; font-weight: 600; white-space: nowrap; font-size: 10.5px; }}
    td.nowrap {{ white-space: nowrap; font-variant-numeric: tabular-nums; }}
    td.tier-cell {{ padding: 2px 3px 2px 0; }}
    .tier-btn {{
      appearance: none; background: transparent; border: none; color: inherit; padding: 4px 5px;
      margin: 0; text-align: left; cursor: pointer; border-radius: 4px; display: flex;
      flex-direction: column; line-height: 1.2; width: 100%;
    }}
    .tier-btn:hover:not(:disabled) {{ background: #153b54; }}
    .tier-name {{ font-weight: 700; color: #ffffff; font-size: 11.5px; white-space: nowrap; }}
    .tier-coord {{ font-size: 9.5px; color: #9db7c4; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    tr.box-row {{ cursor: pointer; transition: background 0.12s; }}
    tr.box-row:hover {{ background: #13344a; }}

    /* Complete, cleanly wrapped legend */
    .legend-grid {{ display: grid; grid-template-columns: 1fr; gap: 5px; margin-top: 4px; }}
    .legend-item {{ display: flex; align-items: center; gap: 8px; font-size: 11.5px; color: #d6e4ea; }}
    .legend-dots {{
      display: grid; grid-template-columns: 1fr 1fr; gap: 5px 10px;
      background: #0d2638; border: 1px solid #1b3a4f; border-radius: 6px; padding: 6px 8px; margin-top: 2px;
    }}
    .legend-dot-item {{ display: inline-flex; align-items: center; gap: 6px; font-size: 11px; color: #d6e4ea; white-space: nowrap; }}
    .swatch {{ width: 14px; height: 10px; border-radius: 2px; display: inline-block; flex-shrink: 0; }}
    .swatch-dot {{ width: 11px; height: 11px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
    .swatch-line {{ width: 16px; height: 0; border-top: 2px solid #ffeb99; display: inline-block; flex-shrink: 0; }}
    .note {{ font-size: 11px; color: #9eb7c4; margin-top: 8px; }}
    abbr {{ text-decoration: underline dotted #66e4cd; cursor: help; }}

    /* Dark naval Leaflet controls & popups */
    .dark-ocean-tiles {{ filter: invert(1) hue-rotate(188deg) brightness(0.60) contrast(1.02) saturate(0.95); }}
    .leaflet-popup-pane {{ z-index: 1050 !important; }}
    .leaflet-bar a {{
      background: #0b2131 !important; color: #e8f3f7 !important; border-color: #244a63 !important;
      width: 34px !important; height: 34px !important; line-height: 34px !important; font-size: 17px !important;
    }}
    .leaflet-bar a:hover {{ background: #143850 !important; color: #66e4cd !important; }}
    .leaflet-control-layers {{
      background: rgba(10, 31, 46, 0.99) !important; color: #e8f3f7 !important;
      border: 1px solid #254b65 !important; border-radius: 8px !important;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.55) !important;
    }}
    .leaflet-control-layers-toggle {{
      background-color: #0b2131 !important; background-image: none !important;
      width: auto !important; height: auto !important; padding: 8px 12px !important;
      display: flex !important; align-items: center; gap: 6px;
      color: #66e4cd !important; font-size: 12.5px; font-weight: 700; text-decoration: none !important;
      border-radius: 7px; min-height: 38px;
    }}
    .leaflet-control-layers-toggle::before {{ content: "☰ Capas"; }}
    .leaflet-control-layers-expanded {{
      padding: 10px 14px !important; max-height: 68vh; overflow-y: auto; max-width: min(300px, 84vw);
    }}
    .leaflet-control-layers-expanded .leaflet-control-layers-toggle {{ display: none !important; }}
    .layers-close-bar {{
      display: none; justify-content: space-between; align-items: center; flex-shrink: 0;
      margin-bottom: 8px; padding-bottom: 8px; border-bottom: 1px solid #244a63;
      font-size: 13px; font-weight: 700; color: #66e4cd;
    }}
    .layers-close-btn {{
      background: #143850; color: #eef4f6; border: 1px solid #2f6180; border-radius: 6px;
      padding: 8px 14px; font-size: 12.5px; font-weight: 600; cursor: pointer; min-height: 44px; min-width: 92px;
    }}
    .leaflet-control-layers-list label {{
      display: flex; align-items: center; gap: 8px; padding: 3px 2px; font-size: 12px; cursor: pointer;
    }}
    .leaflet-control-layers-list input {{ accent-color: #66e4cd; width: 15px; height: 15px; flex-shrink: 0; }}
    .leaflet-control-layers-separator {{ border-top: 1px solid #244a63 !important; margin: 6px 0 !important; }}
    .leaflet-control-attribution {{
      background: rgba(6, 21, 32, 0.86) !important; color: #9cb7c4 !important;
      font-size: 10px !important; padding: 2px 6px !important;
    }}
    .leaflet-control-attribution a {{ color: #7cdbd0 !important; }}
    .leaflet-popup-content-wrapper, .leaflet-popup-tip {{
      background: #0b2131 !important; color: #eef4f6 !important;
      border: 1px solid #29526e; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55) !important;
    }}
    .leaflet-popup-content {{ margin: 10px 36px 10px 12px !important; font-size: 12px; line-height: 1.45; }}
    .leaflet-popup-close-button {{ color: #d5e5ec !important; font-size: 20px !important; width: 32px !important; height: 32px !important; line-height: 32px !important; }}
    .leaflet-tooltip {{
      background: rgba(7, 25, 38, 0.92) !important; color: #e9f2f5 !important;
      border: 1px solid #2c5773 !important; font-size: 11px;
    }}
    .geo-label {{
      background: transparent !important; border: none !important; box-shadow: none !important;
      color: #dbe7ec; font-size: 11px; font-weight: 600; letter-spacing: 0.25px; white-space: nowrap;
      text-shadow: 0 1px 3px #041019, 0 0 6px #041019; pointer-events: none;
    }}
    .light-basemap .geo-label {{
      color: #102a3d; text-shadow: 0 1px 2px rgba(255,255,255,0.94), 0 0 5px rgba(255,255,255,0.94);
    }}

    /* Mobile layout: natural vertical flow, full-viewport layers drawer, >=44px touch targets */
    @media (max-width: 900px) {{
      body {{ height: auto; min-height: 100dvh; overflow-y: auto; }}
      header {{ padding: 8px 12px; }}
      header h1 {{ font-size: 13.5px; }}
      header .sub {{ font-size: 11px; }}
      header .hdr-right {{ display: none; }}
      .layout {{ flex-direction: column; flex: 0 0 auto; }}
      main.map-wrap {{ width: 100%; flex: none; }}
      #map {{ width: 100%; height: 55dvh; min-height: 320px; max-height: 460px; flex: none; }}
      aside.sidebar {{
        width: 100%; max-width: 100%; border-left: none; border-top: 1px solid #1e3b4e;
        overflow-y: visible; padding: 12px 12px 24px;
      }}
      .scen-btn, .view-btn {{ min-height: 44px; font-size: 12px; }}
      .slider-row input[type="range"] {{ min-height: 44px; }}
      .tier-btn {{ min-height: 44px; justify-content: center; padding: 6px 4px; }}
      tr.box-row td {{ padding: 4px 2.5px; font-size: 10.5px; }}
      .leaflet-bar a {{ width: 44px !important; height: 44px !important; line-height: 44px !important; font-size: 20px !important; }}
      .leaflet-control-layers-toggle {{ min-height: 44px; padding: 10px 14px !important; font-size: 13px; }}
      .leaflet-top.leaflet-right:has(.leaflet-control-layers-expanded) {{ z-index: 1300 !important; }}
      .leaflet-control-layers-expanded {{
        position: fixed !important; top: 10px !important; left: 10px !important; right: 10px !important;
        margin: 0 !important; max-width: none !important; max-height: calc(100dvh - 20px) !important;
        z-index: 1300 !important; padding: 12px 14px !important;
        display: flex !important; flex-direction: column !important;
      }}
      .leaflet-control-layers-expanded .layers-close-bar {{ display: flex !important; }}
      .leaflet-control-layers-expanded .leaflet-control-layers-list {{
        height: auto !important; max-height: calc(100dvh - 96px) !important;
        overflow-y: auto !important; padding-right: 4px !important;
      }}
      .leaflet-control-layers-list label {{ min-height: 44px; padding: 4px 2px; font-size: 13px; }}
      .leaflet-control-layers-list input {{ width: 20px; height: 20px; }}
      .leaflet-popup-close-button {{ width: 44px !important; height: 44px !important; line-height: 44px !important; font-size: 22px !important; }}
      .leaflet-popup-content {{ margin: 10px 42px 10px 12px !important; font-size: 11.5px; }}
    }}
    @media (max-width: 420px) {{
      th, td {{ padding: 4px 1.5px; }}
      th {{ font-size: 9.5px; }}
      tr.box-row td {{ padding: 4px 1.5px; font-size: 10px; }}
      .tier-btn {{ padding: 6px 2px; }}
      .tier-name {{ font-size: 10.5px; }}
      .tier-coord {{ font-size: 8.6px; }}
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>ARA GUARANÍ (R-7) · MAPA BAYESIANO Y PLAN DE SONAR (1958)</h1>
      <div class="sub">IGRF-14 · NOAA ISD 1958 (70 kn SW) · ERA5 · NOAA GDP ({n_drifters_96} boyas reales) · GMRT v4.3</div>
    </div>
    <div class="sub hdr-right"><span id="hdr-map-label">MAP Consenso:</span> <b id="hdr-map">{stats_c['map_lat']:.4f}°, {stats_c['map_lon']:.4f}°</b> (<span id="hdr-map-depth">{stats_c['map_depth_m']:.0f} m</span>)</div>
  </header>

  <div class="layout">
    <main class="map-wrap">
      <div id="map" role="region" aria-label="Mapa táctico interactivo del ARA Guaraní (1958)"></div>
    </main>

    <aside class="sidebar" aria-label="Panel de métricas, escenarios y cajas prioritarias de sonar">
      <div class="kpi-grid">
        <div class="kpi"><div class="v" id="kpi-depth">{stats_c['map_depth_m']:.0f} m</div><div class="k" id="kpi-depth-label">Profundidad <abbr title="Máximo a posteriori">MAP</abbr> (borde plataforma)</div></div>
        <div class="kpi"><div class="v" id="kpi-lt500">{_fmt_es(100*(stats_c['p_shelf_lt200m']+stats_c['p_upper_200_500m']), 1)}%</div><div class="k">Probabilidad en &lt; 500 m</div></div>
        <div class="kpi"><div class="v" id="kpi-mb90">{_fmt_es(stats_c['mb_mapped_90_pct'], 2)}%</div><div class="k">Zona 90% con multihaz GMRT</div></div>
        <div class="kpi"><div class="v" id="kpi-bnp">{_fmt_es(100*stats_c['bnp161_hpd_level'], 1)}% HPD</div><div class="k" id="kpi-bnp-label">Posición B.N.P. 62/919 (indep.)</div></div>
      </div>

      <h2>Escenario Bayesiano Activo</h2>
      <div class="scen-bar" role="group" aria-label="Selector de escenario bayesiano">
        <button type="button" class="scen-btn active" data-scen="C" aria-pressed="true">Consenso (C)</button>
        <button type="button" class="scen-btn" data-scen="A" aria-pressed="false">Rápido (A)</button>
        <button type="button" class="scen-btn" data-scen="B" aria-pressed="false">Deriva (B)</button>
        <button type="button" class="scen-btn" data-scen="D" aria-pressed="false">+ B.N.P. (D)</button>
      </div>
      <div class="scen-caption" id="scen-caption" aria-live="polite">{scenario_meta['C']['name']} · Área 90% <abbr title="Región de Máxima Densidad Posterior">HPD</abbr>: {scenario_meta['C']['hpd90_km2']}</div>

      <div class="slider-row">
        <label for="heat-opacity">Opacidad calor:</label>
        <input id="heat-opacity" type="range" min="15" max="100" value="85" aria-label="Opacidad del mapa de calor bayesiano" />
        <span id="heat-opacity-val">85%</span>
      </div>

      <div class="view-actions">
        <button type="button" class="view-btn" id="btn-center-map">Centrar en MAP</button>
        <button type="button" class="view-btn" id="btn-fit-corridor">Ver corredor completo</button>
      </div>

      <h2>Cajas Prioritarias (<abbr title="Vehículo submarino autónomo">AUV</abbr> 300 m)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Tier / Centro</th>
              <th><abbr title="Profundidad mínima–máxima en metros">Prof.</abbr></th>
              <th>km²</th>
              <th><abbr title="Probabilidad de Contención">POC</abbr></th>
              <th><abbr title="Probabilidad de Éxito de Detección">POS</abbr></th>
              <th><abbr title="Horas de barrido AUV 300 m">AUV h</abbr></th>
              <th><abbr title="Cobertura multihaz pública GMRT v4.3 (0,0% en las 4 cajas)">MB%</abbr></th>
            </tr>
          </thead>
          <tbody>{''.join(box_rows_html)}</tbody>
        </table>
      </div>
      <div class="note">Toque cualquier fila para enfocar esa caja. MB% refiere a GMRT v4.3; en IBCSO v2, <em>RV Polarstern</em> PS97 cubre 18,3% de Tier 1B y 61,7% de la plataforma 0–200 m tiene sondajes pesqueros Olex.</div>

      <h2>Referencias de Capas</h2>
      <div class="legend-grid">
        <div class="legend-item"><span class="swatch" id="leg-heat" style="background:linear-gradient(90deg,#006961,#e89a2c,#af4230);"></span> Mapa de calor bayesiano (escenario activo)</div>
        <div class="legend-item"><span class="swatch-line" id="leg-hpd"></span> Contornos HPD: 50% (sólido), 80% y 90% (punteado)</div>
        <div class="legend-item"><span class="swatch" style="background:#38dcd1; opacity:0.65;"></span> Cobertura real GMRT multihaz pública ({_fmt_es(gmrt_0_500_pct, 2)}% en 0–500 m)</div>
        <div class="legend-item"><span class="swatch" id="leg-box" style="border:2px solid #ffd166; background:transparent;"></span> Cajas Tier 1A–3 + 49 líneas AUV (240 m)</div>
        <div class="legend-item"><span class="swatch" id="leg-drifter" style="background:#66e4cd;"></span> Boyas satelitales reales NOAA GDP (96 h)</div>
        <div class="legend-dots">
          <span class="legend-dot-item"><span class="swatch-dot" style="background:#ff3b30; border:2px solid #fff;"></span> MAP escenario</span>
          <span class="legend-dot-item"><span class="swatch-dot" style="background:#ffd166; border:2px solid #fff;"></span> 7 mn S Cabo Hall</span>
          <span class="legend-dot-item"><span class="swatch-dot" style="background:#ff8c42; border:2px solid #fff;"></span> Petróleo (8 mn)</span>
          <span class="legend-dot-item"><span class="swatch-dot" style="background:#fff; border:2px solid #ff4d6d;"></span> B.N.P. 62/919</span>
        </div>
      </div>

      <h2>Validación sin Circularidad</h2>
      <p style="margin:4px 0;">El posterior Consenso usa exclusivamente el último contacto radial (7 mn S Cabo Hall), afloramiento de fueloil Bunker C (8 mn SW Cabo Buen Suceso), varamiento de restos en Isla de los Estados (<em>ARA Diaguita</em>, 19/10) y batimetría GMRT. La posición oficial de honores de 1959 (<b>B.N.P. 62/919, Mv. 161° / 6,5 mn</b>) cae de forma independiente dentro del contorno <b>{_fmt_es(100*stats_c['bnp161_hpd_level'], 1)}% HPD</b> (y a {_fmt_es(scen_b_dist_bnp_km, 2)} km del MAP del escenario B de deriva/navegación averiada).</p>
      <div class="note">Toque las cajas, hitos o boyas para abrir metadatos. Use <b>☰ Capas</b> (arriba a la derecha del mapa) para cambiar mapa base o activar boyas reales y multihaz.</div>
    </aside>
  </div>

  <script>const DATA = {json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")};</script>
  <script src="{LEAFLET_JS_URL}" integrity="{LEAFLET_JS_SRI}" crossorigin=""></script>
  <script>
    // Scenario metadata & KPI updates work even offline when Leaflet CDN is unavailable
    let activeScenarioCode = 'C';
    let onScenarioMapSync = null;
    const SCEN_GRADIENTS = {{
      C: 'linear-gradient(90deg,#006961,#e89a2c,#af4230)',
      A: 'linear-gradient(90deg,#102b3d,#2b8cbe,#66e4cd)',
      B: 'linear-gradient(90deg,#2b1630,#c55a11,#ffd166)',
      D: 'linear-gradient(90deg,#240a14,#a61c3c,#ff9b85)'
    }};
    function applyScenarioUI(code) {{
      const meta = DATA.scenarioMeta[code];
      if (!meta) return;
      activeScenarioCode = code;
      document.getElementById('hdr-map-label').textContent = meta.shortLabel;
      document.getElementById('hdr-map').textContent = meta.mapCoord;
      document.getElementById('hdr-map-depth').textContent = meta.depth;
      document.getElementById('kpi-depth').textContent = meta.depth;
      document.getElementById('kpi-depth-label').innerHTML = meta.depthSub.replace('MAP', '<abbr title="Máximo a posteriori">MAP</abbr>');
      document.getElementById('kpi-lt500').textContent = meta.lt500;
      document.getElementById('kpi-mb90').textContent = meta.mb90;
      document.getElementById('kpi-bnp').textContent = meta.bnp_hpd;
      document.getElementById('kpi-bnp-label').textContent = meta.bnpLabel;
      document.getElementById('scen-caption').innerHTML = `${{meta.name}} · Área 90% <abbr title="Región de Máxima Densidad Posterior">HPD</abbr>: ${{meta.hpd90_km2}}`;
      const legHeat = document.getElementById('leg-heat');
      if (legHeat && SCEN_GRADIENTS[code]) legHeat.style.background = SCEN_GRADIENTS[code];
      document.querySelectorAll('.scen-btn').forEach(btn => {{
        const active = btn.dataset.scen === code;
        btn.classList.toggle('active', active);
        btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      }});
      if (onScenarioMapSync) onScenarioMapSync(code, meta);
    }}
    document.querySelectorAll('.scen-btn').forEach(btn => {{
      btn.addEventListener('click', () => applyScenarioUI(btn.dataset.scen));
    }});

    if (typeof L !== 'undefined') {{
      const DEFAULT_CENTER = [-55.05, -65.47];
      const DEFAULT_ZOOM = window.innerWidth < 600 ? 9 : 10;
      const map = L.map('map', {{
        center: DEFAULT_CENTER,
        zoom: DEFAULT_ZOOM,
        minZoom: 6,
        maxZoom: 15,
        preferCanvas: true
      }});
      const mapEl = document.getElementById('map');

      // Explicit z-index panes guarantee opaque basemaps can NEVER paint over heatmaps or multibeam on roundtrips!
      map.createPane('bathyBasePane');
      map.getPane('bathyBasePane').style.zIndex = 250;
      map.getPane('bathyBasePane').style.pointerEvents = 'none';

      map.createPane('heatPane');
      map.getPane('heatPane').style.zIndex = 320;
      map.getPane('heatPane').style.pointerEvents = 'none';

      map.createPane('mbPane');
      map.getPane('mbPane').style.zIndex = 350;
      map.getPane('mbPane').style.pointerEvents = 'none';

      // Base layer 1 (Default): Seamless Mercator-warped GMRT v4.3 dark mosaic + keyless dark-tinted Esri outer ocean
      const darkOuterTiles = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{{z}}/{{y}}/{{x}}',
        {{
          attribution: 'Batimetría GMRT v4.3 · Esri Ocean · NOAA GDP & ISD 1958',
          maxNativeZoom: 10,
          maxZoom: 15,
          className: 'dark-ocean-tiles'
        }}
      );
      const darkMosaicOverlay = L.imageOverlay(DATA.darkMosaic, DATA.mosaicBounds, {{
        pane: 'bathyBasePane',
        interactive: false,
        opacity: 1.0
      }});
      const darkBase = L.layerGroup([darkOuterTiles, darkMosaicOverlay]).addTo(map);

      // Base layer 2 (Alternate): Keyless Esri Ocean (maxNativeZoom=10) + Ocean Reference capped at native z10 so text never blurs at z11..14
      const esriBaseTiles = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{{z}}/{{y}}/{{x}}',
        {{ attribution: 'Tiles &copy; Esri Ocean · GMRT v4.3 · NOAA', maxNativeZoom: 10, maxZoom: 15 }}
      );
      const esriRefTiles = L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}',
        {{ maxNativeZoom: 10, maxZoom: 10, opacity: 0.85 }}
      );
      const esriOcean = L.layerGroup([esriBaseTiles, esriRefTiles]);

      // Heatmaps & per-scenario HPD contours inside dedicated heatPane
      let currentOpacity = 0.85;
      let isLightBase = false;

      const heatLayers = {{
        C: L.imageOverlay(DATA.heat.C, DATA.postBounds, {{ pane: 'heatPane', interactive: false, opacity: currentOpacity }}),
        A: L.imageOverlay(DATA.heat.A, DATA.postBounds, {{ pane: 'heatPane', interactive: false, opacity: currentOpacity }}),
        B: L.imageOverlay(DATA.heat.B, DATA.postBounds, {{ pane: 'heatPane', interactive: false, opacity: currentOpacity }}),
        D: L.imageOverlay(DATA.heat.D, DATA.postBounds, {{ pane: 'heatPane', interactive: false, opacity: currentOpacity }})
      }};
      const activeHeatGroup = L.layerGroup([heatLayers.C]).addTo(map);

      function hpdStyle(f) {{
        const lv = f.properties.hpd_level;
        if (isLightBase) {{
          return {{
            color: lv <= 0.51 ? '#8b1e00' : (lv <= 0.81 ? '#b84a00' : '#102a3d'),
            weight: lv <= 0.51 ? 2.4 : 1.5,
            dashArray: lv <= 0.51 ? null : '5 4',
            opacity: 0.95
          }};
        }}
        return {{
          color: lv <= 0.51 ? '#ffeb99' : (lv <= 0.81 ? '#ffa374' : '#ffffff'),
          weight: lv <= 0.51 ? 2.2 : 1.3,
          dashArray: lv <= 0.51 ? null : '5 4',
          opacity: 0.9
        }};
      }}

      const hpdLayers = {{}};
      ['C', 'A', 'B', 'D'].forEach(k => {{
        hpdLayers[k] = L.geoJSON(DATA.hpd[k], {{ interactive: false, style: hpdStyle }});
      }});
      const activeHpdGroup = L.layerGroup([hpdLayers.C]).addTo(map);

      const mbLayer = L.imageOverlay(DATA.mbMask, DATA.bathyBounds, {{ pane: 'mbPane', interactive: false, opacity: 0.80 }}).addTo(map);

      function isobathStyle(f) {{
        const el = f.properties.elevation_m;
        if (isLightBase) {{
          return {{
            color: el === 0 ? '#3b3224' : (el === -200 ? '#006a6a' : '#2a5875'),
            weight: el === 0 ? 1.8 : (el === -200 ? 1.5 : 0.8),
            opacity: el === 0 ? 0.9 : 0.65
          }};
        }}
        return {{
          color: el === 0 ? '#d9cbb3' : (el === -200 ? '#66e4cd' : '#4a7a96'),
          weight: el === 0 ? 1.5 : (el === -200 ? 1.35 : 0.8),
          opacity: el === 0 ? 0.88 : 0.60
        }};
      }}
      const isobathLayer = L.geoJSON(DATA.isobaths, {{ interactive: false, style: isobathStyle }}).addTo(map);

      // Non-interactive AUV tracklines added BEFORE priority boxes so 100% of clicks inside boxes open popups
      function trackStyle() {{
        return {{
          color: isLightBase ? '#5c3b00' : '#fff3b0',
          weight: 0.9,
          opacity: isLightBase ? 0.65 : 0.58
        }};
      }}
      const trackLayer = L.geoJSON(DATA.tracks, {{ interactive: false, style: trackStyle }}).addTo(map);

      const darkBoxColors = {{ 'Tier 1A': '#ffd166', 'Tier 1B': '#ff9f1c', 'Tier 2': '#66e4cd', 'Tier 3': '#8ecae6' }};
      const lightBoxColors = {{ 'Tier 1A': '#b35900', 'Tier 1B': '#9e2a2b', 'Tier 2': '#006d77', 'Tier 3': '#1d4e89' }};
      const boxLayersByTier = {{}};
      const fmtEs = (n, d) => Number(n).toFixed(d).replace('.', ',');
      const popupOpts = () => {{
        const isMob = window.innerWidth <= 900;
        return {{
          maxWidth: isMob ? Math.min(248, Math.max(170, window.innerWidth - 102)) : 285,
          autoPanPaddingTopLeft: isMob ? L.point(12, 68) : L.point(64, 68),
          autoPanPaddingBottomRight: L.point(12, 16)
        }};
      }};

      function boxStyle(f) {{
        const palette = isLightBase ? lightBoxColors : darkBoxColors;
        return {{
          color: palette[f.properties.tier] || '#ffffff',
          weight: f.properties.tier.startsWith('Tier 1') ? 2.6 : 1.9,
          fillOpacity: isLightBase ? 0.14 : 0.08
        }};
      }}

      const boxLayer = L.geoJSON(DATA.boxes, {{
        style: boxStyle,
        onEachFeature: (f, l) => {{
          const p = f.properties;
          boxLayersByTier[p.tier] = l;
          l.bindPopup(
            `<b>${{p.tier}}: ${{p.name_es || p.name}}</b><br>` +
            `Profundidad: ${{p.depth_min_m.toFixed(0)}}–${{p.depth_max_m.toFixed(0)}} m (med ${{p.depth_median_m.toFixed(0)}} m)<br>` +
            `Área oceánica: ${{fmtEs(p.ocean_area_km2, 1)}} km² · Pendiente med: ${{fmtEs(p.slope_median_deg, 1)}}°<br>` +
            `<b>POC:</b> ${{fmtEs(100*p.poc, 1)}}% · <b>POD:</b> ${{fmtEs(100*p.mean_pod, 1)}}% · <b>POS:</b> ${{fmtEs(100*p.pos, 1)}}%<br>` +
            `AUV (300 m): ${{fmtEs(p.auv_survey_hours, 1)}} h (${{p.trackline_km.toFixed(0)}} km) · MB GMRT: ${{fmtEs(p.multibeam_mapped_pct, 1)}}%`,
            popupOpts()
          );
        }}
      }}).addTo(map);

      function drifterStyle(f) {{
        return {{
          color: f.properties.near_isla_estados ? (isLightBase ? '#006d77' : '#66e4cd') : (isLightBase ? '#1d4e89' : '#5885af'),
          weight: 1.5,
          opacity: isLightBase ? 0.85 : 0.72
        }};
      }}
      const drifterLayer = L.geoJSON(DATA.drifters, {{
        style: drifterStyle,
        onEachFeature: (f, l) => l.bindPopup(
          `<b>Boya NOAA GDP #${{f.properties.drifter_id}}</b><br>` +
          `Deriva 96 h: ${{fmtEs(f.properties.disp_nm, 1)}} mn · rumbo ${{fmtEs(f.properties.bearing_deg, 1)}}°<br>` +
          `Cerca de Isla de los Estados (&lt;35 km): ${{f.properties.near_isla_estados ? 'Sí' : 'No'}}`,
          popupOpts()
        )
      }});

      const fixLayer = L.layerGroup().addTo(map);
      const fixStyle = {{
        radio_position: {{ color: '#fff', fillColor: '#ffd166', radius: 5.5 }},
        oil_slick: {{ color: '#fff', fillColor: '#ff8c42', radius: 5.5 }},
        official_memorial: {{ color: '#ff4d6d', fillColor: '#ffffff', radius: 6.5 }}
      }};
      const fixMarkers = [];
      DATA.fixes.forEach(pt => {{
        const isMag = pt.convention === '1958_magnetic';
        const st = isMag
          ? {{ color: '#ffd166', fillColor: '#071926', radius: 5, dashArray: '3 2', fillOpacity: 0.72 }}
          : {{ ...(fixStyle[pt.type] || {{ color: '#fff', fillColor: '#66e4cd', radius: 5 }}), fillOpacity: 0.94 }};
        const m = L.circleMarker([pt.lat, pt.lon], {{ ...st, weight: 2 }})
          .bindPopup(`<b>${{pt.label}}</b><br><span style="font-variant-numeric:tabular-nums;">${{pt.lat.toFixed(5)}}°, ${{pt.lon.toFixed(5)}}°</span>`, popupOpts())
          .addTo(fixLayer);
        fixMarkers.push({{ marker: m, baseRadius: st.radius }});
      }});

      // Dedicated active-scenario MAP marker that tracks Scenario C/A/B/D peak dynamically!
      const initMeta = DATA.scenarioMeta.C;
      const activeMapMarker = L.circleMarker([initMeta.mapLat, initMeta.mapLon], {{
        color: '#fff', fillColor: '#ff3b30', radius: 6.8, weight: 2.2, fillOpacity: 0.96
      }})
        .bindPopup(`<b>MAP ${{initMeta.name}} (${{initMeta.depth}})</b><br><span style="font-variant-numeric:tabular-nums;">${{initMeta.mapLat.toFixed(5)}}°, ${{initMeta.mapLon.toFixed(5)}}°</span>`, popupOpts())
        .addTo(fixLayer);

      // Scale clustered markers slightly larger when zoomed in (>=11) for crisp separation
      map.on('zoomend', () => {{
        const z = map.getZoom();
        const boost = z >= 11 ? 1.5 : 0.0;
        fixMarkers.forEach(item => item.marker.setRadius(item.baseRadius + boost));
        activeMapMarker.setRadius(6.8 + boost);
      }});

      // Non-overlapping, zoom-gated Spanish geographic labels
      const lmLayer = L.layerGroup().addTo(map);
      const zoomGatedLabels = [];
      DATA.landmarks.forEach(lm => {{
        L.circleMarker([lm.lat, lm.lon], {{
          color: '#c9d2cc', fillColor: '#0a2233', radius: 3.2, weight: 1.2, fillOpacity: 0.9, interactive: !lm.permanent
        }})
          .bindTooltip(lm.name, {{ direction: 'top', opacity: 0.9 }})
          .addTo(lmLayer);
        if (lm.permanent) {{
          const lbl = L.marker([lm.lat, lm.lon], {{
            interactive: false,
            keyboard: false,
            icon: L.divIcon({{
              className: 'geo-label',
              html: lm.name,
              iconSize: null,
              iconAnchor: lm.anchor
            }})
          }});
          zoomGatedLabels.push({{ marker: lbl, minZoom: lm.minZoom }});
        }}
      }});
      function syncZoomLabels() {{
        const z = map.getZoom();
        zoomGatedLabels.forEach(item => {{
          const want = z >= item.minZoom;
          const has = lmLayer.hasLayer(item.marker);
          if (want && !has) item.marker.addTo(lmLayer);
          if (!want && has) lmLayer.removeLayer(item.marker);
        }});
      }}
      syncZoomLabels();
      map.on('zoomend', syncZoomLabels);

      // Collapsed dark layers control with explicit mobile close bar so ALL 11 layers are visible on 390x664!
      const layersCtrl = L.control.layers(
        {{
          'Carta Naval Oscura (GMRT v4.3)': darkBase,
          'Océano (Esri)': esriOcean
        }},
        {{
          'Mapa de Calor (Escenario activo)': activeHeatGroup,
          'Contornos HPD (50/80/90%)': activeHpdGroup,
          'Cobertura Multihaz GMRT': mbLayer,
          'Cajas Prioritarias de Sonar': boxLayer,
          'Líneas de Barrido Tier 1': trackLayer,
          'Isobatas GMRT': isobathLayer,
          'Puntos Históricos & MAP': fixLayer,
          'Boyas Reales NOAA GDP (96 h)': drifterLayer,
          'Hitos y Etiquetas Geográficas': lmLayer
        }},
        {{ collapsed: true }}
      ).addTo(map);

      // Inject mobile drawer close bar OUTSIDE scrollable .leaflet-control-layers-list so it stays sticky!
      const layersForm = layersCtrl._container.querySelector('.leaflet-control-layers-list');
      if (layersForm) {{
        const closeBar = document.createElement('div');
        closeBar.className = 'layers-close-bar';
        closeBar.innerHTML = '<span>Capas del Mapa</span><button type="button" class="layers-close-btn" aria-label="Cerrar panel de capas">Cerrar ✕</button>';
        layersCtrl._container.insertBefore(closeBar, layersForm);
        closeBar.querySelector('.layers-close-btn').addEventListener('click', (ev) => {{
          ev.stopPropagation();
          layersCtrl.collapse();
        }});
      }}
      // Keep mobile layers drawer stacking context strictly above .leaflet-bottom attribution bar
      const origExpand = layersCtrl.expand.bind(layersCtrl);
      const origCollapse = layersCtrl.collapse.bind(layersCtrl);
      layersCtrl.expand = function() {{
        const res = origExpand();
        if (this._container && this._container.parentElement) this._container.parentElement.style.zIndex = '1300';
        return res;
      }};
      layersCtrl.collapse = function() {{
        const res = origCollapse();
        if (this._container && this._container.parentElement) this._container.parentElement.style.zIndex = '';
        return res;
      }};

      // Localize Leaflet built-in English control labels to Spanish
      const zIn = mapEl.querySelector('.leaflet-control-zoom-in');
      const zOut = mapEl.querySelector('.leaflet-control-zoom-out');
      const lTog = layersCtrl._container.querySelector('.leaflet-control-layers-toggle');
      if (zIn) {{ zIn.setAttribute('aria-label', 'Acercar mapa'); zIn.setAttribute('title', 'Acercar'); }}
      if (zOut) {{ zOut.setAttribute('aria-label', 'Alejar mapa'); zOut.setAttribute('title', 'Alejar'); }}
      if (lTog) {{ lTog.setAttribute('aria-label', 'Abrir capas del mapa'); lTog.setAttribute('title', 'Capas del mapa'); }}

      // Auto-collapse layers panel on map tap/popupopen + dynamically keep popup maxWidth fresh after resize
      map.on('click', () => {{
        if (layersCtrl._container && layersCtrl._container.classList.contains('leaflet-control-layers-expanded')) {{
          layersCtrl.collapse();
        }}
      }});
      map.on('popupopen', (e) => {{
        if (layersCtrl._container && layersCtrl._container.classList.contains('leaflet-control-layers-expanded')) {{
          layersCtrl.collapse();
        }}
        if (e.popup) {{
          const opts = popupOpts();
          e.popup.options.maxWidth = opts.maxWidth;
          e.popup.options.autoPanPaddingTopLeft = opts.autoPanPaddingTopLeft;
          e.popup.options.autoPanPaddingBottomRight = opts.autoPanPaddingBottomRight;
          e.popup.update();
        }}
      }});

      // Restyle ALL vector overlays + sidebar legend swatches when switching Dark vs Light Esri basemap
      map.on('baselayerchange', (e) => {{
        isLightBase = (e.name === 'Océano (Esri)');
        mapEl.classList.toggle('light-basemap', isLightBase);
        Object.values(hpdLayers).forEach(l => l.setStyle(hpdStyle));
        isobathLayer.setStyle(isobathStyle);
        boxLayer.setStyle(boxStyle);
        trackLayer.setStyle(trackStyle);
        drifterLayer.setStyle(drifterStyle);
        const legHpd = document.getElementById('leg-hpd');
        const legBox = document.getElementById('leg-box');
        const legDr = document.getElementById('leg-drifter');
        if (legHpd) legHpd.style.borderTopColor = isLightBase ? '#8b1e00' : '#ffeb99';
        if (legBox) legBox.style.borderColor = isLightBase ? '#b35900' : '#ffd166';
        if (legDr) legDr.style.background = isLightBase ? '#006d77' : '#66e4cd';
      }});

      // Sync map heatmap, HPD contours, and active red MAP marker whenever Scenario changes
      onScenarioMapSync = (code, meta) => {{
        if (!heatLayers[code]) return;
        activeHeatGroup.clearLayers();
        heatLayers[code].setOpacity(currentOpacity);
        activeHeatGroup.addLayer(heatLayers[code]);

        activeHpdGroup.clearLayers();
        activeHpdGroup.addLayer(hpdLayers[code]);

        activeMapMarker.setLatLng([meta.mapLat, meta.mapLon]);
        activeMapMarker.setPopupContent(
          `<b>MAP ${{meta.name}} (${{meta.depth}})</b><br><span style="font-variant-numeric:tabular-nums;">${{meta.mapLat.toFixed(5)}}°, ${{meta.mapLon.toFixed(5)}}°</span>`
        );
      }};

      // Opacity slider
      const opSlider = document.getElementById('heat-opacity');
      const opVal = document.getElementById('heat-opacity-val');
      opSlider.addEventListener('input', () => {{
        currentOpacity = Number(opSlider.value) / 100.0;
        opVal.textContent = `${{opSlider.value}}%`;
        Object.values(heatLayers).forEach(l => l.setOpacity(currentOpacity));
      }});

      // Reset / Corridor view buttons (Centrar en MAP tracks the ACTIVE scenario's MAP!)
      document.getElementById('btn-center-map').addEventListener('click', () => {{
        const meta = DATA.scenarioMeta[activeScenarioCode] || DATA.scenarioMeta.C;
        map.setView([meta.mapLat, meta.mapLon], DEFAULT_ZOOM, {{ animate: true }});
      }});
      document.getElementById('btn-fit-corridor').addEventListener('click', () => {{
        map.fitBounds(DATA.mosaicBounds, {{ padding: [18, 18] }});
      }});

      // Clickable priority-box rows/buttons -> ensure boxLayer is visible, fit with balanced mobile padding, then openPopup!
      function focusTier(tier) {{
        const layer = boxLayersByTier[tier];
        if (!layer) return;
        if (!map.hasLayer(boxLayer)) {{
          boxLayer.addTo(map);
        }}
        const isMob = window.innerWidth <= 900;
        if (isMob) {{
          mapEl.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
        }}
        const openAfterMove = () => layer.openPopup();
        map.once('moveend', openAfterMove);
        map.fitBounds(layer.getBounds(), {{
          paddingTopLeft: isMob ? [16, 155] : [48, 48],
          paddingBottomRight: isMob ? [16, 20] : [48, 48],
          maxZoom: 12,
          animate: false
        }});
        setTimeout(() => {{
          map.off('moveend', openAfterMove);
          if (!layer.isPopupOpen()) layer.openPopup();
        }}, 60);
      }}
      document.querySelectorAll('.tier-btn').forEach(btn => {{
        btn.addEventListener('click', (ev) => {{
          ev.stopPropagation();
          focusTier(btn.dataset.tier);
        }});
      }});
      document.querySelectorAll('tr.box-row').forEach(row => {{
        row.addEventListener('click', () => focusTier(row.dataset.tier));
      }});
    }} else {{
      // Disable map-only controls cleanly while keeping Scenario KPI switcher functional offline!
      document.body.classList.add('offline-mode');
      const mapElOff = document.getElementById('map');
      mapElOff.classList.add('offline-mode');
      ['heat-opacity', 'btn-center-map', 'btn-fit-corridor'].forEach(id => {{
        const el = document.getElementById(id);
        if (el) el.disabled = true;
      }});
      document.querySelectorAll('.tier-btn').forEach(btn => {{ btn.disabled = true; }});
      mapElOff.innerHTML =
        '<div style="padding:24px;color:#d6e4ea;max-width:560px;">' +
        '<h2 style="margin-top:0;color:#66e4cd;">Modo sin conexión</h2>' +
        '<p>El CDN de Leaflet no está disponible en este momento. Los botones de Escenario siguen actualizando las métricas en el panel de datos, y puede abrir las 6 láminas estáticas de alta resolución:</p>' +
        '<ul style="line-height:1.7;">' +
        '<li><a style="color:#ffd166;" href="../figures/01-geodesy-convergences.png">01 · Geodesia y declinación IGRF-14 (1958)</a></li>' +
        '<li><a style="color:#ffd166;" href="../figures/02-october-1958-storm.png">02 · Temporal instrumental 1958 y marea de sicigia</a></li>' +
        '<li><a style="color:#ffd166;" href="../figures/03-currents-drifters-oil.png">03 · Corrientes NOAA GDP, 34 boyas reales y Bunker C</a></li>' +
        '<li><a style="color:#ffd166;" href="../figures/04-bayesian-wreck-map.png">04 · Mapa bayesiano multi-escenario</a></li>' +
        '<li><a style="color:#ffd166;" href="../figures/05-bathymetry-sonar-plan.png">05 · Auditoría GMRT/IBCSO y cajas Tier 1A–3</a></li>' +
        '<li><a style="color:#ffd166;" href="../figures/06-sensitivity-search-curve.png">06 · Curva Koopman–Stone y 10 ablaciones</a></li>' +
        '</ul></div>';
    }}
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
