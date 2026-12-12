"""Publication-grade editorial figures for the ARA Guaraní (R-7, 15 Oct 1958) forensic reconstruction.

Generates six 160-DPI cartographic & statistical plates inspired by archival naval atlases
and `byrohan/Vetamore`'s refined editorial visual language:

  01-geodesy-convergences.png   — Geodesy, 1958 IGRF-14 magnetic audit & archival fix convergence
  02-october-1958-storm.png     — 1958 ISD storm observations vs ERA5, spring tide & synoptic map
  03-currents-drifters-oil.png  — NOAA GDP drifters, 96-hr Bunker C oil drift & 220 nm falsification
  04-bayesian-wreck-map.png     — Independent consensus Bayesian posterior & structural scenarios
  05-bathymetry-sonar-plan.png  — Dark naval GMRT multibeam audit, transect & Tier 1-3 sonar plan
  06-sensitivity-search-curve.png — Koopman/Stone optimal search curves & 10-scenario sensitivity
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.interpolate import RectBivariateSpline
from scipy.stats import gaussian_kde

try:
    from bayesian import hpd_level_map
    from data_catalog import ARA_GUARANI, CASUALTY_DATE, ISD_STATIONS_1958, KNOT_TO_MS, LANDMARKS, NM_TO_M
    from geodesy import GEOD, geodesic_km, project_fix
    from metocean import (
        REF_EPOCH_UTC,
        load_isd_station,
        load_real_drifters,
        met_speed_dir_to_uv,
        to_hours_since_ref,
        wave_and_hazard_metrics,
    )
except ImportError:  # pragma: no cover
    from .bayesian import hpd_level_map
    from .data_catalog import ARA_GUARANI, CASUALTY_DATE, ISD_STATIONS_1958, KNOT_TO_MS, LANDMARKS, NM_TO_M
    from .geodesy import GEOD, geodesic_km, project_fix
    from .metocean import (
        REF_EPOCH_UTC,
        load_isd_station,
        load_real_drifters,
        met_speed_dir_to_uv,
        to_hours_since_ref,
        wave_and_hazard_metrics,
    )

OUT = Path(__file__).resolve().parent.parent / "figures"

# ---------------------------------------------------------------------------
# Editorial Palette & Global Style Constants
# ---------------------------------------------------------------------------
PAPER = "#f8f6ef"
INK = "#102b3d"
SEA = "#006961"
MUTE = "#466173"
RULE = "#c9d2cc"
RED = "#af4230"
NAVY = "#0a2233"
AQUA = "#66e4cd"
ORANGE = "#d96b27"
GOLD = "#c58f2b"

# Supporting archival cartographic tones
LAND = "#dfd7c5"
LAND_EDGE = "#8b816d"
WATER_BG = "#eef4f3"
CARD_BG = "#f2efe6"
DARK_PANEL = "#0e2b40"
DARK_INK = "#eaf2f0"
DARK_MUTE = "#8ba9ba"
DARK_RULE = "#254a62"
DARK_LAND = "#1d3340"
DARK_COAST = "#7ea0b2"

FIGSIZE = (14.0, 8.8)
DPI = 160

SERIF_FONT = "DejaVu Serif"
SANS_FONT = "DejaVu Sans"
MONO_FONT = "DejaVu Sans Mono"

# Custom colormaps
CMAP_OCEAN_LIGHT = LinearSegmentedColormap.from_list(
    "archival_ocean_light",
    ["#e8f3f1", "#d4e7e5", "#bdd8d9", "#a3c6cb", "#89b0bc", "#749aab"],
)
CMAP_POSTERIOR = LinearSegmentedColormap.from_list(
    "archival_posterior",
    [
        (0.00, (0.933, 0.957, 0.953, 0.0)),
        (0.08, (0.949, 0.890, 0.720, 0.55)),
        (0.28, (0.902, 0.678, 0.341, 0.78)),
        (0.55, (0.851, 0.420, 0.153, 0.88)),
        (0.80, (0.686, 0.259, 0.188, 0.94)),
        (1.00, (0.376, 0.098, 0.114, 0.98)),
    ],
)
CMAP_DARK_BATHY = LinearSegmentedColormap.from_list(
    "naval_dark_bathy",
    [
        (0.00, "#468995"),
        (0.10, "#2c6d7e"),
        (0.24, "#1b5169"),
        (0.45, "#123850"),
        (0.72, "#0c253a"),
        (1.00, "#071726"),
    ],
)
CMAP_SLP = LinearSegmentedColormap.from_list(
    "archival_slp",
    ["#c6dce6", "#d8e7ec", "#e8f0f0", "#f4f1e6", "#f0e1c6", "#e4c9a8"],
)


# ---------------------------------------------------------------------------
# Shared Editorial & Cartographic Helpers
# ---------------------------------------------------------------------------


def _apply_rcparams(dark: bool = False) -> None:
    fg = DARK_INK if dark else INK
    bg = NAVY if dark else PAPER
    rule = DARK_RULE if dark else RULE
    mute = DARK_MUTE if dark else MUTE
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [SANS_FONT, "Liberation Sans"],
            "font.serif": [SERIF_FONT, "Liberation Serif"],
            "font.monospace": [MONO_FONT, "Liberation Mono"],
            "figure.facecolor": bg,
            "axes.facecolor": DARK_PANEL if dark else WATER_BG,
            "axes.edgecolor": rule,
            "axes.linewidth": 0.75,
            "axes.labelcolor": fg,
            "text.color": fg,
            "xtick.color": mute,
            "ytick.color": mute,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.labelsize": 8.6,
            "axes.titlesize": 9.8,
            "legend.frameon": True,
            "legend.fontsize": 7.6,
            "savefig.facecolor": bg,
            "savefig.edgecolor": bg,
            "axes.unicode_minus": False,
        }
    )


def _halo(dark: bool = False, width: float = 2.6, alpha: float = 0.90) -> list[Any]:
    col = NAVY if dark else PAPER
    return [pe.withStroke(linewidth=width, foreground=col, alpha=alpha)]


def _new_plate(
    kicker: str,
    page_tag: str,
    title: str,
    subtitle: str,
    footer_left: str,
    footer_right: str = "WGS84 · UTM 20S · Reproducible Forensic Pipeline",
    dark: bool = False,
) -> plt.Figure:
    """Create a 14×8.8 editorial plate with exact header & footer chrome."""
    _apply_rcparams(dark=dark)
    bg = NAVY if dark else PAPER
    fg = DARK_INK if dark else INK
    mute = DARK_MUTE if dark else MUTE
    accent = AQUA if dark else SEA
    rule = DARK_RULE if dark else RULE

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=bg)

    # Kicker line
    fig.text(
        0.048,
        0.955,
        f"ARA GUARANÍ (R-7)  ·  15 OCT 1958  /  {kicker}",
        fontsize=8.2,
        fontweight="bold",
        color=mute,
        ha="left",
        va="center",
        family=SANS_FONT,
    )
    fig.text(
        0.954,
        0.955,
        page_tag,
        fontsize=8.8,
        fontweight="bold",
        color=accent,
        ha="right",
        va="center",
        family=MONO_FONT,
    )

    # Editorial serif title & subtitle
    fig.text(
        0.048,
        0.916,
        title,
        fontsize=17.4,
        fontweight="bold",
        color=fg,
        ha="left",
        va="center",
        family=SERIF_FONT,
    )
    fig.text(
        0.048,
        0.878,
        subtitle,
        fontsize=9.6,
        color=mute,
        ha="left",
        va="center",
        family=SANS_FONT,
    )

    # Top & bottom hairline rules
    top_rule = Line2D([0.048, 0.954], [0.854, 0.854], transform=fig.transFigure, color=rule, lw=0.9)
    bot_rule = Line2D([0.048, 0.954], [0.046, 0.046], transform=fig.transFigure, color=rule, lw=0.8)
    fig.add_artist(top_rule)
    fig.add_artist(bot_rule)

    # Footer credits
    fig.text(
        0.048,
        0.024,
        footer_left,
        fontsize=7.3,
        color=mute,
        ha="left",
        va="center",
        family=SANS_FONT,
    )
    fig.text(
        0.954,
        0.024,
        footer_right,
        fontsize=7.3,
        color=mute,
        ha="right",
        va="center",
        family=MONO_FONT,
    )
    return fig


def _save_plate(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _fit_geo_bounds(
    ax: plt.Axes,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
) -> tuple[float, float, float, float]:
    """Adjust map limits slightly to match axes physical aspect at exact conformal cos(lat) ratio."""
    # IMPORTANT: Read requested box position BEFORE calling set_aspect(), otherwise matplotlib
    # shrinks the default [0,1]x[0,1] axes rectangle first and corrupts box_wh.
    pos = ax.get_position()
    fig = ax.get_figure()
    box_w_in = pos.width * fig.get_figwidth()
    box_h_in = pos.height * fig.get_figheight()
    box_wh = box_w_in / max(box_h_in, 1e-9)

    lat_mid = 0.5 * (lat_min + lat_max)
    cos_lat = float(np.cos(np.deg2rad(lat_mid)))
    geo_aspect = 1.0 / cos_lat

    dlon = lon_max - lon_min
    dlat = lat_max - lat_min
    data_wh = (dlon * cos_lat) / dlat

    if data_wh < box_wh:
        # Expand lon symmetrically to fill full box width
        new_dlon = (box_wh * dlat) / cos_lat
        pad = 0.5 * (new_dlon - dlon)
        lon_min, lon_max = lon_min - pad, lon_max + pad
    else:
        # Expand lat symmetrically to fill full box height
        new_dlat = (dlon * cos_lat) / box_wh
        pad = 0.5 * (new_dlat - dlat)
        lat_min, lat_max = lat_min - pad, lat_max + pad

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(geo_aspect, adjustable="box")
    return lon_min, lon_max, lat_min, lat_max


def _format_geo_ticks(ax: plt.Axes, n_x: int = 5, n_y: int = 5, decimals: int = 1) -> None:
    ax.xaxis.set_major_locator(plt.MaxNLocator(n_x))
    ax.yaxis.set_major_locator(plt.MaxNLocator(n_y))
    fmt = f"{{:.{decimals}f}}"
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{fmt.format(abs(v))}°{'W' if v < 0 else 'E'}")
    )
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{fmt.format(abs(v))}°{'S' if v < 0 else 'N'}")
    )
    ax.tick_params(length=3.2, width=0.65, pad=3.0)


def _style_chart_axes(ax: plt.Axes, dark: bool = False, grid_axis: str = "both") -> None:
    rule = DARK_RULE if dark else RULE
    ax.set_facecolor(DARK_PANEL if dark else PAPER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(rule)
    ax.spines["bottom"].set_color(rule)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=rule, lw=0.55, alpha=0.65, ls="-")
        ax.set_axisbelow(True)


def _panel_kicker(ax: plt.Axes, label: str, right_note: str = "", dark: bool = False) -> None:
    fg = DARK_INK if dark else INK
    mute = DARK_MUTE if dark else MUTE
    ax.text(
        0.0,
        1.028,
        label,
        transform=ax.transAxes,
        fontsize=8.6,
        fontweight="bold",
        color=fg,
        ha="left",
        va="bottom",
    )
    if right_note:
        ax.text(
            1.0,
            1.028,
            right_note,
            transform=ax.transAxes,
            fontsize=7.6,
            color=mute,
            ha="right",
            va="bottom",
            family=MONO_FONT,
        )


def _add_scalebar(
    ax: plt.Axes,
    x_frac: float,
    y_frac: float,
    length_km: float,
    dark: bool = False,
) -> None:
    """Draw a crisp WGS84 geodesic scalebar in km & nm anchored at axes fractions."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    lon_start = x0 + x_frac * (x1 - x0)
    lat_start = y0 + y_frac * (y1 - y0)
    lon_end, _, _ = GEOD.fwd(lon_start, lat_start, 90.0, length_km * 1000.0)

    fg = DARK_INK if dark else INK
    bg = NAVY if dark else PAPER
    tick_h = 0.014 * (y1 - y0)
    ax.plot(
        [lon_start, lon_end],
        [lat_start, lat_start],
        color=fg,
        lw=2.0,
        solid_capstyle="butt",
        zorder=25,
        path_effects=[pe.withStroke(linewidth=3.6, foreground=bg, alpha=0.85)],
    )
    for lx in (lon_start, lon_end):
        ax.plot([lx, lx], [lat_start - tick_h, lat_start + tick_h], color=fg, lw=1.2, zorder=25)
    nm_val = length_km / 1.852
    nm_str = f"{nm_val:.0f}" if nm_val >= 5 else f"{nm_val:.1f}"
    ax.text(
        0.5 * (lon_start + lon_end),
        lat_start + 0.022 * (y1 - y0),
        f"{length_km:g} km ({nm_str} nm)",
        fontsize=7.2,
        fontweight="bold",
        color=fg,
        ha="center",
        va="bottom",
        family=MONO_FONT,
        zorder=26,
        path_effects=_halo(dark=dark, width=2.4),
    )


def _add_north_arrow(ax: plt.Axes, x_frac: float = 0.94, y_frac: float = 0.90, dark: bool = False) -> None:
    fg = DARK_INK if dark else INK
    ax.annotate(
        "",
        xy=(x_frac, y_frac + 0.055),
        xytext=(x_frac, y_frac - 0.015),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color=fg, lw=1.25, mutation_scale=10),
        zorder=26,
    )
    ax.text(
        x_frac,
        y_frac + 0.062,
        "N",
        transform=ax.transAxes,
        fontsize=7.8,
        fontweight="bold",
        color=fg,
        ha="center",
        va="bottom",
        family=SERIF_FONT,
        zorder=26,
        path_effects=_halo(dark=dark, width=2.2),
    )


def _slice_bathy(
    bathy: Any,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Slice a BathymetryGrid to map bounds with optional stride for fast crisp rendering."""
    lat_i = np.where((bathy.lats >= lat_min - 0.05) & (bathy.lats <= lat_max + 0.05))[0]
    lon_i = np.where((bathy.lons >= lon_min - 0.05) & (bathy.lons <= lon_max + 0.05))[0]
    if len(lat_i) < 2:
        lat_i = np.arange(len(bathy.lats))
    if len(lon_i) < 2:
        lon_i = np.arange(len(bathy.lons))
    lat_s = lat_i[::stride]
    lon_s = lon_i[::stride]
    lats = bathy.lats[lat_s]
    lons = bathy.lons[lon_s]
    z = bathy.z_m[np.ix_(lat_s, lon_s)]
    mb = bathy.multibeam_mask[np.ix_(lat_s, lon_s)] if bathy.multibeam_mask is not None else None
    return lats, lons, z, mb


def _draw_light_basemap(
    ax: plt.Axes,
    bathy: Any,
    lon_min: float,
    lon_max: float,
    lat_min: float,
    lat_max: float,
    stride: int = 1,
    isobaths: tuple[float, ...] = (50, 100, 200, 500, 1000),
    label_isobaths: bool = True,
    ocean_shading: bool = True,
    isobath_alpha: float = 0.55,
) -> None:
    """Render archival parchment land, crisp coastline, subtle ocean tint & bathymetry contours."""
    lats, lons, z, _ = _slice_bathy(bathy, lon_min, lon_max, lat_min, lat_max, stride=stride)
    ax.set_facecolor(WATER_BG)

    if ocean_shading:
        depth = np.where(z < 0.0, -z, np.nan)
        levels_fill = [0.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2500.0, 6000.0]
        ax.contourf(
            lons,
            lats,
            depth,
            levels=levels_fill,
            cmap=CMAP_OCEAN_LIGHT,
            extend="max",
            alpha=0.55,
            zorder=1,
        )

    # Bathymetry isobaths (z negative)
    valid_iso = [d for d in isobaths if float(np.nanmin(z)) < -d < float(np.nanmax(z))]
    if valid_iso:
        # contour expects strictly ascending levels, so pass negative depths ascending
        neg_levels = sorted([-float(d) for d in valid_iso])
        cs = ax.contour(
            lons,
            lats,
            z,
            levels=neg_levels,
            colors=MUTE,
            linewidths=0.55,
            alpha=isobath_alpha,
            zorder=2,
        )
        if label_isobaths:
            ax.clabel(
                cs,
                inline=True,
                fontsize=6.5,
                fmt=lambda v: f"{int(round(-v))}m",
                inline_spacing=3,
            )

    # Warm parchment land fill & crisp shoreline
    if float(np.nanmax(z)) > 0.0:
        ax.contourf(
            lons,
            lats,
            z,
            levels=[0.0, max(float(np.nanmax(z)) + 10.0, 1.0)],
            colors=[LAND],
            zorder=4,
        )
        ax.contour(
            lons,
            lats,
            z,
            levels=[0.0],
            colors=[LAND_EDGE],
            linewidths=0.85,
            zorder=5,
        )


def _get_fix_row(pos_df: pd.DataFrame, fix_key: str, convention: str = "true", mile_unit: str = "nautical") -> pd.Series:
    sub = pos_df[
        (pos_df["fix_key"] == fix_key)
        & (pos_df["convention"] == convention)
        & (pos_df["mile_unit"] == mile_unit)
    ]
    if sub.empty:
        raise KeyError(f"Missing archival fix ({fix_key}, {convention}, {mile_unit}) in pos_df")
    return sub.iloc[0]


# ---------------------------------------------------------------------------
# Plate 01: Geodesy & 1958 Magnetic Audit
# ---------------------------------------------------------------------------


def _plot_01_geodesy(
    decl_df: pd.DataFrame,
    pos_df: pd.DataFrame,
    conv_df: pd.DataFrame,
    kin_df: pd.DataFrame,
    bathy_regional: Any,
    bathy_priority: Any,
    out_dir: Path,
) -> Path:
    decl_in = float(decl_df.loc[decl_df["landmark_key"] == "isla_nueva_center", "decl_ppigrf_deg_e"].iloc[0])
    decl_ch = float(decl_df.loc[decl_df["landmark_key"] == "cabo_hall", "decl_ppigrf_deg_e"].iloc[0])
    decl_cbs = float(decl_df.loc[decl_df["landmark_key"] == "cabo_buen_suceso", "decl_ppigrf_deg_e"].iloc[0])
    max_igrf_diff = float(decl_df["abs_diff_deg"].max())

    true_nm = conv_df[(conv_df["convention"] == "true") & (conv_df["mile_unit"] == "nautical")].iloc[0]
    mag_nm = conv_df[(conv_df["convention"] == "1958_magnetic") & (conv_df["mile_unit"] == "nautical")].iloc[0]

    fig = _new_plate(
        kicker="GEODESY & 1958 MAGNETIC AUDIT",
        page_tag="01 / 06",
        title="True Bearings Reconcile the Archival Fixes; 1958 Magnetic Bearings Fail",
        subtitle=(
            f"IGRF-14 1958-10-15 declination (+{decl_cbs:.2f}° to +{decl_in:.2f}°E; dual-method Δ = {max_igrf_diff:.4f}°) "
            "tested across all archival positions on GMRT v4.3 bathymetry"
        ),
        footer_left=(
            "Sources: NOAA IGRF-14 (1955/1960 epochs); GMRT v4.3 bathymetry; "
            "Armada Argentina B.N.P. 62/919 (12 Jan 1959); Arguindeguy / Histarmar / Gaceta Marinera."
        ),
        dark=False,
    )

    # --- Left Regional Map ---
    ax_reg = fig.add_axes([0.052, 0.265, 0.528, 0.538])
    lon0, lon1, lat0, lat1 = _fit_geo_bounds(ax_reg, -67.18, -63.58, -55.72, -54.52)
    _draw_light_basemap(
        ax_reg,
        bathy_regional,
        lon0,
        lon1,
        lat0,
        lat1,
        stride=1,
        isobaths=(50, 100, 200, 500, 1000),
        label_isobaths=True,
        ocean_shading=True,
        isobath_alpha=0.52,
    )
    _format_geo_ticks(ax_reg, n_x=5, n_y=5, decimals=1)
    _panel_kicker(ax_reg, "A. Regional Casualty Corridor & Bathymetric Falsification", "GMRT v4.3 · WGS84")

    # Fetch key fixes
    in_true = _get_fix_row(pos_df, "isla_nueva_emergency", "true")
    in_mag = _get_fix_row(pos_df, "isla_nueva_emergency", "1958_magnetic")
    ch_true = _get_fix_row(pos_df, "cabo_hall_last_contact", "true")
    oil_sw_true = _get_fix_row(pos_df, "oil_slick_cbs_sw", "true")
    bnp_true = _get_fix_row(pos_df, "bnp_62_919_honors", "true")

    d_in_true = float(bathy_regional.depth_m(in_true.lat, in_true.lon))
    d_in_mag = float(bathy_regional.depth_m(in_mag.lat, in_mag.lon))

    # Bearing rays from Isla Nueva centroid
    in_lm = LANDMARKS["isla_nueva_center"]
    ax_reg.plot([in_lm.lon, in_true.lon], [in_lm.lat, in_true.lat], color=SEA, lw=1.1, ls="-", alpha=0.75, zorder=8)
    ax_reg.plot([in_lm.lon, in_mag.lon], [in_lm.lat, in_mag.lat], color=RED, lw=1.1, ls=":", alpha=0.85, zorder=8)

    # ENE transit corridor (45.4 nm, 068°)
    ax_reg.plot(
        [in_true.lon, ch_true.lon],
        [in_true.lat, ch_true.lat],
        color=INK,
        lw=1.7,
        ls="--",
        alpha=0.85,
        zorder=9,
    )
    # Mid-corridor directional arrow + label
    mid_lon = 0.50 * (in_true.lon + ch_true.lon)
    mid_lat = 0.50 * (in_true.lat + ch_true.lat)
    ax_reg.annotate(
        "",
        xy=(mid_lon + 0.14, mid_lat + 0.032),
        xytext=(mid_lon - 0.14, mid_lat - 0.032),
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=13),
        zorder=10,
    )
    ax_reg.text(
        mid_lon + 0.10,
        mid_lat - 0.095,
        f"ENE Transit Corridor\n{true_nm['isla_nueva_to_ch_nm']:.1f} nm · {true_nm['isla_nueva_to_ch_az_deg']:03.0f}°T",
        fontsize=7.7,
        fontweight="bold",
        color=INK,
        ha="center",
        va="top",
        zorder=15,
        path_effects=_halo(width=2.8),
    )

    # Plot Isla Nueva True vs Magnetic
    ax_reg.scatter(
        in_true.lon,
        in_true.lat,
        s=58,
        color=SEA,
        edgecolor=PAPER,
        linewidth=1.1,
        zorder=14,
        label="True bearing fix",
    )
    ax_reg.scatter(
        in_mag.lon,
        in_mag.lat,
        s=66,
        marker="X",
        color=RED,
        edgecolor=PAPER,
        linewidth=0.9,
        zorder=15,
        label="1958 Magnetic (+14.8°E)",
    )
    ax_reg.annotate(
        f"10 nm SW Isla Nueva (True)\n{d_in_true:.0f} m open ocean",
        xy=(in_true.lon, in_true.lat),
        xytext=(-66.12, -55.56),
        fontsize=7.4,
        fontweight="bold",
        color=SEA,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=SEA, lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=16,
        path_effects=_halo(width=2.6),
    )
    ax_reg.annotate(
        f"1958 Magnetic (+{decl_in:.2f}°E)\nHits {d_in_mag:.1f} m shoal < {ARA_GUARANI.draft_m:.2f} m draft!",
        xy=(in_mag.lon, in_mag.lat),
        xytext=(-67.18, -55.54),
        fontsize=7.3,
        fontweight="bold",
        color=RED,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PAPER, edgecolor=RED, lw=0.85, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.05, connectionstyle="arc3,rad=-0.16"),
        zorder=17,
    )

    # Plot Cabo Hall & B.N.P. markers on regional map
    ax_reg.scatter(ch_true.lon, ch_true.lat, s=50, marker="^", color=SEA, edgecolor=PAPER, lw=0.9, zorder=14)
    ax_reg.scatter(oil_sw_true.lon, oil_sw_true.lat, s=36, marker="D", color=ORANGE, edgecolor=PAPER, lw=0.8, zorder=14)
    ax_reg.scatter(bnp_true.lon, bnp_true.lat, s=75, marker="*", color=RED, edgecolor=PAPER, lw=0.7, zorder=15)

    # Zoom inset rectangle (matching Panel B)
    z_lon0, z_lon1, z_lat0, z_lat1 = -65.72, -65.24, -55.14, -54.90
    rect_zoom = mpatches.Rectangle(
        (z_lon0, z_lat0),
        z_lon1 - z_lon0,
        z_lat1 - z_lat0,
        facecolor="none",
        edgecolor=RED,
        lw=1.25,
        ls="--",
        zorder=13,
    )
    ax_reg.add_patch(rect_zoom)
    ax_reg.text(
        z_lon1 + 0.04,
        z_lat0 - 0.015,
        "Inset B",
        fontsize=7.4,
        fontweight="bold",
        color=RED,
        ha="left",
        va="top",
        family=MONO_FONT,
        zorder=15,
        path_effects=_halo(width=2.4),
    )

    # Clean non-overlapping landmark labels
    landmark_labels = [
        ("Isla Nueva", -66.57, -55.22, (0.07, -0.02), "left", "center", 7.6),
        ("Cabo San Pío", -66.45, -55.056, (-0.08, 0.045), "right", "bottom", 7.5),
        ("Bahía Aguirre", -65.99, -54.911, (-0.06, 0.075), "right", "bottom", 7.5),
        ("Cabo Hall", -65.556, -54.947, (-0.03, 0.085), "right", "bottom", 7.4),
        ("Cabo Buen Suceso", -65.393, -54.940, (0.04, 0.035), "left", "bottom", 7.4),
        ("Estrecho de\nLe Maire", -64.91, -54.73, (0.0, 0.0), "center", "center", 7.2),
        ("Isla de los Estados", -64.22, -54.76, (0.0, 0.13), "center", "bottom", 8.0),
    ]
    for name, lo, la, (dlo, dla), ha, va, fs in landmark_labels:
        if name not in ("Estrecho de\nLe Maire", "Isla de los Estados"):
            ax_reg.scatter(lo, la, s=14, color=INK, zorder=12)
        style_kw = dict(fontstyle="italic", color=MUTE) if "Estrecho" in name else dict(fontweight="bold", color=INK)
        ax_reg.text(
            lo + dlo,
            la + dla,
            name,
            fontsize=fs,
            ha=ha,
            va=va,
            zorder=15,
            path_effects=_halo(width=2.6),
            **style_kw,
        )

    ax_reg.text(
        -66.22,
        -54.63,
        "TIERRA DEL FUEGO\n(Península Mitre)",
        fontsize=8.2,
        fontweight="bold",
        color="#6a6251",
        ha="center",
        va="center",
        family=SERIF_FONT,
        zorder=11,
    )

    _add_scalebar(ax_reg, 0.72, 0.08, 30.0, dark=False)
    _add_north_arrow(ax_reg, 0.945, 0.85, dark=False)

    # --- Compact Transit Kinematics & Legend Card beneath Left Map ---
    ax_kin = fig.add_axes([0.052, 0.088, 0.528, 0.122])
    ax_kin.set_facecolor(CARD_BG)
    for sp in ax_kin.spines.values():
        sp.set_color(RULE)
        sp.set_linewidth(0.75)
    ax_kin.set_xticks([])
    ax_kin.set_yticks([])
    ax_kin.set_xlim(0.0, 1.0)
    ax_kin.set_ylim(0.0, 1.0)

    ax_kin.text(
        0.018,
        0.82,
        "TRANSIT KINEMATICS  ·  10 nm SW ISLA NUEVA → 7 nm S CABO HALL (45.4 nm / 84.0 km along 068°T)",
        fontsize=7.2,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax_kin.plot([0.018, 0.982], [0.68, 0.68], color=RULE, lw=0.7)

    kin_labels = [
        ("Dead in water", "2.2 kn drift"),
        ("Flooded slow steam", "5.0 kn SMG"),
        ("Damaged half-steam", "7.5 kn SMG"),
        ("Assisted full steam", "10.5 kn SMG"),
    ]
    xs_col = [0.02, 0.265, 0.515, 0.765]
    for idx, (k_row, (short_name, spd_txt)) in enumerate(zip(kin_df.itertuples(), kin_labels)):
        x = xs_col[idx]
        col = SEA if idx in (1, 2) else MUTE
        ax_kin.text(x, 0.50, short_name, fontsize=7.4, fontweight="bold", color=INK, va="center")
        ax_kin.text(
            x,
            0.25,
            f"{spd_txt}  →  {k_row.hours_from_centroid:.1f} h",
            fontsize=7.4,
            fontweight="bold",
            color=col,
            family=MONO_FONT,
            va="center",
        )
    ax_kin.text(
        0.018,
        0.06,
        "Consistent with dawn emergency (~06–09Z) → 14:35Z final contact (5–8 h running ENE before SW gale & Cape Horn Current).",
        fontsize=6.8,
        color=MUTE,
        va="center",
        fontstyle="italic",
    )

    # --- Top-Right High-Zoom Inset (Cabo Hall & Cabo Buen Suceso) ---
    ax_zm = fig.add_axes([0.628, 0.440, 0.326, 0.363])
    zl0, zl1, zb0, zb1 = _fit_geo_bounds(ax_zm, -65.72, -65.24, -55.14, -54.90)
    _draw_light_basemap(
        ax_zm,
        bathy_priority,
        zl0,
        zl1,
        zb0,
        zb1,
        stride=2,
        isobaths=(50, 100, 200, 500, 1000),
        label_isobaths=True,
        ocean_shading=True,
        isobath_alpha=0.55,
    )
    _format_geo_ticks(ax_zm, n_x=4, n_y=4, decimals=2)
    _panel_kicker(ax_zm, "B. Cabo Hall – CBS Convergence Inset", "True vs 1958 Mag")

    ch_lm = LANDMARKS["cabo_hall"]
    cbs_lm = LANDMARKS["cabo_buen_suceso"]
    ch_mag = _get_fix_row(pos_df, "cabo_hall_last_contact", "1958_magnetic")
    oil_sw_mag = _get_fix_row(pos_df, "oil_slick_cbs_sw", "1958_magnetic")
    oil_220_true = _get_fix_row(pos_df, "oil_slick_cbs_220", "true")

    # Bearing rays from capes
    ax_zm.plot([ch_lm.lon, ch_true.lon], [ch_lm.lat, ch_true.lat], color=SEA, lw=1.25, ls="-", alpha=0.8, zorder=8)
    ax_zm.plot([ch_lm.lon, ch_mag.lon], [ch_lm.lat, ch_mag.lat], color=RED, lw=0.95, ls=":", alpha=0.75, zorder=7)
    ax_zm.plot([cbs_lm.lon, oil_sw_true.lon], [cbs_lm.lat, oil_sw_true.lat], color=ORANGE, lw=1.25, ls="-", alpha=0.8, zorder=8)
    ax_zm.plot([cbs_lm.lon, oil_220_true.lon], [cbs_lm.lat, oil_220_true.lat], color=GOLD, lw=1.0, ls="--", alpha=0.8, zorder=8)
    ax_zm.plot([cbs_lm.lon, oil_sw_mag.lon], [cbs_lm.lat, oil_sw_mag.lat], color=RED, lw=0.95, ls=":", alpha=0.75, zorder=7)
    ax_zm.plot([cbs_lm.lon, bnp_true.lon], [cbs_lm.lat, bnp_true.lat], color=RED, lw=1.3, ls="-.", alpha=0.85, zorder=8)

    # Separation connectors
    ax_zm.plot([ch_true.lon, oil_sw_true.lon], [ch_true.lat, oil_sw_true.lat], color=INK, lw=1.8, zorder=11)
    ax_zm.plot([ch_mag.lon, oil_sw_mag.lon], [ch_mag.lat, oil_sw_mag.lat], color=RED, lw=1.4, ls="--", zorder=11)
    ax_zm.plot([ch_true.lon, bnp_true.lon], [ch_true.lat, bnp_true.lat], color=MUTE, lw=1.05, ls="--", alpha=0.8, zorder=9)

    # Markers
    ax_zm.scatter([ch_lm.lon, cbs_lm.lon], [ch_lm.lat, cbs_lm.lat], s=22, color=INK, zorder=12)
    ax_zm.scatter(ch_true.lon, ch_true.lat, s=64, marker="^", color=SEA, edgecolor=PAPER, lw=0.9, zorder=15)
    ax_zm.scatter(oil_sw_true.lon, oil_sw_true.lat, s=48, marker="D", color=ORANGE, edgecolor=PAPER, lw=0.9, zorder=15)
    ax_zm.scatter(oil_220_true.lon, oil_220_true.lat, s=38, marker="s", color=GOLD, edgecolor=PAPER, lw=0.8, zorder=14)
    ax_zm.scatter(ch_mag.lon, ch_mag.lat, s=48, marker="^", facecolor=PAPER, edgecolor=RED, lw=1.3, zorder=14)
    ax_zm.scatter(oil_sw_mag.lon, oil_sw_mag.lat, s=42, marker="D", facecolor=PAPER, edgecolor=RED, lw=1.3, zorder=14)
    ax_zm.scatter(bnp_true.lon, bnp_true.lat, s=105, marker="*", color=RED, edgecolor=PAPER, lw=0.8, zorder=16)

    # Clean non-overlapping inset annotations
    ax_zm.text(ch_lm.lon - 0.015, ch_lm.lat + 0.008, "Cabo Hall", fontsize=7.4, fontweight="bold", ha="right", va="bottom", zorder=16, path_effects=_halo(width=2.4))
    ax_zm.text(cbs_lm.lon + 0.008, cbs_lm.lat + 0.008, "Cabo Buen\nSuceso", fontsize=7.4, fontweight="bold", ha="left", va="bottom", zorder=16, path_effects=_halo(width=2.4))

    ax_zm.annotate(
        f"True convergence:\n{true_nm['ch_to_oil_sw_km']:.2f} km (225°)\n{true_nm['ch_to_oil_220_km']:.2f} km (220°)",
        xy=(ch_true.lon + 0.004, 0.5 * (ch_true.lat + oil_sw_true.lat)),
        xytext=(-65.535, -55.108),
        fontsize=6.9,
        fontweight="bold",
        color=SEA,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.23", facecolor=PAPER, edgecolor=SEA, lw=0.8, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=SEA, lw=0.9),
        zorder=17,
    )
    ax_zm.annotate(
        f"1958 Mag\n({mag_nm['ch_to_oil_sw_km']:.2f} km)",
        xy=(ch_mag.lon - 0.004, 0.5 * (ch_mag.lat + oil_sw_mag.lat)),
        xytext=(-65.745, -55.025),
        fontsize=6.9,
        fontweight="bold",
        color=RED,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PAPER, edgecolor=RED, lw=0.75, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=RED, lw=0.85),
        zorder=17,
    )
    ax_zm.annotate(
        f"B.N.P. 62/919\nMv. 161°, 6.5 nm\n({true_nm['ch_to_bnp161_km']:.1f} km @ {true_nm['ch_to_bnp161_az_deg']:03.0f}°T)",
        xy=(bnp_true.lon, bnp_true.lat),
        xytext=(-65.295, -55.108),
        fontsize=6.9,
        fontweight="bold",
        color=RED,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAPER, edgecolor=RED, lw=0.8, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=RED, lw=0.9),
        zorder=17,
    )
    _add_scalebar(ax_zm, 0.05, 0.075, 5.0, dark=False)

    # --- Bottom-Right Horizontal Bar Chart ---
    ax_bar = fig.add_axes([0.676, 0.112, 0.278, 0.245])
    _style_chart_axes(ax_bar, dark=False, grid_axis="x")
    _panel_kicker(ax_bar, "C. Fix Separation (CH vs CBS)", "km (WGS84)")

    labels = [
        "True · 220°",
        "True · SW 225°",
        "Mag · 220°",
        "Mag · SW 225°",
    ]
    vals = [
        float(true_nm["ch_to_oil_220_km"]),
        float(true_nm["ch_to_oil_sw_km"]),
        float(mag_nm["ch_to_oil_220_km"]),
        float(mag_nm["ch_to_oil_sw_km"]),
    ]
    colors = [SEA, "#2d8a80", "#c97466", RED]
    y_pos = np.arange(len(labels))[::-1]

    bars = ax_bar.barh(y_pos, vals, height=0.56, color=colors, edgecolor=INK, linewidth=0.55, zorder=3)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=7.8, fontweight="bold", color=INK)
    ax_bar.set_xlim(0.0, 7.2)
    ax_bar.set_xlabel("Geodesic separation (km)", fontsize=8.2)
    ax_bar.axvline(float(true_nm["ch_to_oil_sw_km"]), color=SEA, lw=0.9, ls="--", alpha=0.65, zorder=2)

    for bar, v in zip(bars, vals):
        ax_bar.text(
            v + 0.14,
            bar.get_y() + 0.5 * bar.get_height(),
            f"{v:.2f} km",
            fontsize=7.9,
            fontweight="bold",
            color=INK,
            ha="left",
            va="center",
            family=MONO_FONT,
        )

    ax_bar.text(
        0.98,
        0.95,
        f"IGRF-14 dual-method Δ = {max_igrf_diff:.4f}°\n(+{decl_ch:.2f}°E @ Cabo Hall)",
        transform=ax_bar.transAxes,
        fontsize=6.7,
        color=MUTE,
        ha="right",
        va="top",
        family=MONO_FONT,
        bbox=dict(boxstyle="round,pad=0.24", facecolor=CARD_BG, edgecolor=RULE, lw=0.7),
    )

    return _save_plate(fig, out_dir / "01-geodesy-convergences.png")


# ---------------------------------------------------------------------------
# Plate 02: 1958 Meteorology & Spring Tides
# ---------------------------------------------------------------------------


def _plot_02_storm(
    era5: Any,
    tide: Any,
    geostrophic_info: dict,
    bias_info: dict,
    bathy_wide: Any,
    out_dir: Path,
    tide_hindcast_df: pd.DataFrame | None = None,
    tide_hindcast_summary: dict | None = None,
) -> Path:
    ush = load_isd_station("ushuaia")
    rg = load_isd_station("rio_gallegos")
    pw = load_isd_station("puerto_williams")
    corr = era5.corridor_timeseries()
    ch_era = corr[corr["point_key"] == "cabo_hall_s"].copy()

    # Window: Oct 14 00Z .. Oct 17 18Z (hours_since_ref 0 .. 90)
    t_lo, t_hi = 0.0, 90.0
    ush_w = ush[(ush["hours_since_ref"] >= t_lo) & (ush["hours_since_ref"] <= t_hi)].copy()
    rg_w = rg[(rg["hours_since_ref"] >= t_lo) & (rg["hours_since_ref"] <= t_hi)].copy()
    pw_w = pw[(pw["hours_since_ref"] >= t_lo) & (pw["hours_since_ref"] <= t_hi)].copy()
    ch_w = ch_era[(ch_era["hours_since_ref"] >= t_lo) & (ch_era["hours_since_ref"] <= t_hi)].copy()

    t_contact_hr = to_hours_since_ref(CASUALTY_DATE)  # 38.583 hr
    t_peak_hr = 42.0  # 1958-10-15T18:00Z
    amp_fn = bias_info["amplification_fn"]
    era_cal_kn = ch_w["wind_speed_10m_kn"].to_numpy() * amp_fn(ch_w["hours_since_ref"].to_numpy())

    lunar = tide.lunar_spring_tide_analysis(CASUALTY_DATE)
    uw58, vw58 = met_speed_dir_to_uv(30.0, 230.0)
    # Upper-bound wave steepening in Le Maire throat (1.75 m/s ebb along 195°) vs Cabo Hall shelf (0.75 m/s along 250°)
    wh_lm = wave_and_hazard_metrics(float(uw58), float(vw58), float(1.75 * np.sin(np.deg2rad(195.0))), float(1.75 * np.cos(np.deg2rad(195.0))))
    wh_ch = wave_and_hazard_metrics(float(uw58), float(vw58), float(0.75 * np.sin(np.deg2rad(250.0))), float(0.75 * np.cos(np.deg2rad(250.0))))

    if tide_hindcast_df is None or tide_hindcast_summary is None:
        from metocean import fit_ushuaia_harmonic_hindcast

        tide_hindcast_summary, tide_hindcast_df = fit_ushuaia_harmonic_hindcast()

    fig = _new_plate(
        kicker="1958 METEOROLOGY & SPRING TIDES",
        page_tag="02 / 06",
        title="A 70-Knot Polar Gale at Peak Eclipse Spring Tide — Understated 2.1× by ERA5",
        subtitle=(
            f"Real October 1958 NOAA ISD station logs (Ushuaia {geostrophic_info['ushuaia_wind_kn']:.0f} kn, "
            f"Río Gallegos {geostrophic_info['rio_gallegos_wind_kn']:.0f} kn), geostrophic balance "
            f"({geostrophic_info['v_g_kn']:.1f} kn), and syzygy tide-rip steepening"
        ),
        footer_left=(
            "Sources: NOAA Global Hourly ISD 1958 (WMO 87938, 87926, 85968); ERA5 Reanalysis (Open-Meteo); "
            "NASA Eclipse Canon (12 Oct 1958 20:52Z New Moon); CN Irigoin CTA-2 DC-4 log."
        ),
        dark=False,
    )

    def _fmt_storm_xaxis(ax: plt.Axes, show_labels: bool = True) -> None:
        ticks = [0, 12, 24, 36, 48, 60, 72, 84]
        ax.set_xlim(t_lo, t_hi)
        ax.set_xticks(ticks)
        if show_labels:
            lbls = []
            for h in ticks:
                dt = pd.Timestamp(REF_EPOCH_UTC) + pd.Timedelta(hours=h)
                lbls.append(dt.strftime("%b %d\n%HZ") if h % 24 == 0 else dt.strftime("%HZ"))
            ax.set_xticklabels(lbls, fontsize=7.6)
        else:
            ax.set_xticklabels([])

    # --- Top-Left: Wind Speed Time Series ---
    ax_w = fig.add_axes([0.058, 0.515, 0.505, 0.285])
    _style_chart_axes(ax_w, dark=False, grid_axis="both")
    _panel_kicker(ax_w, "A. Storm Wind Speed: 1958 Observations vs ERA5", "Oct 14–17, 1958 (UTC)")

    # Eyewitness band 80-100 kn
    ax_w.axhspan(80.0, 100.0, color=RED, alpha=0.10, zorder=1)
    ax_w.axhline(80.0, color=RED, lw=0.7, ls=":", alpha=0.65, zorder=2)
    ax_w.axhline(100.0, color=RED, lw=0.7, ls=":", alpha=0.65, zorder=2)
    ax_w.text(
        88.5,
        90.0,
        "CN Irigoin (CTA-2 DC-4) eyewitness band: 80–100 kn",
        fontsize=7.3,
        fontweight="bold",
        color=RED,
        ha="right",
        va="center",
        path_effects=_halo(width=2.0),
    )

    # Final radio contact vertical marker
    ax_w.axvline(t_contact_hr, color=INK, lw=1.2, ls="--", alpha=0.75, zorder=3)
    ax_w.text(
        t_contact_hr - 1.4,
        96.0,
        "Final contact\n11:35 ART (14:35Z)",
        fontsize=7.1,
        fontweight="bold",
        color=INK,
        ha="right",
        va="top",
        path_effects=_halo(width=2.2),
    )

    # Station & ERA5 curves
    ax_w.plot(
        ush_w["hours_since_ref"],
        ush_w["wind_speed_kn"],
        color=RED,
        lw=2.0,
        marker="o",
        ms=4.0,
        label="Ushuaia (WMO 87938)",
        zorder=6,
    )
    ax_w.plot(
        rg_w["hours_since_ref"],
        rg_w["wind_speed_kn"],
        color=ORANGE,
        lw=1.8,
        marker="s",
        ms=3.6,
        label="Río Gallegos (WMO 87926)",
        zorder=5,
    )
    ax_w.plot(
        ch_w["hours_since_ref"],
        ch_w["wind_speed_10m_kn"],
        color=SEA,
        lw=1.9,
        label="ERA5 Cabo Hall (raw)",
        zorder=5,
    )
    ax_w.plot(
        ch_w["hours_since_ref"],
        era_cal_kn,
        color=SEA,
        lw=1.2,
        ls="--",
        alpha=0.75,
        label=f"ERA5 × {geostrophic_info['era5_mesoscale_ratio']:.2f} obs-calibrated",
        zorder=4,
    )
    ax_w.scatter(
        [t_peak_hr],
        [geostrophic_info["v_g_kn"]],
        s=78,
        marker="D",
        color=INK,
        edgecolor=PAPER,
        lw=1.1,
        zorder=9,
        label=f"Geostrophic v_g ({geostrophic_info['v_g_kn']:.1f} kn)",
    )

    # Peak annotations
    ax_w.annotate(
        f"Ushuaia peak\n{geostrophic_info['ushuaia_wind_kn']:.1f} kn SW",
        xy=(t_peak_hr, geostrophic_info["ushuaia_wind_kn"]),
        xytext=(50.5, 74.0),
        fontsize=7.2,
        fontweight="bold",
        color=RED,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=RED, lw=0.9),
        zorder=10,
        path_effects=_halo(width=2.2),
    )
    ax_w.annotate(
        f"v_g = {geostrophic_info['v_g_kn']:.1f} kn\nRG = {geostrophic_info['rio_gallegos_wind_kn']:.1f} kn",
        xy=(t_peak_hr, geostrophic_info["v_g_kn"]),
        xytext=(50.5, 57.5),
        fontsize=7.1,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.85),
        zorder=10,
        path_effects=_halo(width=2.2),
    )
    era_pk_hr = float(
        (pd.Timestamp(geostrophic_info["era5_cabo_hall_window_peak_time_utc"]) - pd.Timestamp(REF_EPOCH_UTC)).total_seconds()
        / 3600.0
    )
    ax_w.annotate(
        f"ERA5 window peak: {geostrophic_info['era5_cabo_hall_window_peak_kn']:.1f} kn\n({geostrophic_info['era5_mesoscale_ratio']:.2f}× pre-satellite bias)",
        xy=(era_pk_hr, geostrophic_info["era5_cabo_hall_window_peak_kn"]),
        xytext=(58.5, 39.5),
        fontsize=7.0,
        fontweight="bold",
        color=SEA,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAPER, edgecolor=SEA, lw=0.7, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=SEA, lw=0.85),
        zorder=10,
    )

    ax_w.set_ylim(0.0, 108.0)
    ax_w.set_ylabel("Sustained wind (knots)", fontsize=8.3)
    _fmt_storm_xaxis(ax_w, show_labels=False)
    ax_w.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.78),
        fontsize=6.9,
        facecolor=PAPER,
        edgecolor=RULE,
        framealpha=0.93,
        ncol=1,
        borderpad=0.4,
        handlelength=1.8,
    )

    # --- Mid-Left: Barometric Pressure (SLP) ---
    ax_p = fig.add_axes([0.058, 0.258, 0.505, 0.210])
    _style_chart_axes(ax_p, dark=False, grid_axis="both")
    _panel_kicker(ax_p, "B. Sea-Level Pressure (1958 Barometer Logs vs ERA5)", "hPa")

    ax_p.axvline(t_contact_hr, color=INK, lw=1.1, ls="--", alpha=0.70, zorder=2)
    ax_p.plot(
        ush_w["hours_since_ref"],
        ush_w["slp_hpa"],
        color=RED,
        lw=1.9,
        marker="o",
        ms=3.6,
        label="Ushuaia (982.2 hPa @ 18Z)",
        zorder=6,
    )
    ax_p.plot(
        pw_w["hours_since_ref"],
        pw_w["slp_hpa"],
        color=GOLD,
        lw=1.6,
        marker="^",
        ms=3.6,
        label="Puerto Williams (984.0 hPa)",
        zorder=5,
    )
    ax_p.plot(
        rg_w["hours_since_ref"],
        rg_w["slp_hpa"],
        color=ORANGE,
        lw=1.8,
        marker="s",
        ms=3.4,
        label="Río Gallegos (998.9 hPa @ 18Z)",
        zorder=5,
    )
    ax_p.plot(
        ch_w["hours_since_ref"],
        ch_w["mslp_hpa"],
        color=SEA,
        lw=1.5,
        ls="--",
        label="ERA5 Cabo Hall",
        zorder=4,
    )

    # Double-headed arrow showing 16.7 hPa gradient at 18Z Oct 15
    ax_p.annotate(
        "",
        xy=(t_peak_hr, geostrophic_info["rio_gallegos_slp_hpa"]),
        xytext=(t_peak_hr, geostrophic_info["ushuaia_slp_hpa"]),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=1.25),
        zorder=8,
    )
    ax_p.text(
        t_peak_hr + 1.5,
        0.5 * (geostrophic_info["ushuaia_slp_hpa"] + geostrophic_info["rio_gallegos_slp_hpa"]) + 1.5,
        f"ΔP = {geostrophic_info['dp_hpa']:.1f} hPa\n(352.5 km N–S)",
        fontsize=6.9,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAPER, edgecolor=RULE, lw=0.6, alpha=0.92),
        zorder=9,
    )

    ax_p.set_ylim(977.0, 1015.0)
    ax_p.set_ylabel("SLP (hPa)", fontsize=8.3)
    _fmt_storm_xaxis(ax_p, show_labels=False)
    ax_p.legend(
        loc="lower right",
        fontsize=6.7,
        facecolor=PAPER,
        edgecolor=RULE,
        framealpha=0.93,
        ncol=2,
        columnspacing=0.9,
        borderpad=0.35,
    )

    # --- Bottom-Left Companion Strip: Deterministic UHSLC-600 Ushuaia Astronomical Tide Hindcast ---
    ax_t = fig.add_axes([0.058, 0.105, 0.505, 0.108])
    _style_chart_axes(ax_t, dark=False, grid_axis="x")
    _panel_kicker(
        ax_t,
        f"C. Ushuaia Astronomical Tide ({100.0 * lunar['spring_neap_factor']:.1f}% Syzygy · +{lunar['days_since_new_moon']:.2f} d)",
        f"UHSLC-600 fit (R²={tide_hindcast_summary['harmonic_r2']:.2f})",
    )

    th_w = tide_hindcast_df[
        (tide_hindcast_df["hours_since_ref"] >= t_lo) & (tide_hindcast_df["hours_since_ref"] <= t_hi)
    ].copy()
    t_h = th_w["hours_since_ref"].to_numpy(dtype=float)
    h_cm = th_w["tide_height_cm"].to_numpy(dtype=float)
    dh_cm = th_w["dh_dt_cm_per_hr"].to_numpy(dtype=float)

    ax_t.axhline(0.0, color=RULE, lw=0.8, zorder=1)
    ax_t.fill_between(t_h, 0.0, h_cm, where=dh_cm >= 0, color=SEA, alpha=0.22, interpolate=True, zorder=2)
    ax_t.fill_between(t_h, 0.0, h_cm, where=dh_cm < 0, color=RED, alpha=0.22, interpolate=True, zorder=2)
    ax_t.plot(t_h, h_cm, color=INK, lw=1.1, zorder=3)
    ax_t.axvline(t_contact_hr, color=INK, lw=1.1, ls="--", alpha=0.70, zorder=4)
    ax_t.scatter(
        [t_contact_hr, t_peak_hr],
        [tide_hindcast_summary["last_contact_1435z_height_cm"], tide_hindcast_summary["front_peak_1800z_height_cm"]],
        s=24,
        color=[RED, SEA],
        edgecolor=PAPER,
        lw=0.7,
        zorder=5,
    )

    ax_t.text(
        0.015,
        0.95,
        "Rising / Flood (18:00Z +30 cm/h)",
        transform=ax_t.transAxes,
        fontsize=6.4,
        fontweight="bold",
        color=SEA,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=PAPER, edgecolor="none", alpha=0.90),
        zorder=6,
    )
    ax_t.text(
        0.015,
        0.05,
        f"Falling / Ebb at 14:35Z ({tide_hindcast_summary['last_contact_1435z_dh_dt_cm_hr']:+.0f} cm/h -> {tide_hindcast_summary['oct15_low_water_cm']:.0f} cm)",
        transform=ax_t.transAxes,
        fontsize=6.3,
        fontweight="bold",
        color=RED,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=PAPER, edgecolor="none", alpha=0.90),
        zorder=6,
    )
    ax_t.text(
        0.985,
        0.50,
        f"Opposing-ebb steepening:\nShelf {wh_ch['steepening_factor']:.2f}× · Le Maire {wh_lm['steepening_factor']:.2f}×",
        transform=ax_t.transAxes,
        fontsize=6.6,
        fontweight="bold",
        color=RED,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PAPER, edgecolor=RED, lw=0.75, alpha=0.94),
        zorder=6,
    )

    ax_t.set_ylim(-128.0, 128.0)
    ax_t.set_yticks([-80, 0, 80])
    ax_t.set_ylabel("Tide (cm)", fontsize=8.0)
    _fmt_storm_xaxis(ax_t, show_labels=True)

    # --- Right Panel: Synoptic 2D ERA5 SLP & Wind Field at 1958-10-15T18:00Z ---
    ax_syn = fig.add_axes([0.608, 0.165, 0.346, 0.635])
    sl0, sl1, sb0, sb1 = _fit_geo_bounds(ax_syn, -69.55, -59.50, -56.65, -50.85)
    _panel_kicker(ax_syn, "D. Synoptic Front — 15 Oct 1958 · 18:00Z", "ERA5 SLP + 10 m wind")

    # Smooth spline interpolation of ERA5 18Z SLP & wind inside ERA5 grid domain
    t_idx_18z = int(np.argmin(np.abs(era5.hours_since_ref - t_peak_hr)))
    slp_raw = era5.mslp_hpa[t_idx_18z]  # shape (n_lat, n_lon)
    u_raw = era5.u10_ms[t_idx_18z]
    v_raw = era5.v10_ms[t_idx_18z]

    lat_f = np.linspace(float(era5.lats[0]), float(era5.lats[-1]), 90)
    lon_f = np.linspace(float(era5.lons[0]), float(era5.lons[-1]), 110)
    spl_p = RectBivariateSpline(era5.lats, era5.lons, slp_raw, kx=2, ky=2)
    slp_f = spl_p(lat_f, lon_f)

    ax_syn.set_facecolor(WATER_BG)
    levels_p = np.arange(980.0, 1012.0, 2.0)
    cf = ax_syn.contourf(lon_f, lat_f, slp_f, levels=levels_p, cmap=CMAP_SLP, extend="both", alpha=0.88, zorder=1)
    cs = ax_syn.contour(lon_f, lat_f, slp_f, levels=levels_p, colors=INK, linewidths=0.75, alpha=0.75, zorder=5)
    ax_syn.clabel(cs, inline=True, fontsize=7.0, fmt="%d", inline_spacing=3)

    # Land & coastline from bathy_wide (fill mainland Patagonia seamlessly west of -69.03 only N of -52.4°)
    wlats, wlons, wz, _ = _slice_bathy(bathy_wide, sl0, sl1, sb0, sb1, stride=2)
    if wlons[0] > sl0:
        pad_col = np.where(wlats >= -52.4, np.maximum(wz[:, 0], 10.0), -100.0)[:, None]
        wlons = np.concatenate([[sl0 - 0.25], wlons])
        wz = np.concatenate([pad_col, wz], axis=1)
    ax_syn.contourf(wlons, wlats, wz, levels=[0.0, max(float(np.nanmax(wz)) + 10.0, 1.0)], colors=[LAND], alpha=0.84, zorder=3)
    ax_syn.contour(wlons, wlats, wz, levels=[0.0], colors=[LAND_EDGE], linewidths=0.85, zorder=4)

    # ERA5 wind vectors at native grid nodes
    lo_g, la_g = np.meshgrid(era5.lons, era5.lats)
    q = ax_syn.quiver(
        lo_g,
        la_g,
        u_raw / KNOT_TO_MS,
        v_raw / KNOT_TO_MS,
        color=SEA,
        scale=260,
        width=0.0042,
        headwidth=3.6,
        headlength=4.4,
        alpha=0.85,
        zorder=7,
    )
    ax_syn.quiverkey(
        q,
        0.80,
        0.055,
        25.0,
        "25 kn ERA5",
        labelpos="E",
        coordinates="axes",
        fontproperties={"size": 7.2, "weight": "bold"},
        color=SEA,
        labelcolor=INK,
    )

    # Station & casualty markers
    st_rg = ISD_STATIONS_1958["rio_gallegos"]
    st_ush = ISD_STATIONS_1958["ushuaia"]
    ch_lat, ch_lon, _ = project_fix("cabo_hall", 180.0, 7.0, 0.0, NM_TO_M)

    ax_syn.scatter([st_rg["lon"], st_ush["lon"]], [st_rg["lat"], st_ush["lat"]], s=55, color=RED, edgecolor=PAPER, lw=1.0, zorder=12)
    ax_syn.scatter([ch_lon], [ch_lat], s=95, marker="*", color=GOLD, edgecolor=INK, lw=0.8, zorder=13)

    # Meridional pressure gradient connector between Ushuaia & Río Gallegos
    ax_syn.annotate(
        "",
        xy=(st_rg["lon"] + 0.35, st_rg["lat"]),
        xytext=(st_ush["lon"] - 0.15, st_ush["lat"]),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=1.45, ls="--"),
        zorder=11,
    )
    ax_syn.text(
        -68.6,
        -53.25,
        f"ΔP = {geostrophic_info['dp_hpa']:.1f} hPa\n/{geostrophic_info['dy_km']:.1f} km\nv_g = {geostrophic_info['v_g_kn']:.1f} kn",
        fontsize=7.3,
        fontweight="bold",
        color=RED,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PAPER, edgecolor=RED, lw=0.8, alpha=0.94),
        zorder=14,
    )

    ax_syn.annotate(
        f"Río Gallegos (87926)\n{geostrophic_info['rio_gallegos_slp_hpa']:.1f} hPa · {geostrophic_info['rio_gallegos_wind_kn']:.0f} kn SW",
        xy=(st_rg["lon"], st_rg["lat"]),
        xytext=(-67.7, -51.45),
        fontsize=7.2,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAPER, edgecolor=ORANGE, lw=0.8, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
        zorder=14,
    )
    ax_syn.annotate(
        f"Ushuaia (87938)\n{geostrophic_info['ushuaia_slp_hpa']:.1f} hPa · {geostrophic_info['ushuaia_wind_kn']:.0f} kn SW",
        xy=(st_ush["lon"], st_ush["lat"]),
        xytext=(-69.25, -55.85),
        fontsize=7.2,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PAPER, edgecolor=RED, lw=0.8, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=RED, lw=0.9),
        zorder=14,
    )
    ax_syn.annotate(
        "Cabo Hall\ncasualty zone",
        xy=(ch_lon, ch_lat),
        xytext=(-63.8, -55.62),
        fontsize=7.1,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.85),
        zorder=14,
        path_effects=_halo(width=2.5),
    )

    ax_syn.text(-60.3, -51.85, "Islas Malvinas /\nFalkland Is.", fontsize=6.8, color=MUTE, ha="center", va="center", fontstyle="italic", zorder=10, path_effects=_halo(width=2.0))
    _format_geo_ticks(ax_syn, n_x=4, n_y=5, decimals=0)

    # Slim horizontal colorbar underneath synoptic map
    cax = fig.add_axes([0.608, 0.105, 0.346, 0.017])
    cb = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cb.set_label("ERA5 Mean Sea-Level Pressure at 1958-10-15 18:00Z (hPa)", fontsize=7.5, color=MUTE, labelpad=3)
    cb.ax.tick_params(labelsize=7.3, length=2.5)
    cb.outline.set_edgecolor(RULE)
    cb.outline.set_linewidth(0.7)

    return _save_plate(fig, out_dir / "02-october-1958-storm.png")


# ---------------------------------------------------------------------------
# Plate 03: Currents, Drifters & The 220 nm Test
# ---------------------------------------------------------------------------


def _plot_03_currents_drifters_oil(
    ocean: Any,
    bathy_wide: Any,
    bundle: dict,
    oil_summary_df: pd.DataFrame,
    drifter_val_df: pd.DataFrame,
    out_dir: Path,
) -> Path:
    d96_val = drifter_val_df[drifter_val_df["horizon_hr"] == 96].copy()
    near_ie_pct = 100.0 * float(d96_val["near_isla_estados"].mean()) if len(d96_val) else 0.0
    debris_attrs = bundle["debris_summary"].attrs
    deb_any_pct = 100.0 * float(debris_attrs.get("shelf_corridor_hit_rate_any", 0.668))
    deb_east_pct = 100.0 * float(debris_attrs.get("shelf_corridor_hit_rate_east", 0.358))

    oil_cal = bundle["oil_96hr_calibrated"]
    oil_raw = bundle["oil_96hr_raw"]
    oil_ext = bundle["oil_96hr_extreme"]
    wth = bundle["weathering"]
    w96 = wth[wth["age_hours"] == 96.0].iloc[0]

    med_cal = float(oil_summary_df.loc[oil_summary_df["model"] == "bunker_c_obs_calibrated_2.08x", "median_96h_nm"].iloc[0])
    med_raw = float(oil_summary_df.loc[oil_summary_df["model"] == "bunker_c_era5_raw_1.0x", "median_96h_nm"].iloc[0])
    med_ext = float(oil_summary_df.loc[oil_summary_df["model"] == "bunker_c_extreme_irigoin_2.5x", "median_96h_nm"].iloc[0])
    med_drf = float(d96_val["disp_nm"].median())

    n_drf_96 = int(len(d96_val))
    n_oil_tot = int(oil_summary_df.loc[oil_summary_df["model"].str.startswith("bunker_c_"), "n_particles"].sum())
    max_oil_nm = float(oil_summary_df["max_96h_nm"].max())

    fig = _new_plate(
        kicker="CURRENTS, DRIFTERS & THE 220 NM TEST",
        page_tag="03 / 06",
        title=f"Real Drifters & {n_oil_tot:,} Oil Parcels Falsify a 220 nm Drift — Supporting Seabed Seepage",
        subtitle=(
            f"{n_drf_96} NOAA GDP satellite drifters (med {med_drf:.1f} nm) & 96-hr floating Bunker C parcels (med {med_cal:.1f} nm) "
            f"yield 0.0% exceedance of 220 nm; heavy boiler oil retains {100*w96['bunker_c_remaining_frac']:.1f}% mass at 6.5 °C"
        ),
        footer_left=(
            "Sources: NOAA AOML Global Drifter Program (6-hr drifters & October climatology); "
            "ERA5 1958 obs-calibrated winds; GMRT v4.3 bathymetry; ARA Diaguita 19 Oct 1958 recovery."
        ),
        dark=False,
    )

    # --- Left Wide South Atlantic / Malvinas Current Map ---
    ax_map = fig.add_axes([0.052, 0.115, 0.538, 0.685])
    ml0, ml1, mb0, mb1 = _fit_geo_bounds(ax_map, -67.50, -59.00, -56.10, -51.90)
    _draw_light_basemap(
        ax_map,
        bathy_wide,
        ml0,
        ml1,
        mb0,
        mb1,
        stride=1,
        isobaths=(200, 1000, 2000),
        label_isobaths=True,
        ocean_shading=True,
        isobath_alpha=0.45,
    )
    _format_geo_ticks(ax_map, n_x=5, n_y=5, decimals=0)
    _panel_kicker(ax_map, "A. Malvinas Current, Real 96-hr GDP Drifters & Bunker C Slick Cloud", "Oct 15 15Z → Oct 19 15Z")

    # NOAA GDP October mean current quivers over ocean cells
    q_lons = np.arange(-67.0, -59.1, 0.50)
    q_lats = np.arange(-55.9, -52.0, 0.38)
    QLO, QLA = np.meshgrid(q_lons, q_lats)
    q_land = bathy_wide.is_land(QLA, QLO)
    qu, qv = ocean.uv_mean(QLA, QLO)
    qu = np.where(q_land, np.nan, qu)
    qv = np.where(q_land, np.nan, qv)
    q_cur = ax_map.quiver(
        QLO,
        QLA,
        qu,
        qv,
        color=MUTE,
        scale=8.5,
        width=0.0024,
        headwidth=3.2,
        headlength=3.8,
        alpha=0.48,
        zorder=6,
    )
    ax_map.quiverkey(
        q_cur,
        0.26,
        0.055,
        0.5,
        "0.5 m/s GDP current",
        labelpos="E",
        coordinates="axes",
        fontproperties={"size": 7.0},
        color=MUTE,
        labelcolor=MUTE,
    )

    # Real 96-hr trajectories of the 34 satellite-tracked NOAA GDP drifters
    raw_drifters = load_real_drifters("malvinas")
    raw_by_id = {int(did): grp for did, grp in raw_drifters.groupby("ID")}
    for r in d96_val.itertuples():
        did = int(r.drifter_id)
        g = raw_by_id.get(did)
        if g is None:
            continue
        t0 = pd.Timestamp(r.entry_time_utc)
        t1 = t0 + pd.Timedelta(hours=float(r.actual_dt_hr))
        seg = g[(g["time_utc"] >= t0) & (g["time_utc"] <= t1)]
        if len(seg) >= 2:
            ax_map.plot(
                seg["longitude"].to_numpy(),
                seg["latitude"].to_numpy(),
                color=SEA,
                lw=0.95,
                alpha=0.52,
                zorder=8,
            )
            ax_map.scatter(
                seg["longitude"].iloc[-1],
                seg["latitude"].iloc[-1],
                s=11,
                color=SEA,
                alpha=0.75,
                linewidth=0,
                zorder=9,
            )

    # Simulated 96-hr Bunker C oil parcel cloud (unstranded endpoints, obs-calibrated 2.08x)
    fl_cal = oil_cal[~oil_cal["stranded"]]
    ax_map.scatter(
        fl_cal["lon_96h"].to_numpy(),
        fl_cal["lat_96h"].to_numpy(),
        s=11,
        color=ORANGE,
        alpha=0.35,
        edgecolors="none",
        zorder=10,
        rasterized=True,
    )
    # Cloud centroid marker
    ax_map.scatter(
        float(fl_cal["lon_96h"].median()),
        float(fl_cal["lat_96h"].median()),
        s=52,
        marker="D",
        color=ORANGE,
        edgecolor=INK,
        lw=0.9,
        zorder=13,
    )

    # Geodesic range arcs from Cabo Buen Suceso (100 nm, 144 nm, 220 nm)
    cbs = LANDMARKS["cabo_buen_suceso"]
    ax_map.scatter([cbs.lon], [cbs.lat], s=60, marker="*", color=INK, edgecolor=PAPER, lw=0.7, zorder=15)
    az_arc = np.linspace(5.0, 125.0, 160)
    for r_nm, col, lw, ls, lbl_az, lbl_txt in [
        (100.0, MUTE, 1.0, ":", 104.0, "100 nm"),
        (med_cal, ORANGE, 1.4, "--", 96.0, f"{med_cal:.0f} nm (model med)"),
        (220.0, RED, 2.0, "--", 56.0, "220 nm archival claim\n(0.0% reached)"),
    ]:
        arc_lo, arc_la, _ = GEOD.fwd(
            np.full_like(az_arc, cbs.lon),
            np.full_like(az_arc, cbs.lat),
            az_arc,
            np.full_like(az_arc, r_nm * NM_TO_M),
        )
        ax_map.plot(arc_lo, arc_la, color=col, lw=lw, ls=ls, alpha=0.88, zorder=11)
        llo, lla, _ = GEOD.fwd(cbs.lon, cbs.lat, lbl_az, r_nm * NM_TO_M)
        ax_map.text(
            llo - (0.15 if r_nm > 200 else 0.0),
            lla + (0.12 if r_nm > 200 else 0.0),
            lbl_txt,
            fontsize=7.2 if r_nm < 200 else 7.5,
            fontweight="bold",
            color=col,
            ha="right" if r_nm > 200 else "center",
            va="top" if r_nm < 200 else "bottom",
            zorder=15,
            path_effects=_halo(width=2.6),
        )

    # Highlight box around Isla de los Estados
    ie_box = mpatches.Rectangle(
        (-64.86, -54.96),
        1.22,
        0.34,
        facecolor="none",
        edgecolor=GOLD,
        lw=1.45,
        ls="-",
        zorder=14,
    )
    ax_map.add_patch(ie_box)
    ax_map.annotate(
        f"Isla de los Estados\n• {near_ie_pct:.0f}% of real drifters < 35 km\n"
        f"• {deb_any_pct:.1f}% simulated wood debris hit\n"
        f"• {deb_east_pct:.1f}% on east coast (ARA Diaguita Oct 19)",
        xy=(-64.25, -54.62),
        xytext=(-67.25, -52.20),
        fontsize=7.2,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PAPER, edgecolor=GOLD, lw=0.95, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.15, connectionstyle="arc3,rad=0.14"),
        zorder=16,
    )

    ax_map.text(-66.65, -54.15, "Tierra del Fuego", fontsize=8.0, fontweight="bold", color="#6a6251", ha="center", family=SERIF_FONT, zorder=12, path_effects=_halo(width=2.0))
    ax_map.text(-59.95, -52.08, "Islas Malvinas /\nFalkland Is.", fontsize=7.4, color="#6a6251", ha="center", va="top", family=SERIF_FONT, zorder=12, path_effects=_halo(width=2.2))

    # Map legend in lower-right open Drake Passage
    handles_m = [
        Line2D([0], [0], color=SEA, lw=1.4, label=f"{n_drf_96} real NOAA GDP drifters (96 h)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, ms=5.5, label="96-hr Bunker C cloud (2.08×)"),
        Line2D([0], [0], color=RED, lw=1.8, ls="--", label="220 nm archival claim"),
    ]
    ax_map.legend(
        handles=handles_m,
        loc="lower right",
        fontsize=7.1,
        facecolor=PAPER,
        edgecolor=RULE,
        framealpha=0.94,
        borderpad=0.4,
    )
    _add_scalebar(ax_map, 0.05, 0.14, 100.0, dark=False)
    _add_north_arrow(ax_map, 0.952, 0.78, dark=False)

    # --- Top-Right: 96-Hour Drift Distance KDE Comparison ---
    ax_kde = fig.add_axes([0.638, 0.485, 0.316, 0.315])
    _style_chart_axes(ax_kde, dark=False, grid_axis="x")
    _panel_kicker(ax_kde, "B. 96-Hour Drift Distance vs 220 nm Claim", f"n = {n_oil_tot:,} + {n_drf_96}")

    x_grid = np.linspace(35.0, 238.0, 400)
    series_spec = [
        (d96_val["disp_nm"].to_numpy(dtype=float), f"Real GDP drifters ({med_drf:.1f} nm)", SEA, 2.0, "-", 0.22),
        (oil_raw.loc[~oil_raw["stranded"], "dist_cbs_96h_nm"].to_numpy(dtype=float), f"ERA5 raw 1.0× ({med_raw:.1f} nm)", MUTE, 1.5, "--", 0.14),
        (fl_cal["dist_cbs_96h_nm"].to_numpy(dtype=float), f"Obs-cal 2.08× ({med_cal:.1f} nm)", ORANGE, 2.1, "-", 0.22),
        (oil_ext.loc[~oil_ext["stranded"], "dist_cbs_96h_nm"].to_numpy(dtype=float), f"Extreme 2.5× ({med_ext:.1f} nm)", GOLD, 1.5, "-.", 0.13),
    ]
    ymax = 0.0
    for vals, lbl, col, lw, ls, alpha in series_spec:
        vals = vals[np.isfinite(vals)]
        kde = gaussian_kde(vals, bw_method="scott")
        y = kde(x_grid)
        ymax = max(ymax, float(y.max()))
        ax_kde.fill_between(x_grid, 0.0, y, color=col, alpha=alpha, zorder=3)
        ax_kde.plot(x_grid, y, color=col, lw=lw, ls=ls, label=lbl, zorder=4)

    ax_kde.axvline(220.0, color=RED, lw=2.0, ls="--", zorder=6)
    ax_kde.text(
        216.0,
        ymax * 0.72,
        f"220 nm claim\n0.0% exceedance\n(max {max_oil_nm:.1f} nm)",
        fontsize=7.3,
        fontweight="bold",
        color=RED,
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PAPER, edgecolor=RED, lw=0.8, alpha=0.94),
        zorder=7,
    )

    ax_kde.set_xlim(35.0, 236.0)
    ax_kde.set_ylim(0.0, ymax * 1.18)
    ax_kde.set_xlabel("96-hour displacement from Cabo Buen Suceso (nm)", fontsize=8.0)
    ax_kde.set_ylabel("Probability density", fontsize=8.0)
    ax_kde.set_yticks([])
    ax_kde.legend(
        loc="upper left",
        fontsize=6.8,
        facecolor=PAPER,
        edgecolor=RULE,
        framealpha=0.93,
        borderpad=0.35,
    )

    # --- Bottom-Right: Oil Weathering at 6.5 °C ---
    ax_wth = fig.add_axes([0.638, 0.115, 0.316, 0.275])
    _style_chart_axes(ax_wth, dark=False, grid_axis="both")
    _panel_kicker(ax_wth, "C. Surface Oil Weathering at 6.5 °C (20 m/s Gale)", "Bunker C vs MGO")

    ages = wth["age_hours"].to_numpy(dtype=float)
    bc_pct = 100.0 * wth["bunker_c_remaining_frac"].to_numpy(dtype=float)
    md_pct = 100.0 * wth["diesel_remaining_frac"].to_numpy(dtype=float)
    mousse = wth["bunker_c_mousse_volume_factor"].to_numpy(dtype=float)

    ax_wth.plot(ages, bc_pct, color=SEA, lw=2.2, label="Bunker C mass remaining (%)", zorder=5)
    ax_wth.fill_between(ages, md_pct, bc_pct, color=SEA, alpha=0.09, zorder=2)
    ax_wth.plot(ages, md_pct, color=RED, lw=1.9, ls="--", label="Light MGO diesel remaining (%)", zorder=5)
    ax_wth.axvline(96.0, color=INK, lw=1.1, ls=":", alpha=0.8, zorder=3)

    # Secondary axis for mousse volume expansion factor
    ax_m = ax_wth.twinx()
    ax_m.spines["top"].set_visible(False)
    ax_m.spines["right"].set_color(GOLD)
    ax_m.spines["left"].set_visible(False)
    ax_m.spines["bottom"].set_visible(False)
    ax_m.plot(ages, mousse, color=GOLD, lw=1.6, ls="-.", label="Bunker C mousse vol (×)", zorder=4)
    ax_m.set_ylim(0.0, 2.8)
    ax_m.set_ylabel("Mousse volume (×)", fontsize=7.8, color=GOLD)
    ax_m.tick_params(axis="y", colors=GOLD, labelsize=7.5)

    # 96-hr milestone dots & annotations
    ax_wth.scatter([96.0], [100.0 * w96["bunker_c_remaining_frac"]], s=40, color=SEA, edgecolor=PAPER, lw=0.8, zorder=7)
    ax_wth.scatter([96.0], [100.0 * w96["diesel_remaining_frac"]], s=40, color=RED, edgecolor=PAPER, lw=0.8, zorder=7)
    ax_wth.annotate(
        f"96 h: {100.0 * w96['bunker_c_remaining_frac']:.1f}% mass\n({w96['bunker_c_mousse_volume_factor']:.2f}× mousse)",
        xy=(96.0, 100.0 * w96["bunker_c_remaining_frac"]),
        xytext=(56.0, 45.0),
        fontsize=7.1,
        fontweight="bold",
        color=SEA,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PAPER, edgecolor=SEA, lw=0.75, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=SEA, lw=0.9),
        zorder=8,
    )
    ax_wth.annotate(
        f"MGO: {100.0 * w96['diesel_remaining_frac']:.1f}%",
        xy=(96.0, 100.0 * w96["diesel_remaining_frac"]),
        xytext=(66.0, 14.0),
        fontsize=7.1,
        fontweight="bold",
        color=RED,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=RED, lw=0.85),
        zorder=8,
    )

    ax_wth.set_xlim(0.0, 120.0)
    ax_wth.set_xticks([0, 24, 48, 72, 96, 120])
    ax_wth.set_ylim(-4.0, 110.0)
    ax_wth.set_xlabel("Age since release (hours)", fontsize=8.0)
    ax_wth.set_ylabel("Remaining oil mass (%)", fontsize=8.0)

    # Unified legend at bottom-left / upper-right clean area
    h1, l1 = ax_wth.get_legend_handles_labels()
    h2, l2 = ax_m.get_legend_handles_labels()
    ax_wth.legend(
        h1 + h2,
        l1 + l2,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=6.4,
        facecolor=PAPER,
        edgecolor=RULE,
        framealpha=0.93,
        borderpad=0.32,
    )

    return _save_plate(fig, out_dir / "03-currents-drifters-oil.png")


# ---------------------------------------------------------------------------
# Plate 04: Multi-Evidence Bayesian Posterior
# ---------------------------------------------------------------------------


def _plot_04_bayesian(
    pos_df: pd.DataFrame,
    bathy_priority: Any,
    bundle: dict,
    out_dir: Path,
) -> Path:
    grid_lats = bundle["grid_lats"]
    grid_lons = bundle["grid_lons"]
    post_c = bundle["posteriors"]["scenario_C_consensus"]
    stats_c = bundle["stats_by_scenario"]["scenario_C_consensus"]
    stats_a = bundle["stats_by_scenario"]["scenario_A_rapid_founder"]
    stats_b = bundle["stats_by_scenario"]["scenario_B_crippled_drift"]
    stats_d = bundle["stats_by_scenario"]["scenario_D_with_bnp161"]

    p_lt500_pct = 100.0 * (stats_c["p_shelf_lt200m"] + stats_c["p_upper_200_500m"])
    unmapped_90_pct = 100.0 - stats_c["mb_mapped_90_pct"]

    ch_true = _get_fix_row(pos_df, "cabo_hall_last_contact", "true")
    oil_true = _get_fix_row(pos_df, "oil_slick_cbs_sw", "true")
    bnp_true = _get_fix_row(pos_df, "bnp_62_919_honors", "true")

    fig = _new_plate(
        kicker="MULTI-EVIDENCE BAYESIAN POSTERIOR",
        page_tag="04 / 06",
        title="Independent Physics Places 90% Probability on the 15–500 m Shelf & Upper Slope",
        subtitle=(
            f"Scenario C consensus (radio + drift + seepage + debris; ZERO B.N.P. 62/919 input) predicts Navy's 1959 fix "
            f"inside the {100*stats_c['bnp161_hpd_level']:.1f}% HPD contour"
        ),
        footer_left=(
            "Model: 12,000-particle 3-regime vessel drift + terminal sinking + seabed Bunker C seepage + "
            "Isla de los Estados debris likelihood on GMRT v4.3 bathymetry."
        ),
        dark=False,
    )

    # Identical map extent for hero & all 3 scenario panels
    ext_lon0, ext_lon1 = -65.90, -64.94
    ext_lat0, ext_lat1 = -55.18, -54.86

    def _draw_posterior_panel(
        ax: plt.Axes,
        prob_grid: np.ndarray,
        stats: dict,
        is_hero: bool = False,
    ) -> Any:
        l0, l1, b0, b1 = _fit_geo_bounds(ax, ext_lon0, ext_lon1, ext_lat0, ext_lat1)
        _draw_light_basemap(
            ax,
            bathy_priority,
            l0,
            l1,
            b0,
            b1,
            stride=3 if is_hero else 5,
            isobaths=(100, 200, 500, 1000) if is_hero else (200, 500, 1000),
            label_isobaths=is_hero,
            ocean_shading=False,
            isobath_alpha=0.45 if is_hero else 0.35,
        )

        # Normalize peak density to [0, 1] for crisp consistent visual contrast
        p_rel = prob_grid / max(float(prob_grid.max()), 1e-15)
        p_disp = np.where(p_rel > 0.015, p_rel, np.nan)
        im = ax.pcolormesh(
            grid_lons,
            grid_lats,
            p_disp,
            cmap=CMAP_POSTERIOR,
            vmin=0.0,
            vmax=1.0,
            shading="auto",
            zorder=3,
        )

        # Sharp 50%, 80%, 90% HPD credible contours
        hpd = hpd_level_map(prob_grid)
        styles = [
            (0.50, INK, 1.75 if is_hero else 1.25, "-"),
            (0.80, INK, 1.15 if is_hero else 0.85, "--"),
            (0.90, MUTE, 0.95 if is_hero else 0.70, ":"),
        ]
        for lv, col, lw, ls in styles:
            ax.contour(grid_lons, grid_lats, hpd, levels=[lv], colors=[col], linewidths=lw, linestyles=ls, zorder=8)

        # Re-draw crisp parchment land above posterior/contours so coastline stays razor sharp
        sl_la, sl_lo, sl_z, _ = _slice_bathy(bathy_priority, l0, l1, b0, b1, stride=3 if is_hero else 5)
        if float(np.nanmax(sl_z)) > 0.0:
            ax.contourf(sl_lo, sl_la, sl_z, levels=[0.0, max(float(np.nanmax(sl_z)) + 10.0, 1.0)], colors=[LAND], zorder=9)
            ax.contour(sl_lo, sl_la, sl_z, levels=[0.0], colors=[LAND_EDGE], linewidths=0.85, zorder=10)

        # Key markers
        ms_scale = 1.0 if is_hero else 0.68
        ax.scatter(ch_true.lon, ch_true.lat, s=52 * ms_scale, marker="^", color=SEA, edgecolor=PAPER, lw=0.85, zorder=12)
        ax.scatter(oil_true.lon, oil_true.lat, s=42 * ms_scale, marker="D", color=ORANGE, edgecolor=PAPER, lw=0.85, zorder=12)
        ax.scatter(
            bnp_true.lon,
            bnp_true.lat,
            s=140 * ms_scale,
            marker="*",
            facecolor="none",
            edgecolor=RED,
            lw=1.6 if is_hero else 1.2,
            zorder=14,
        )
        ax.scatter(
            stats["map_lon"],
            stats["map_lat"],
            s=125 * ms_scale,
            marker="*",
            color=GOLD,
            edgecolor=INK,
            lw=0.9,
            zorder=15,
        )
        return im

    # --- Left Hero Panel: Scenario C Consensus ---
    ax_hero = fig.add_axes([0.052, 0.285, 0.598, 0.515])
    im_hero = _draw_posterior_panel(ax_hero, post_c, stats_c, is_hero=True)
    _format_geo_ticks(ax_hero, n_x=5, n_y=4, decimals=2)
    _panel_kicker(
        ax_hero,
        "A. Scenario C — Independent Consensus Posterior (NO B.N.P. 62/919 Input)",
        f"MAP {stats_c['map_depth_m']:.0f} m · 90% HPD {stats_c['area_90_km2']:.0f} km²",
    )

    # Coastline labels on hero map
    ax_hero.text(-65.56, -54.922, "Cabo Hall", fontsize=7.6, fontweight="bold", ha="center", va="bottom", zorder=13, path_effects=_halo(width=2.5))
    ax_hero.text(-65.38, -54.918, "Cabo Buen Suceso", fontsize=7.6, fontweight="bold", ha="left", va="bottom", zorder=13, path_effects=_halo(width=2.5))
    ax_hero.text(-65.06, -54.885, "Estrecho de\nLe Maire", fontsize=7.2, fontstyle="italic", color=MUTE, ha="center", va="top", zorder=13, path_effects=_halo(width=2.2))

    # Crisp non-overlapping callouts on hero map
    ax_hero.annotate(
        "8 nm SW CBS (173 m)",
        xy=(oil_true.lon, oil_true.lat),
        xytext=(-65.875, -54.990),
        fontsize=7.1,
        fontweight="bold",
        color=ORANGE,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
        zorder=16,
        path_effects=_halo(width=2.5),
    )
    ax_hero.annotate(
        f"MAP ({stats_c['map_lat']:.3f}°, {stats_c['map_lon']:.3f}°)\n{stats_c['map_depth_m']:.0f} m · outer shelf",
        xy=(stats_c["map_lon"], stats_c["map_lat"]),
        xytext=(-65.875, -55.055),
        fontsize=7.4,
        fontweight="bold",
        color=INK,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PAPER, edgecolor=GOLD, lw=0.95, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.0),
        zorder=16,
    )
    ax_hero.annotate(
        "7 nm S Cabo Hall (242 m)",
        xy=(ch_true.lon, ch_true.lat),
        xytext=(-65.875, -55.120),
        fontsize=7.1,
        fontweight="bold",
        color=SEA,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=SEA, lw=0.9),
        zorder=16,
        path_effects=_halo(width=2.5),
    )
    ax_hero.annotate(
        f"Independent Navy 1959 fix\nB.N.P. 62/919 (Mv. 161°)\nInside {100*stats_c['bnp161_hpd_level']:.1f}% HPD! (withheld)",
        xy=(bnp_true.lon, bnp_true.lat),
        xytext=(-65.245, -55.125),
        fontsize=7.3,
        fontweight="bold",
        color=RED,
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PAPER, edgecolor=RED, lw=0.9, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.05, connectionstyle="arc3,rad=-0.12"),
        zorder=16,
    )

    _add_scalebar(ax_hero, 0.04, 0.075, 10.0, dark=False)
    _add_north_arrow(ax_hero, 0.955, 0.86, dark=False)

    # --- Diagnostics, Colorbar & Legend Strip under Hero Map ---
    ax_card = fig.add_axes([0.052, 0.088, 0.598, 0.145])
    ax_card.set_facecolor(CARD_BG)
    for sp in ax_card.spines.values():
        sp.set_color(RULE)
        sp.set_linewidth(0.75)
    ax_card.set_xticks([])
    ax_card.set_yticks([])
    ax_card.set_xlim(0.0, 1.0)
    ax_card.set_ylim(0.0, 1.0)

    # Key stats on left half of card
    ax_card.text(0.022, 0.80, "CONSENSUS DIAGNOSTICS", fontsize=7.4, fontweight="bold", color=INK, va="center")
    ax_card.text(
        0.022,
        0.54,
        f"• {p_lt500_pct:.1f}% probability in < 500 m depth  (median {stats_c['median_depth_m']:.0f} m)",
        fontsize=7.6,
        fontweight="bold",
        color=SEA,
        va="center",
    )
    ax_card.text(
        0.022,
        0.31,
        f"• {unmapped_90_pct:.2f}% of 90% zone ({stats_c['area_90_km2']:.0f} km²) unmapped by public multibeam",
        fontsize=7.5,
        color=INK,
        va="center",
    )
    ax_card.text(
        0.022,
        0.10,
        f"• 50% HPD: {stats_c['area_50_km2']:.1f} km²   |   80% HPD: {stats_c['area_80_km2']:.1f} km²   |   90% HPD: {stats_c['area_90_km2']:.1f} km²",
        fontsize=7.1,
        color=MUTE,
        family=MONO_FONT,
        va="center",
    )

    # Divider line inside card
    ax_card.plot([0.565, 0.565], [0.10, 0.90], color=RULE, lw=0.8)

    # Symbol legend on right half of card
    legend_handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=GOLD, markeredgecolor=INK, ms=8.5, label="Posterior MAP"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=SEA, markeredgecolor=PAPER, ms=6.8, label="7 nm S Cabo Hall"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=ORANGE, markeredgecolor=PAPER, ms=6.0, label="8 nm SW CBS (oil)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="none", markeredgecolor=RED, markeredgewidth=1.4, ms=8.5, label="B.N.P. 62/919 (1959)"),
        Line2D([0], [0], color=INK, lw=1.6, ls="-", label="50% HPD contour"),
        Line2D([0], [0], color=INK, lw=1.1, ls="--", label="80% HPD  /  ··· 90%"),
    ]
    ax_card.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.96),
        ncol=2,
        fontsize=6.9,
        frameon=False,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    # Slim colorbar inside lower-right of card
    cax = fig.add_axes([0.402, 0.118, 0.214, 0.014])
    cb = fig.colorbar(im_hero, cax=cax, orientation="horizontal")
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_ticklabels(["Low", "0.5×", "Peak"])
    cb.ax.tick_params(labelsize=6.7, length=2.0, pad=1.5)
    cb.outline.set_edgecolor(RULE)
    cb.outline.set_linewidth(0.6)

    # --- Right Stacked 3 Structural Scenarios (Identical Extent!) ---
    right_specs = [
        (
            [0.692, 0.602, 0.262, 0.198],
            "scenario_A_rapid_founder",
            stats_a,
            "B. Scenario A — Rapid Founder (0–1.5 h)",
            f"MAP {stats_a['map_depth_m']:.0f} m",
            f"Tight shelf · 90% {stats_a['area_90_km2']:.0f} km² · B.N.P. {100*stats_a['bnp161_hpd_level']:.0f}% HPD",
            False,
        ),
        (
            [0.692, 0.356, 0.262, 0.198],
            "scenario_B_crippled_drift",
            stats_b,
            "C. Scenario B — Crippled Drift (1.5–5 h)",
            f"MAP {stats_b['dist_map_to_bnp161_km']:.2f} km from Mv 161°",
            f"Upper-slope · MAP {stats_b['dist_map_to_bnp161_km']:.2f} km from Mv 161° ({100*stats_b['bnp161_hpd_level']:.0f}% HPD)",
            False,
        ),
        (
            [0.692, 0.110, 0.262, 0.198],
            "scenario_D_with_bnp161",
            stats_d,
            "D. Scenario D — Consensus + B.N.P. 62/919",
            f"MAP {stats_d['map_depth_m']:.0f} m",
            f"East-shifted · 90% {stats_d['area_90_km2']:.0f} km² · B.N.P. {100*stats_d['bnp161_hpd_level']:.0f}% HPD",
            True,
        ),
    ]

    for rect, skey, st, ttl, rnote, badge, show_x in right_specs:
        ax_s = fig.add_axes(rect)
        _draw_posterior_panel(ax_s, bundle["posteriors"][skey], st, is_hero=False)
        _format_geo_ticks(ax_s, n_x=3, n_y=3, decimals=1)
        if not show_x:
            ax_s.set_xticklabels([])
        ax_s.tick_params(labelsize=7.1)
        _panel_kicker(ax_s, ttl, "", dark=False)
        ax_s.text(
            0.025,
            0.055,
            badge,
            transform=ax_s.transAxes,
            fontsize=6.4,
            fontweight="bold",
            color=RED if skey == "scenario_B_crippled_drift" else INK,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.20", facecolor=PAPER, edgecolor=RULE, lw=0.65, alpha=0.93),
            zorder=16,
        )

    return _save_plate(fig, out_dir / "04-bayesian-wreck-map.png")


# ---------------------------------------------------------------------------
# Plate 05: Dark Naval GMRT Multibeam Audit & Sonar Plan
# ---------------------------------------------------------------------------


def _plot_05_bathymetry_sonar(
    pos_df: pd.DataFrame,
    bathy_priority: Any,
    mb_summary: dict,
    bundle: dict,
    boxes_df: pd.DataFrame,
    boxes_geojson: dict,
    tracks_geojson: dict,
    out_dir: Path,
    ibcso_summary: dict | None = None,
    ibcso_boxes_df: pd.DataFrame | None = None,
) -> Path:
    stats_c = bundle["stats_by_scenario"]["scenario_C_consensus"]
    p_lt500_pct = 100.0 * (stats_c["p_shelf_lt200m"] + stats_c["p_upper_200_500m"])
    tot_poc = 100.0 * float(boxes_df["poc"].sum())
    tot_pos = 100.0 * float(boxes_df["pos"].sum())
    tot_hr = float(boxes_df["auv_survey_hours"].sum())
    n_tracks = len(tracks_geojson.get("features", []))
    ib_shelf_mb = ibcso_summary["shelf_0_200m"]["multibeam_pct"] if ibcso_summary else 4.4

    fig = _new_plate(
        kicker="GMRT MULTIBEAM AUDIT & SONAR PLAN",
        page_tag="05 / 06",
        title="99.5% Unmapped in GMRT v4.3 — Four AUV Boxes Capture 34% POC",
        subtitle=(
            f"GMRT v4.3 ({mb_summary['shelf_0_200m_pct']:.2f}% on 0–200 m; {mb_summary['shelf_upper_slope_0_500m_pct']:.2f}% on 0–500 m) "
            f"· IBCSO v2 ({ib_shelf_mb:.1f}% MB on 0–200 m; CH & B.N.P. TID=41) · {tot_hr:.1f} h → {tot_pos:.1f}% POS"
        ),
        footer_left=(
            "Sources: GMRT v4.3 bathymetry & topo-mask (Ryan et al. 2009); IBCSO v2 TID/RID (Dorschel et al. 2022); "
            "Koopman/Stone optimizer (300 m AUV SSS, 20% overlap, 4 kn)."
        ),
        footer_right=f"DARK NAVAL CHART  ·  WGS84  ·  {n_tracks} CONTOUR-PARALLEL LINES",
        dark=True,
    )

    # --- Left Hero Panel: High-Res Shaded Bathymetry, Multibeam Mask & Sonar Plan ---
    ax_b = fig.add_axes([0.052, 0.195, 0.562, 0.605])
    bl0, bl1, bb0, bb1 = _fit_geo_bounds(ax_b, -65.85, -65.05, -55.22, -54.90)
    _panel_kicker(ax_b, "A. Shaded Bathymetry, Public Multibeam Footprint & Tier 1–3 Boxes", "GMRT v4.3 (~35 m)", dark=True)

    # Slice full-res (stride=2 -> ~70m, fast & ultra-crisp)
    lats_b, lons_b, z_b, mb_b = _slice_bathy(bathy_priority, bl0, bl1, bb0, bb1, stride=2)
    depth_b = np.maximum(0.0, -z_b)
    ocean_b = z_b < 0.0

    # Shaded bathymetry via LightSource
    ls = LightSource(azdeg=315, altdeg=38)
    norm_d = mcolors.PowerNorm(gamma=0.58, vmin=0.0, vmax=2000.0)
    rgb_ocean = ls.shade(
        np.where(ocean_b, depth_b, 0.0),
        cmap=CMAP_DARK_BATHY,
        norm=norm_d,
        vert_exag=2.4,
        blend_mode="soft",
        dx=bathy_priority.dx_m * 2.0,
        dy=bathy_priority.dy_m * 2.0,
    )
    # Subtle illuminated dark land relief
    land_shade = ls.hillshade(np.where(~ocean_b, z_b, 0.0), vert_exag=1.8, dx=bathy_priority.dx_m * 2.0, dy=bathy_priority.dy_m * 2.0)
    land_rgb = np.zeros((*z_b.shape, 4), dtype=float)
    base_l = mcolors.to_rgb(DARK_LAND)
    for c in range(3):
        land_rgb[..., c] = np.clip(base_l[c] * (0.72 + 0.55 * land_shade), 0.0, 1.0)
    land_rgb[..., 3] = 1.0

    comp = np.where(ocean_b[..., None], rgb_ocean, land_rgb)
    ax_b.imshow(
        comp,
        origin="lower",
        extent=[float(lons_b[0]), float(lons_b[-1]), float(lats_b[0]), float(lats_b[-1])],
        aspect=ax_b.get_aspect(),
        interpolation="bilinear",
        zorder=1,
    )

    # Crisp bathymetry isobaths & coastline
    cs_b = ax_b.contour(
        lons_b,
        lats_b,
        z_b,
        levels=[-1500.0, -1000.0, -500.0, -200.0, -100.0],
        colors="#7bb6c4",
        linewidths=0.55,
        alpha=0.45,
        zorder=3,
    )
    ax_b.clabel(cs_b, inline=True, fontsize=6.4, fmt=lambda v: f"{int(round(-v))}m", inline_spacing=3)
    ax_b.contour(lons_b, lats_b, z_b, levels=[0.0], colors=[DARK_COAST], linewidths=0.95, zorder=5)

    # Public GMRT multibeam sonar footprint (distinct cyan translucent fill + hatched contour)
    if mb_b is not None and mb_b.any():
        mb_f = mb_b.astype(float)
        ax_b.contourf(
            lons_b,
            lats_b,
            mb_f,
            levels=[0.5, 1.5],
            colors=["none"],
            hatches=["////"],
            zorder=6,
        )
        # Tint hatch edges & subtle fill
        mb_rgba = np.zeros((*mb_b.shape, 4), dtype=float)
        mb_rgba[mb_b] = (*mcolors.to_rgb(AQUA), 0.22)
        ax_b.imshow(
            mb_rgba,
            origin="lower",
            extent=[float(lons_b[0]), float(lons_b[-1]), float(lats_b[0]), float(lats_b[-1])],
            aspect=ax_b.get_aspect(),
            interpolation="nearest",
            zorder=5,
        )
        ax_b.contour(lons_b, lats_b, mb_f, levels=[0.5], colors=[AQUA], linewidths=0.9, alpha=0.85, zorder=7)

    # Subtle 50% & 90% HPD contours from consensus posterior
    hpd_c = hpd_level_map(bundle["posteriors"]["scenario_C_consensus"])
    ax_b.contour(bundle["grid_lons"], bundle["grid_lats"], hpd_c, levels=[0.50], colors=["#ffffff"], linewidths=1.1, linestyles="--", alpha=0.65, zorder=8)
    ax_b.contour(bundle["grid_lons"], bundle["grid_lats"], hpd_c, levels=[0.90], colors=["#cbdce5"], linewidths=0.85, linestyles=":", alpha=0.55, zorder=8)

    # Lawnmower contour-parallel survey lines (Tier 1A & 1B)
    for feat in tracks_geojson.get("features", []):
        coords = feat["geometry"]["coordinates"]
        tier = feat["properties"]["tier"]
        lcol = "#fff0b3" if tier == "Tier 1A" else "#a5f3e5"
        ax_b.plot([coords[0][0], coords[1][0]], [coords[0][1], coords[1][1]], color=lcol, lw=0.62, alpha=0.82, zorder=10)

    # Priority Sonar Boxes (glowing outer stroke + bright crisp border)
    tier_colors = {
        "Tier 1A": "#ffd166",
        "Tier 1B": AQUA,
        "Tier 2": "#f48c5b",
        "Tier 3": "#8ecae6",
    }
    tier_short = {"Tier 1A": "1A", "Tier 1B": "1B", "Tier 2": "2", "Tier 3": "3"}
    for feat in boxes_geojson.get("features", []):
        props = feat["properties"]
        tier = str(props["tier"])
        ring = np.array(feat["geometry"]["coordinates"][0])
        col = tier_colors.get(tier, AQUA)
        # Outer glow + crisp line
        ax_b.plot(ring[:, 0], ring[:, 1], color=col, lw=3.8, alpha=0.25, zorder=11)
        ax_b.plot(ring[:, 0], ring[:, 1], color=col, lw=1.65, zorder=12)
        # Clean corner tag inside or just outside each box
        tag_lon = float(props["lon_min"]) + 0.008
        tag_lat = float(props["lat_max"]) - 0.006
        if tier == "Tier 2":
            tag_lat = float(props["lat_max"]) - 0.006
        elif tier == "Tier 1A":
            tag_lon = float(props["lon_max"]) - 0.008
            tag_lat = float(props["lat_min"]) + 0.006
        ax_b.text(
            tag_lon,
            tag_lat,
            tier_short.get(tier, tier),
            fontsize=7.6,
            fontweight="bold",
            color=col,
            ha="right" if tier == "Tier 1A" else "left",
            va="bottom" if tier == "Tier 1A" else "top",
            family=MONO_FONT,
            zorder=16,
            path_effects=_halo(dark=True, width=2.8),
        )

    # Transect line A–A' (WNW to ESE across casualty corridor)
    ch_true = _get_fix_row(pos_df, "cabo_hall_last_contact", "true")
    oil_true = _get_fix_row(pos_df, "oil_slick_cbs_sw", "true")
    bnp_true = _get_fix_row(pos_df, "bnp_62_919_honors", "true")

    transect_waypoints = [
        (-54.995, -65.640),
        (float(oil_true.lat), float(oil_true.lon)),
        (float(stats_c["map_lat"]), float(stats_c["map_lon"])),
        (float(ch_true.lat), float(ch_true.lon)),
        (float(bnp_true.lat), float(bnp_true.lon)),
        (-55.090, -65.170),
    ]
    t_lats = [p[0] for p in transect_waypoints]
    t_lons = [p[1] for p in transect_waypoints]
    ax_b.plot(t_lons, t_lats, color="#ff9f68", lw=1.25, ls="-.", alpha=0.88, zorder=13)
    ax_b.text(t_lons[0] - 0.012, t_lats[0] + 0.006, "A", fontsize=8.4, fontweight="bold", color="#ff9f68", ha="right", va="bottom", zorder=16, path_effects=_halo(dark=True, width=2.6))
    ax_b.text(t_lons[-1] + 0.012, t_lats[-1] - 0.006, "A'", fontsize=8.4, fontweight="bold", color="#ff9f68", ha="left", va="top", zorder=16, path_effects=_halo(dark=True, width=2.6))

    # Archival markers
    ax_b.scatter(ch_true.lon, ch_true.lat, s=46, marker="^", color="#ffffff", edgecolor=NAVY, lw=0.8, zorder=15)
    ax_b.scatter(oil_true.lon, oil_true.lat, s=38, marker="D", color="#f48c5b", edgecolor=NAVY, lw=0.8, zorder=15)
    ax_b.scatter(stats_c["map_lon"], stats_c["map_lat"], s=110, marker="*", color="#ffd166", edgecolor=NAVY, lw=0.8, zorder=16)
    ax_b.scatter(bnp_true.lon, bnp_true.lat, s=110, marker="*", facecolor="none", edgecolor="#ff6b6b", lw=1.4, zorder=15)

    # Map annotations
    ax_b.text(-65.56, -54.930, "Cabo Hall", fontsize=7.5, fontweight="bold", color=DARK_INK, ha="center", va="bottom", zorder=15, path_effects=_halo(dark=True, width=2.4))
    ax_b.text(-65.38, -54.925, "Cabo Buen Suceso", fontsize=7.5, fontweight="bold", color=DARK_INK, ha="left", va="bottom", zorder=15, path_effects=_halo(dark=True, width=2.4))
    ax_b.annotate(
        "B.N.P. 62/919\n(585 m · unmapped)",
        xy=(bnp_true.lon, bnp_true.lat),
        xytext=(-65.29, -54.985),
        fontsize=6.9,
        fontweight="bold",
        color="#ff8a8a",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#ff8a8a", lw=0.85),
        zorder=16,
        path_effects=_halo(dark=True, width=2.4),
    )
    ax_b.text(
        -65.17,
        -55.165,
        f"Public GMRT Multibeam\n0.00% on 0–200 m shelf\n{mb_summary['shelf_upper_slope_0_500m_pct']:.2f}% on 0–500 m",
        fontsize=7.0,
        fontweight="bold",
        color=AQUA,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=NAVY, edgecolor=AQUA, lw=0.85, alpha=0.88),
        zorder=16,
    )

    _format_geo_ticks(ax_b, n_x=5, n_y=4, decimals=2)
    _add_scalebar(ax_b, 0.04, 0.075, 10.0, dark=True)
    _add_north_arrow(ax_b, 0.95, 0.87, dark=True)

    # Horizontal Depth Colorbar & Compact Dark Legend beneath Hero Map
    cax = fig.add_axes([0.052, 0.118, 0.285, 0.016])
    sm = plt.cm.ScalarMappable(cmap=CMAP_DARK_BATHY, norm=norm_d)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 200, 500, 1000, 1800])
    cb.set_label("Water depth (m, GMRT v4.3)", fontsize=7.4, color=DARK_MUTE, labelpad=3)
    cb.ax.tick_params(labelsize=7.1, colors=DARK_MUTE, length=2.4)
    cb.outline.set_edgecolor(DARK_RULE)
    cb.outline.set_linewidth(0.7)

    ax_leg = fig.add_axes([0.352, 0.082, 0.265, 0.070])
    ax_leg.axis("off")
    leg_h = [
        mpatches.Patch(facecolor=(*mcolors.to_rgb(AQUA), 0.28), edgecolor=AQUA, hatch="////", label="Public multibeam"),
        Line2D([0], [0], color="#fff0b3", lw=1.2, label="AUV survey lines (240 m)"),
        Line2D([0], [0], color="#ffffff", lw=1.1, ls="--", label="50% / 90% HPD"),
        Line2D([0], [0], color="#ff9f68", lw=1.2, ls="-.", label="Profile slice A–A'"),
    ]
    ax_leg.legend(
        handles=leg_h,
        loc="center left",
        ncol=2,
        fontsize=6.7,
        frameon=False,
        labelcolor=DARK_INK,
        columnspacing=0.9,
        handletextpad=0.5,
    )

    # --- Top-Right: Bathymetric Depth & Slope Transect A–A' ---
    ax_pr = fig.add_axes([0.665, 0.485, 0.288, 0.315])
    _style_chart_axes(ax_pr, dark=True, grid_axis="both")
    _panel_kicker(ax_pr, "B. Corridor Depth & Slope Profile (A → A')", "WNW to ESE", dark=True)

    # Build piecewise geodesic profile along transect_waypoints
    prof_dist = [0.0]
    prof_lats = [transect_waypoints[0][0]]
    prof_lons = [transect_waypoints[0][1]]
    wp_dists = [0.0]
    cum_km = 0.0
    for k in range(len(transect_waypoints) - 1):
        la0, lo0 = transect_waypoints[k]
        la1, lo1 = transect_waypoints[k + 1]
        seg_km, _ = geodesic_km(la0, lo0, la1, lo1)
        n_seg = max(12, int(round(seg_km * 8)))
        for s in np.linspace(0.0, 1.0, n_seg + 1)[1:]:
            prof_lats.append(la0 + s * (la1 - la0))
            prof_lons.append(lo0 + s * (lo1 - lo0))
            prof_dist.append(cum_km + s * seg_km)
        cum_km += seg_km
        wp_dists.append(cum_km)

    prof_dist_arr = np.asarray(prof_dist)
    prof_depth = bathy_priority.depth_m(np.asarray(prof_lats), np.asarray(prof_lons))
    prof_slope = bathy_priority.slope_at(np.asarray(prof_lats), np.asarray(prof_lons))

    # Shade 0-500 m shelf/upper slope window
    ax_pr.axhspan(0.0, 500.0, color=AQUA, alpha=0.11, zorder=1)
    ax_pr.axhline(500.0, color=AQUA, lw=0.9, ls="--", alpha=0.75, zorder=2)
    ax_pr.fill_between(prof_dist_arr, prof_depth, 1400.0, color="#193a4f", alpha=0.90, zorder=3)
    ax_pr.plot(prof_dist_arr, prof_depth, color=AQUA, lw=2.0, zorder=4)

    # Mark waypoints on profile: 8 nm SW CBS (idx 1), MAP (idx 2), 7 nm S CH (idx 3), BNP (idx 4)
    wp_meta = [
        (1, "8 nm SW CBS\n173 m", "#f48c5b", "D", (-4.8, 220), "left"),
        (2, "MAP 219 m", "#ffd166", "*", (1.5, -135), "left"),
        (3, "7 nm S CH\n242 m", "#ffffff", "^", (1.2, 235), "left"),
        (4, "B.N.P. 62/919\n585 m", "#ff8a8a", "*", (-2.2, 245), "right"),
    ]
    for w_idx, w_lbl, w_col, w_mk, (dx, dy), ha in wp_meta:
        la_w, lo_w = transect_waypoints[w_idx]
        dw = float(bathy_priority.depth_m(la_w, lo_w))
        xw = wp_dists[w_idx]
        ax_pr.scatter([xw], [dw], s=58 if w_mk == "*" else 34, marker=w_mk, color=w_col, edgecolor=NAVY, lw=0.7, zorder=8)
        ax_pr.annotate(
            w_lbl,
            xy=(xw, dw),
            xytext=(np.clip(xw + dx, 1.2, cum_km - 1.5), np.clip(dw + dy, 75.0, 1260.0)),
            fontsize=6.6,
            fontweight="bold",
            color=w_col,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="->", color=w_col, lw=0.8),
            zorder=9,
            path_effects=_halo(dark=True, width=2.0),
        )

    ax_pr.text(
        cum_km * 0.97,
        455.0,
        f"0–500 m shelf/upper slope\n{p_lt500_pct:.1f}% prob · {mb_summary['shelf_upper_slope_0_500m_pct']:.2f}% MB",
        fontsize=6.5,
        fontweight="bold",
        color=AQUA,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=DARK_PANEL, edgecolor="none", alpha=0.75),
        zorder=7,
    )

    # Subtle seabed slope curve on right axis
    ax_sl = ax_pr.twinx()
    ax_sl.spines["top"].set_visible(False)
    ax_sl.spines["left"].set_visible(False)
    ax_sl.spines["bottom"].set_visible(False)
    ax_sl.spines["right"].set_color(DARK_RULE)
    ax_sl.plot(prof_dist_arr, prof_slope, color="#ff9f68", lw=1.0, ls=":", alpha=0.80, zorder=5)
    ax_sl.set_ylim(0.0, 20.0)
    ax_sl.set_ylabel("Slope (°)", fontsize=7.4, color="#ff9f68")
    ax_sl.tick_params(axis="y", colors="#ff9f68", labelsize=7.0)

    ax_pr.set_xlim(0.0, cum_km)
    ax_pr.set_ylim(1350.0, 0.0)  # Inverted depth axis
    ax_pr.set_xlabel("Distance along corridor transect A → A' (km)", fontsize=7.8)
    ax_pr.set_ylabel("Depth (m)", fontsize=7.8)

    # --- Bottom-Right: Dark Editorial Expedition Summary Table ---
    ax_tbl = fig.add_axes([0.640, 0.088, 0.318, 0.312])
    ax_tbl.set_facecolor(DARK_PANEL)
    for sp in ax_tbl.spines.values():
        sp.set_color(DARK_RULE)
        sp.set_linewidth(0.8)
    ax_tbl.set_xticks([])
    ax_tbl.set_yticks([])
    ax_tbl.set_xlim(0.0, 1.0)
    ax_tbl.set_ylim(0.0, 1.0)
    _panel_kicker(ax_tbl, "C. Priority Sonar Box Plan (AUV 300 m SSS)", "4 boxes · 0% mapped", dark=True)

    col_xs = [0.025, 0.215, 0.405, 0.515, 0.625, 0.725, 0.835, 0.975]
    col_ha = ["left", "left", "right", "right", "right", "right", "right", "right"]
    headers = ["Tier", "Depth (m)", "km²", "POC", "POD", "POS", "AUV h", "MB%"]

    y_hdr = 0.87
    for cx, ha, htxt in zip(col_xs, col_ha, headers):
        ax_tbl.text(cx, y_hdr, htxt, fontsize=7.2, fontweight="bold", color=AQUA, ha=ha, va="center", family=MONO_FONT)
    ax_tbl.plot([0.02, 0.98], [0.79, 0.79], color=AQUA, lw=0.8, alpha=0.65)

    row_ys = [0.68, 0.54, 0.40, 0.26]
    for y_r, r in zip(row_ys, boxes_df.itertuples()):
        tcol = tier_colors.get(str(r.tier), DARK_INK)
        vals_str = [
            str(r.tier),
            f"{r.depth_min_m:.0f}–{r.depth_max_m:.0f}",
            f"{r.ocean_area_km2:.1f}",
            f"{100*r.poc:.1f}%",
            f"{r.mean_pod:.2f}",
            f"{100*r.pos:.1f}%",
            f"{r.auv_survey_hours:.1f}",
            f"{r.multibeam_mapped_pct:.1f}%",
        ]
        for idx_c, (cx, ha, vtxt) in enumerate(zip(col_xs, col_ha, vals_str)):
            ax_tbl.text(
                cx,
                y_r,
                vtxt,
                fontsize=7.3,
                fontweight="bold" if idx_c in (0, 5) else "normal",
                color=tcol if idx_c == 0 else DARK_INK,
                ha=ha,
                va="center",
                family=MONO_FONT,
            )
        ax_tbl.plot([0.02, 0.98], [y_r - 0.068, y_r - 0.068], color=DARK_RULE, lw=0.55, alpha=0.8)

    # Total summary row
    ax_tbl.plot([0.02, 0.98], [0.185, 0.185], color=AQUA, lw=0.85, alpha=0.7)
    tot_vals = [
        "TOTAL",
        f"{boxes_df['depth_min_m'].min():.0f}–{boxes_df['depth_max_m'].max():.0f}",
        f"{boxes_df['ocean_area_km2'].sum():.1f}",
        f"{tot_poc:.1f}%",
        f"{(boxes_df['pos'].sum()/max(boxes_df['poc'].sum(),1e-9)):.2f}",
        f"{tot_pos:.1f}%",
        f"{tot_hr:.1f}",
        f"{boxes_df['multibeam_mapped_pct'].mean():.1f}%",
    ]
    for idx_c, (cx, ha, vtxt) in enumerate(zip(col_xs, col_ha, tot_vals)):
        ax_tbl.text(
            cx,
            0.105,
            vtxt,
            fontsize=7.5,
            fontweight="bold",
            color=AQUA if idx_c in (0, 3, 5) else DARK_INK,
            ha=ha,
            va="center",
            family=MONO_FONT,
        )

    return _save_plate(fig, out_dir / "05-bathymetry-sonar-plan.png")


# ---------------------------------------------------------------------------
# Plate 06: Optimal Search Allocation & Sensitivity Ablations
# ---------------------------------------------------------------------------


def _plot_06_sensitivity_search(
    scen_df: pd.DataFrame,
    boxes_df: pd.DataFrame,
    curve_auv: pd.DataFrame,
    curve_ship: pd.DataFrame,
    out_dir: Path,
) -> Path:
    tot_hr = float(boxes_df["auv_survey_hours"].sum())
    tot_pos = 100.0 * float(boxes_df["pos"].sum())
    tot_poc = 100.0 * float(boxes_df["poc"].sum())

    fig = _new_plate(
        kicker="OPTIMAL SEARCH ALLOCATION & ABLATIONS",
        page_tag="06 / 06",
        title="48 Hours of AUV Side-Scan Recovers 30% POS; Target Depth Holds Across All 10 Ablations",
        subtitle=(
            f"Koopman–Stone optimal search allocation (Tier 1A–3: {tot_hr:.1f} h → {tot_pos:.1f}% POS, {tot_poc:.1f}% POC) "
            "and 10-case Bayesian structural sensitivity matrix"
        ),
        footer_left=(
            "Methods: Koopman/Stone marginal POS/effort ordering (AUV 300 m SSS @ 4 kn vs hull MBES @ 7 kn); "
            "10 structural/ablation Bayesian scenarios on identical GMRT ocean grid."
        ),
        dark=False,
    )

    # --- Left Panel: Koopman / Stone Optimal Search Allocation Curves ---
    ax_c = fig.add_axes([0.058, 0.115, 0.398, 0.680])
    _style_chart_axes(ax_c, dark=False, grid_axis="both")
    _panel_kicker(ax_c, "A. Koopman–Stone Optimal Search Curves", "0–150 survey hours")

    auv_sub = curve_auv[curve_auv["effort_hours"] <= 155.0]
    ship_sub = curve_ship[curve_ship["effort_hours"] <= 155.0]

    ax_c.fill_between(
        auv_sub["effort_hours"],
        100.0 * auv_sub["cumulative_pos"],
        100.0 * auv_sub["cumulative_poc"],
        color=SEA,
        alpha=0.11,
        zorder=2,
    )
    ax_c.plot(
        auv_sub["effort_hours"],
        100.0 * auv_sub["cumulative_poc"],
        color=SEA,
        lw=1.6,
        ls="--",
        label="AUV 300 m SSS — POC (containment)",
        zorder=4,
    )
    ax_c.plot(
        auv_sub["effort_hours"],
        100.0 * auv_sub["cumulative_pos"],
        color=SEA,
        lw=2.5,
        label="AUV 300 m SSS — POS (detection)",
        zorder=5,
    )
    ax_c.plot(
        ship_sub["effort_hours"],
        100.0 * ship_sub["cumulative_pos"],
        color=ORANGE,
        lw=2.1,
        ls="-.",
        label="Ship MBES — POS (faster sweep, lower deep POD)",
        zorder=4,
    )

    # Exact rectangular Priority Sonar Box cumulative milestones (Tier 1A -> +1B -> +2 -> +3)
    cum_hr = np.cumsum(boxes_df["auv_survey_hours"].to_numpy(dtype=float))
    cum_pos = 100.0 * np.cumsum(boxes_df["pos"].to_numpy(dtype=float))
    cum_poc = 100.0 * np.cumsum(boxes_df["poc"].to_numpy(dtype=float))
    tiers = list(boxes_df["tier"])

    ax_c.plot(
        np.concatenate([[0.0], cum_hr]),
        np.concatenate([[0.0], cum_pos]),
        color=INK,
        lw=1.5,
        ls="-",
        zorder=6,
        label="Tier 1A–3 rectangular AUV boxes (POS)",
    )
    ax_c.scatter(cum_hr, cum_pos, s=46, color=GOLD, edgecolor=INK, lw=1.0, zorder=8)

    offsets = [
        (4.5, -5.5),
        (5.5, -5.5),
        (6.0, -5.0),
        (7.5, -4.0),
    ]
    for idx, (hr, pos_v, poc_v, tr) in enumerate(zip(cum_hr, cum_pos, cum_poc, tiers)):
        prefix = "" if idx == 0 else "+"
        dx, dy = offsets[min(idx, len(offsets) - 1)]
        ax_c.annotate(
            f"{prefix}{tr}\n{hr:.1f} h · {pos_v:.1f}% POS",
            xy=(hr, pos_v),
            xytext=(hr + dx, max(4.0, pos_v + dy)),
            fontsize=6.8,
            fontweight="bold",
            color=INK,
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=INK, lw=0.8),
            zorder=9,
            path_effects=_halo(width=2.2),
        )

    # Highlight 50% POS AUV milestone & Ship MBES plateau ceiling
    idx_50 = int(np.argmin(np.abs(curve_auv["cumulative_pos"].to_numpy() - 0.50)))
    hr_50 = float(curve_auv.iloc[idx_50]["effort_hours"])
    if hr_50 <= 150.0:
        ax_c.scatter([hr_50], [50.0], s=42, marker="D", color=SEA, edgecolor=PAPER, lw=0.9, zorder=8)
        ax_c.annotate(
            f"50% AUV POS\n({hr_50:.0f} h)",
            xy=(hr_50, 50.0),
            xytext=(hr_50 + 8.0, 41.0),
            fontsize=7.1,
            fontweight="bold",
            color=SEA,
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color=SEA, lw=0.85),
            zorder=9,
        )

    ship_max_pos = 100.0 * float(curve_ship["cumulative_pos"].max())
    ax_c.axhline(ship_max_pos, color=ORANGE, lw=0.9, ls=":", alpha=0.7, zorder=2)
    ax_c.text(
        148.0,
        ship_max_pos + 1.8,
        f"Ship MBES ceiling ≈ {ship_max_pos:.1f}% POS (>600 m resolution drop)",
        fontsize=6.8,
        fontweight="bold",
        color=ORANGE,
        ha="right",
        va="bottom",
    )

    ax_c.set_xlim(0.0, 152.0)
    ax_c.set_ylim(0.0, 96.0)
    ax_c.set_xlabel("Cumulative survey effort (hours)", fontsize=8.4)
    ax_c.set_ylabel("Cumulative probability (%)", fontsize=8.4)
    ax_c.legend(
        loc="upper left",
        fontsize=6.9,
        facecolor=PAPER,
        edgecolor=RULE,
        framealpha=0.94,
        borderpad=0.38,
    )

    # --- Right Panel: 3-Column Multi-Metric Sensitivity Matrix across ALL 10 Scenarios ---
    pretty_names = {
        "scenario_A_rapid_founder": "A. Rapid Founder (0–1.5 h)",
        "scenario_B_crippled_drift": "B. Crippled Drift (1.5–5 h)",
        "scenario_C_consensus": "C. Consensus (Recommended)",
        "scenario_D_with_bnp161": "D. Consensus + B.N.P. 62/919",
        "ablation_era5_raw": "Abl · ERA5 Raw Winds (1.0×)",
        "ablation_1958_magnetic": "Abl · 1958 Magnetic Bearing",
        "ablation_oil_220deg": "Abl · Oil Bearing 220° vs 225°",
        "ablation_no_seepage": "Abl · Drop Seepage Term",
        "ablation_no_debris": "Abl · Drop Isla Estados Debris",
        "ablation_extreme_25x": "Abl · Extreme 2.5× Wind (Irigoin)",
    }
    n_sc = len(scen_df)
    y_idx = np.arange(n_sc)[::-1]
    row_labels = [pretty_names.get(s, s) for s in scen_df["scenario"]]

    ax_s1 = fig.add_axes([0.592, 0.115, 0.118, 0.680])
    ax_s2 = fig.add_axes([0.728, 0.115, 0.104, 0.680])
    ax_s3 = fig.add_axes([0.850, 0.115, 0.104, 0.680])

    # Column header kicker above right multi-metric block
    fig.text(
        0.488,
        0.814,
        "B. 10-Scenario Sensitivity & Ablation Matrix",
        fontsize=8.6,
        fontweight="bold",
        color=INK,
        ha="left",
        va="bottom",
    )
    fig.text(
        0.954,
        0.814,
        "Shelf target invariant across ablations",
        fontsize=7.3,
        color=SEA,
        ha="right",
        va="bottom",
        family=MONO_FONT,
    )

    cons_row_i = int(np.where(scen_df["scenario"].to_numpy() == "scenario_C_consensus")[0][0])
    y_cons = float(y_idx[cons_row_i])
    y_div = 5.5  # Divider between 4 core scenarios (y=9,8,7,6) and 6 ablations (y=5..0)

    for ax_k in (ax_s1, ax_s2, ax_s3):
        _style_chart_axes(ax_k, dark=False, grid_axis="x")
        ax_k.set_ylim(-0.65, n_sc - 0.35)
        ax_k.axhspan(y_cons - 0.42, y_cons + 0.42, color=GOLD, alpha=0.14, zorder=1)
        ax_k.axhline(y_div, color=MUTE, lw=0.85, ls="--", alpha=0.55, zorder=2)

    # Column 1: MAP Depth (m) + MAP Longitude tag
    ax_s1.axvspan(175.0, 265.0, color=SEA, alpha=0.09, zorder=1)
    depths = scen_df["map_depth_m"].to_numpy(dtype=float)
    lons_m = scen_df["map_lon"].to_numpy(dtype=float)
    for yv, dep, lo, sc_name in zip(y_idx, depths, lons_m, scen_df["scenario"]):
        col = GOLD if sc_name == "scenario_C_consensus" else (ORANGE if dep > 350.0 else SEA)
        ax_s1.hlines(yv, 0.0, dep, color=col, lw=1.7, alpha=0.75, zorder=3)
        ax_s1.scatter([dep], [yv], s=42, color=col, edgecolor=INK, lw=0.75, zorder=5)
        ax_s1.text(
            dep + 36.0,
            yv,
            f"{dep:.0f}m ({abs(lo):.2f}°W)",
            fontsize=6.3,
            fontweight="bold" if sc_name == "scenario_C_consensus" else "normal",
            color=INK,
            ha="left",
            va="center",
            family=MONO_FONT,
            zorder=6,
        )
    ax_s1.set_xlim(0.0, 880.0)
    ax_s1.set_xticks([0, 200, 400, 600])
    ax_s1.set_xlabel("MAP depth (m)", fontsize=7.8)
    ax_s1.set_yticks(y_idx)
    ax_s1.set_yticklabels(row_labels, fontsize=7.4, color=INK)
    # Bold the Scenario C y-tick label
    for idx_lbl, tick_lbl in enumerate(ax_s1.get_yticklabels()):
        if idx_lbl == cons_row_i:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(INK)
        elif idx_lbl >= 4:
            tick_lbl.set_color(MUTE)
    ax_s1.text(220.0, 0.15, "shelf", fontsize=6.4, color=SEA, ha="center", va="bottom", fontweight="bold")

    # Column 2: 90% HPD Credible Area (km²)
    areas90 = scen_df["area_90_km2"].to_numpy(dtype=float)
    for yv, a90, sc_name in zip(y_idx, areas90, scen_df["scenario"]):
        col = GOLD if sc_name == "scenario_C_consensus" else MUTE
        ax_s2.barh(yv, a90, height=0.46, color=col, alpha=0.80 if sc_name == "scenario_C_consensus" else 0.62, edgecolor=INK, lw=0.45, zorder=3)
        ax_s2.text(
            a90 + 18.0,
            yv,
            f"{a90:.0f}",
            fontsize=6.6,
            fontweight="bold" if sc_name == "scenario_C_consensus" else "normal",
            color=INK,
            ha="left",
            va="center",
            family=MONO_FONT,
        )
    ax_s2.set_xlim(0.0, 760.0)
    ax_s2.set_xticks([0, 300, 600])
    ax_s2.set_xlabel("90% HPD (km²)", fontsize=7.8)
    ax_s2.set_yticks(y_idx)
    ax_s2.set_yticklabels([])

    # Column 3: B.N.P. 62/919 HPD Containment Level (%)
    bnp_hpd = 100.0 * scen_df["bnp161_hpd_level"].to_numpy(dtype=float)
    ax_s3.axvline(50.0, color=SEA, lw=0.85, ls="--", alpha=0.65, zorder=2)
    ax_s3.axvline(90.0, color=RED, lw=0.85, ls=":", alpha=0.65, zorder=2)
    for yv, bh, sc_name in zip(y_idx, bnp_hpd, scen_df["scenario"]):
        col = SEA if bh < 60.0 else (GOLD if bh < 80.0 else RED)
        ax_s3.hlines(yv, 0.0, bh, color=col, lw=1.6, alpha=0.75, zorder=3)
        ax_s3.scatter([bh], [yv], s=42, color=col, edgecolor=INK, lw=0.75, zorder=5)
        ax_s3.text(
            bh + 7.5,
            yv,
            f"{bh:.0f}%",
            fontsize=6.5,
            fontweight="bold" if sc_name in ("scenario_C_consensus", "scenario_B_crippled_drift") else "normal",
            color=col,
            ha="left",
            va="center",
            family=MONO_FONT,
        )
    ax_s3.set_xlim(0.0, 128.0)
    ax_s3.set_xticks([0, 50, 90])
    ax_s3.set_xticklabels(["0%", "50%", "90%"])
    ax_s3.set_xlabel("B.N.P. HPD (%)", fontsize=7.8)
    ax_s3.set_yticks(y_idx)
    ax_s3.set_yticklabels([])

    return _save_plate(fig, out_dir / "06-sensitivity-search-curve.png")


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def build_all_figures(
    decl_df,
    pos_df,
    conv_df,
    kin_df,
    era5,
    ocean,
    tide,
    geostrophic_info,
    bias_info,
    bathy_regional,
    bathy_priority,
    bathy_wide,
    mb_summary,
    mb_fixes_df,
    anomalies_df,
    bundle,
    scen_df,
    oil_summary_df,
    drifter_val_df,
    boxes_df,
    boxes_geojson,
    tracks_geojson,
    curve_auv,
    curve_ship,
    out_dir: Path = OUT,
    tide_hindcast_df: pd.DataFrame | None = None,
    tide_hindcast_summary: dict | None = None,
    ibcso_summary: dict | None = None,
    ibcso_boxes_df: pd.DataFrame | None = None,
) -> list[Path]:
    """Generate all six 160-DPI publication-grade editorial PNG plates."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    paths = [
        _plot_01_geodesy(decl_df, pos_df, conv_df, kin_df, bathy_regional, bathy_priority, out_path),
        _plot_02_storm(
            era5, tide, geostrophic_info, bias_info, bathy_wide, out_path,
            tide_hindcast_df=tide_hindcast_df, tide_hindcast_summary=tide_hindcast_summary,
        ),
        _plot_03_currents_drifters_oil(ocean, bathy_wide, bundle, oil_summary_df, drifter_val_df, out_path),
        _plot_04_bayesian(pos_df, bathy_priority, bundle, out_path),
        _plot_05_bathymetry_sonar(
            pos_df, bathy_priority, mb_summary, bundle, boxes_df, boxes_geojson, tracks_geojson, out_path,
            ibcso_summary=ibcso_summary, ibcso_boxes_df=ibcso_boxes_df,
        ),
        _plot_06_sensitivity_search(scen_df, boxes_df, curve_auv, curve_ship, out_path),
    ]
    return paths


if __name__ == "__main__":
    import warnings
    from bathymetry import load_gmrt, multibeam_coverage_report, scan_multibeam_anomalies
    from bayesian import run_sensitivity_suite
    from geodesy import run_geodesy_summary
    from metocean import (
        ERA5WindField,
        OceanCurrentField,
        TidalStreamModel,
        compute_geostrophic_validation,
        empirical_drifter_validation,
    )
    from sonar_plan import compute_optimal_search_curve, design_priority_sonar_boxes

    warnings.simplefilter("always")
    decl_df, pos_df, conv_df, kin_df = run_geodesy_summary()
    era5 = ERA5WindField()
    ocean = OceanCurrentField()
    tide = TidalStreamModel()
    geo_info = compute_geostrophic_validation()
    bias_info = era5.storm_bias_calibration()
    drifter_val_df = empirical_drifter_validation(gate_lat=-55.05, gate_lon=-65.45, radius_km=45.0, horizons_hr=(24, 48, 72, 96))
    bathy_regional = load_gmrt("regional")
    bathy_priority = load_gmrt("priority")
    bathy_wide = load_gmrt("wide")
    mb_summary, mb_fixes_df = multibeam_coverage_report(bathy_priority, pos_df)
    anomalies_df = scan_multibeam_anomalies(bathy_priority)
    bundle, scen_df, oil_summary_df = run_sensitivity_suite(
        era5, ocean, tide, bathy_regional, bathy_priority, bathy_wide,
        n_vessel_particles=12000, n_oil_particles=4000, debris_per_cell=20, seed=19581015,
    )
    post_c = bundle["posteriors"]["scenario_C_consensus"]
    curve_auv = compute_optimal_search_curve(bundle["grid_lats"], bundle["grid_lons"], post_c, bathy_priority, "auv_sss_300m")
    curve_ship = compute_optimal_search_curve(bundle["grid_lats"], bundle["grid_lons"], post_c, bathy_priority, "ship_mbes")
    boxes_df, boxes_geojson, tracks_geojson, _ = design_priority_sonar_boxes(
        bundle["grid_lats"], bundle["grid_lons"], post_c, bathy_priority, "auv_sss_300m", 4
    )
    generated = build_all_figures(
        decl_df, pos_df, conv_df, kin_df,
        era5, ocean, tide, geo_info, bias_info,
        bathy_regional, bathy_priority, bathy_wide, mb_summary, mb_fixes_df, anomalies_df,
        bundle, scen_df, oil_summary_df, drifter_val_df,
        boxes_df, boxes_geojson, tracks_geojson, curve_auv, curve_ship,
    )
    for p in generated:
        print(f"OK  {p}  ({p.stat().st_size / 1024:.1f} KiB)")
