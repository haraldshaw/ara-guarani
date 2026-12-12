"""Generate a self-contained interactive HTML tactical map for the ARA Guaraní (1958) search plan.

Uses Leaflet (loaded via unpkg CDN when online; displays a clear offline fallback notice
directing the reader to the embedded priority box table and static plates in `figures/` when
opened completely offline), with toggleable layers:
- Bayesian Consensus Posterior (50% / 80% / 90% HPD polygons + heatmap image overlay)
- Scenario A (Rapid Founder), Scenario B (Crippled Drift), Scenario D (+ B.N.P. 62/919)
- Real GMRT Bathymetry Isobaths (50, 100, 200, 500, 1000 m) & Public Multibeam Coverage Footprint
- Priority Sonar Search Boxes (Tier 1A, 1B, 2, 3) & Tier 1 Contour-Parallel Survey Tracklines
- Archival Fixes (Isla Nueva, Cabo Hall, Cabo Buen Suceso oil slick, B.N.P. 62/919)
- Real NOAA GDP Satellite Drifter Trajectories passing the Cabo Hall gate
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

try:
    from bathymetry import BathymetryGrid
    from bayesian import hpd_level_map
    from data_catalog import LANDMARKS
    from metocean import load_real_drifters
except ImportError:  # pragma: no cover
    from .bathymetry import BathymetryGrid
    from .bayesian import hpd_level_map
    from .data_catalog import LANDMARKS
    from .metocean import load_real_drifters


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
            # Decimate dense contours slightly to keep HTML light (< 2 MB)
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
    cmap_colors: list[tuple[float, str]],
    alpha_power: float = 0.72,
    mask: np.ndarray | None = None,
) -> str:
    """Render a 2D scalar array (ascending lat rows) into a transparent base64 PNG for Leaflet ImageOverlay."""
    arr = np.asarray(grid, dtype=np.float64)
    if mask is not None:
        arr = np.where(mask, arr, 0.0)
    mx = float(np.nanmax(arr)) if arr.size else 0.0
    norm = np.clip(arr / mx, 0.0, 1.0) if mx > 0 else np.zeros_like(arr)
    cmap = LinearSegmentedColormap.from_list("custom_heat", cmap_colors)
    # ImageOverlay expects row 0 = North (top), so flip vertically!
    rgba = cmap(norm[::-1, :])
    alpha = np.where(norm[::-1, :] > 0.015, np.power(norm[::-1, :], alpha_power) * 0.85, 0.0)
    rgba[..., 3] = alpha

    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _multibeam_mask_png(bathy_priority: BathymetryGrid) -> str:
    """Render real public GMRT multibeam coverage cells into a semi-transparent cyan PNG overlay."""
    mb = bathy_priority.multibeam_mask
    if mb is None:
        return ""
    # Downsample 4x for crisp lightweight PNG overlay (~400x540)
    sub = mb[::4, ::4][::-1, :]
    rgba = np.zeros(sub.shape + (4,), dtype=np.float32)
    rgba[sub] = [0.22, 0.86, 0.82, 0.48]
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _real_drifter_tracks_geojson(drifter_val_df: pd.DataFrame, max_tracks: int = 24) -> dict:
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
) -> Path:
    """Write interactive self-contained HTML tactical map to `out_path`."""
    grid_lats = bundle["grid_lats"]
    grid_lons = bundle["grid_lons"]
    post_c = bundle["posteriors"]["scenario_C_consensus"]
    post_a = bundle["posteriors"]["scenario_A_rapid_founder"]
    post_b = bundle["posteriors"]["scenario_B_crippled_drift"]
    post_d = bundle["posteriors"]["scenario_D_with_bnp161"]
    stats_c = bundle["stats_by_scenario"]["scenario_C_consensus"]
    stats_b = bundle["stats_by_scenario"]["scenario_B_crippled_drift"]
    n_drifters_96 = int((drifter_val_df["horizon_hr"] == 96).sum())
    gmrt_0_500_pct = float(mb_summary["shelf_upper_slope_0_500m_pct"]) if mb_summary else 0.48
    scen_b_dist_bnp_km = float(stats_b["dist_map_to_bnp161_km"])

    # Heatmaps as data URI PNGs
    heat_colors = [(0.0, "#0a2233"), (0.35, "#006961"), (0.70, "#e89a2c"), (1.0, "#af4230")]
    heat_c_uri = _grid_to_data_uri_png(post_c, heat_colors, alpha_power=0.62)
    heat_a_uri = _grid_to_data_uri_png(post_a, [(0.0, "#102b3d"), (0.5, "#2b8cbe"), (1.0, "#66e4cd")], alpha_power=0.65)
    heat_b_uri = _grid_to_data_uri_png(post_b, [(0.0, "#2b1630"), (0.5, "#c55a11"), (1.0, "#ffd166")], alpha_power=0.65)
    heat_d_uri = _grid_to_data_uri_png(post_d, [(0.0, "#240a14"), (0.5, "#a61c3c"), (1.0, "#ff9b85")], alpha_power=0.65)
    mb_uri = _multibeam_mask_png(bathy_priority)

    # HPD credible contours for consensus
    hpd_c = hpd_level_map(post_c)
    hpd_geo = _extract_contour_geojson(
        grid_lats, grid_lons, hpd_c, levels=[0.50, 0.80, 0.90],
        prop_name="hpd_level", labels={0.50: "50% HPD", 0.80: "80% HPD", 0.90: "90% HPD"},
    )

    # Bathymetry isobaths (downsampled 4x from priority grid for crisp lightweight lines)
    isobaths_geo = _extract_contour_geojson(
        bathy_priority.lats[::4], bathy_priority.lons[::4], bathy_priority.z_m[::4, ::4],
        levels=[-1000.0, -500.0, -200.0, -100.0, -50.0, 0.0],
        prop_name="elevation_m",
        labels={-1000.0: "1000 m", -500.0: "500 m", -200.0: "200 m", -100.0: "100 m", -50.0: "50 m", 0.0: "Coast"},
    )

    # Archival fixes (True Nautical + Magnetic counterfactual for Cabo Hall)
    true_nm = pos_df[(pos_df["convention"] == "true") & (pos_df["mile_unit"] == "nautical")]
    mag_ch = pos_df[
        (pos_df["fix_key"] == "cabo_hall_last_contact")
        & (pos_df["convention"] == "1958_magnetic")
        & (pos_df["mile_unit"] == "nautical")
    ]
    fix_points = []
    for row in pd.concat([true_nm, mag_ch], ignore_index=True).itertuples():
        fix_points.append(
            {
                "key": row.fix_key,
                "label": row.label + (" (1958 Magnetic)" if "magnetic" in row.convention else " (True)"),
                "type": row.evidence_type,
                "convention": row.convention,
                "lat": round(float(row.lat), 5),
                "lon": round(float(row.lon), 5),
            }
        )
    # Add Consensus MAP point
    fix_points.append(
        {
            "key": "consensus_map",
            "label": f"Consensus Physics MAP ({stats_c['map_depth_m']:.0f} m depth)",
            "type": "map_peak",
            "convention": "posterior",
            "lat": round(float(stats_c["map_lat"]), 5),
            "lon": round(float(stats_c["map_lon"]), 5),
        }
    )

    landmarks_list = [
        {"name": lm.name, "lat": round(lm.lat, 5), "lon": round(lm.lon, 5), "role": lm.role}
        for k, lm in LANDMARKS.items()
        if k in ("isla_nueva_center", "cabo_san_pio", "bahia_aguirre", "cabo_hall", "bahia_valentin",
                 "cabo_buen_suceso", "bahia_buen_suceso", "estrecho_le_maire", "bahia_franklin", "isla_de_los_estados_e")
    ]

    drifters_geo = _real_drifter_tracks_geojson(drifter_val_df, max_tracks=22)

    # Build box table rows HTML
    box_rows_html = []
    for r in boxes_df.itertuples():
        box_rows_html.append(
            f"<tr><td><b>{r.tier}</b></td>"
            f"<td>{r.center_lat:.4f}°, {r.center_lon:.4f}°</td>"
            f"<td>{r.depth_min_m:.0f}–{r.depth_max_m:.0f} m (med {r.depth_median_m:.0f})</td>"
            f"<td>{r.ocean_area_km2:.1f} km²</td>"
            f"<td>{100*r.poc:.1f}%</td>"
            f"<td>{100*r.pos:.1f}%</td>"
            f"<td>{r.auv_survey_hours:.1f} h</td>"
            f"<td>{r.multibeam_mapped_pct:.1f}%</td></tr>"
        )

    payload = {
        "postBounds": [[float(grid_lats[0]), float(grid_lons[0])], [float(grid_lats[-1]), float(grid_lons[-1])]],
        "bathyBounds": [
            [float(bathy_priority.lats[0]), float(bathy_priority.lons[0])],
            [float(bathy_priority.lats[-1]), float(bathy_priority.lons[-1])],
        ],
        "heatC": heat_c_uri,
        "heatA": heat_a_uri,
        "heatB": heat_b_uri,
        "heatD": heat_d_uri,
        "mbMask": mb_uri,
        "hpd": hpd_geo,
        "isobaths": isobaths_geo,
        "boxes": boxes_geojson,
        "tracks": tracks_geojson,
        "drifters": drifters_geo,
        "fixes": fix_points,
        "landmarks": landmarks_list,
    }

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ARA Guaraní (R-7, 1958) · Mapa Táctico Bayesiano y Plan de Sonar</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0a2233; color: #f4f5ec; display: flex; flex-direction: column; height: 100vh;
    }}
    header {{
      padding: 10px 18px; background: #071926; border-bottom: 1px solid #234154;
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    }}
    header h1 {{ margin: 0; font-size: 16px; letter-spacing: 0.4px; color: #66e4cd; }}
    header .sub {{ font-size: 12px; color: #b4c9d2; }}
    .main {{ display: flex; flex: 1; min-height: 0; }}
    #map {{ flex: 1; background: #0d2b3e; min-height: 400px; }}
    aside {{
      width: 390px; max-width: 42vw; background: #0b2131; border-left: 1px solid #234154;
      overflow-y: auto; padding: 14px 16px; font-size: 12.5px; line-height: 1.45;
    }}
    aside h2 {{ font-size: 13px; text-transform: uppercase; letter-spacing: 0.8px; color: #66e4cd; margin: 14px 0 6px; border-bottom: 1px solid #1e3b4e; padding-bottom: 4px; }}
    .kpi-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }}
    .kpi {{ background: #102d42; border: 1px solid #1f445c; border-radius: 6px; padding: 8px 10px; }}
    .kpi .v {{ font-size: 16px; font-weight: 700; color: #ffa374; }}
    .kpi .k {{ font-size: 11px; color: #b4c9d2; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 6px; }}
    th, td {{ border-bottom: 1px solid #1e3b4e; padding: 5px 4px; text-align: left; }}
    th {{ color: #66e4cd; font-weight: 600; }}
    .legend-item {{ display: flex; align-items: center; gap: 7px; margin: 4px 0; }}
    .swatch {{ width: 14px; height: 10px; border-radius: 2px; display: inline-block; }}
    .note {{ font-size: 11px; color: #9eb7c4; margin-top: 10px; }}
    @media (max-width: 900px) {{ .main {{ flex-direction: column; }} aside {{ width: 100%; max-width: 100%; max-height: 40vh; }} }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>ARA GUARANÍ (R-7) · RECONSTRUCCIÓN BAYESIANA Y PLAN DE SONAR (15 OCT 1958)</h1>
      <div class="sub">IGRF-14 · NOAA ISD 1958 (70 kn SW) · ERA5 · NOAA GDP ({n_drifters_96} boyas reales) · GMRT v4.3 multihaz</div>
    </div>
    <div class="sub">MAP Consenso: <b>{stats_c['map_lat']:.4f}°, {stats_c['map_lon']:.4f}°</b> ({stats_c['map_depth_m']:.0f} m)</div>
  </header>
  <div class="main">
    <div id="map"></div>
    <aside>
      <div class="kpi-grid">
        <div class="kpi"><div class="v">{stats_c['map_depth_m']:.0f} m</div><div class="k">Profundidad MAP (plataforma)</div></div>
        <div class="kpi"><div class="v">{100*(stats_c['p_shelf_lt200m']+stats_c['p_upper_200_500m']):.1f}%</div><div class="k">Probabilidad en &lt; 500 m</div></div>
        <div class="kpi"><div class="v">{stats_c['mb_mapped_90_pct']:.2f}%</div><div class="k">Zona 90% mapeada multihaz</div></div>
        <div class="kpi"><div class="v">{100*stats_c['bnp161_hpd_level']:.1f}% HPD</div><div class="k">Posición B.N.P. 62/919 (indep.)</div></div>
      </div>

      <h2>Cajas Prioritarias de Sonar (AUV 300 m)</h2>
      <table>
        <thead><tr><th>Tier</th><th>Centro</th><th>Prof.</th><th>Área</th><th>POC</th><th>POS</th><th>AUV</th><th>MB%</th></tr></thead>
        <tbody>{''.join(box_rows_html)}</tbody>
      </table>

      <h2>Referencias de Capas</h2>
      <div class="legend-item"><span class="swatch" style="background:#af4230;"></span> Posterior Bayesiano Consenso (independiente de Mv. 161°)</div>
      <div class="legend-item"><span class="swatch" style="background:#38dcd1; opacity:0.6;"></span> Cobertura real GMRT multihaz pública ({gmrt_0_500_pct:.2f}% en 0–500 m)</div>
      <div class="legend-item"><span class="swatch" style="border:2px solid #ffd166; background:transparent;"></span> Cajas prioritarias de sonar + líneas paralelas a isobatas</div>
      <div class="legend-item"><span class="swatch" style="background:#66e4cd;"></span> Boyas satelitales reales NOAA GDP (96 h desde Cabo Hall)</div>

      <h2>Validación sin Circularidad</h2>
      <p style="margin:4px 0;">El posterior Consenso usa exclusivamente el último contacto radial (7 mn S Cabo Hall), filtración de fueloil Bunker C (8 mn SW Cabo Buen Suceso), varamiento de restos en Isla de los Estados (<em>ARA Diaguita</em>, 19/10) y batimetría GMRT. La posición oficial de honores de 1959 (<b>B.N.P. 62/919, Mv. 161° / 6,5 mn</b>) cae de forma independiente dentro del contorno <b>{100*stats_c['bnp161_hpd_level']:.1f}% HPD</b> (y a {scen_b_dist_bnp_km:.2f} km del MAP del escenario de deriva averiada).</p>
      <div class="note">Haga clic sobre las cajas, hitos o trayectorias para ver metadatos exactos. Use el selector de capas (arriba a la derecha) para alternar Escenarios A/B/C/D, batimetría, multihaz y boyas reales.</div>
    </aside>
  </div>

  <script>const DATA = {json.dumps(payload, separators=(",", ":"))};</script>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <script>
    if (typeof L !== 'undefined') {{
      const map = L.map('map', {{ center: [-55.05, -65.45], zoom: 10, preferCanvas: true }});
      const darkBase = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
        attribution: '&copy; OpenStreetMap &copy; CARTO | GMRT v4.3 | NOAA GDP & ISD 1958', maxZoom: 16
      }}).addTo(map);
      const esriOcean = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{{z}}/{{y}}/{{x}}', {{
        attribution: 'Tiles &copy; Esri Ocean', maxZoom: 13
      }});

      const heatC = L.imageOverlay(DATA.heatC, DATA.postBounds, {{ opacity: 0.85 }}).addTo(map);
      const heatA = L.imageOverlay(DATA.heatA, DATA.postBounds, {{ opacity: 0.78 }});
      const heatB = L.imageOverlay(DATA.heatB, DATA.postBounds, {{ opacity: 0.78 }});
      const heatD = L.imageOverlay(DATA.heatD, DATA.postBounds, {{ opacity: 0.78 }});
      const mbLayer = L.imageOverlay(DATA.mbMask, DATA.bathyBounds, {{ opacity: 0.85 }}).addTo(map);

      const hpdLayer = L.geoJSON(DATA.hpd, {{
        style: f => ({{
          color: f.properties.hpd_level <= 0.51 ? '#ffeb99' : (f.properties.hpd_level <= 0.81 ? '#ffa374' : '#ffffff'),
          weight: f.properties.hpd_level <= 0.51 ? 2.2 : 1.3,
          dashArray: f.properties.hpd_level <= 0.51 ? null : '5 4',
          opacity: 0.9
        }}),
        onEachFeature: (f, l) => l.bindTooltip(f.properties.label)
      }}).addTo(map);

      const isobathLayer = L.geoJSON(DATA.isobaths, {{
        style: f => ({{
          color: f.properties.elevation_m === 0 ? '#d9cbb3' : (f.properties.elevation_m === -200 ? '#66e4cd' : '#4a7a96'),
          weight: f.properties.elevation_m === 0 ? 1.8 : (f.properties.elevation_m === -200 ? 1.4 : 0.8),
          opacity: f.properties.elevation_m === 0 ? 0.95 : 0.65
        }}),
        onEachFeature: (f, l) => l.bindTooltip('Isobata ' + f.properties.label)
      }}).addTo(map);

      const boxColors = {{ 'Tier 1A': '#ffd166', 'Tier 1B': '#ff9f1c', 'Tier 2': '#66e4cd', 'Tier 3': '#8ecae6' }};
      const boxLayer = L.geoJSON(DATA.boxes, {{
        style: f => ({{
          color: boxColors[f.properties.tier] || '#ffffff',
          weight: f.properties.tier.startsWith('Tier 1') ? 2.6 : 1.8,
          fillOpacity: 0.08
        }}),
        onEachFeature: (f, l) => {{
          const p = f.properties;
          l.bindPopup(
            `<b>${{p.tier}}: ${{p.name}}</b><br>` +
            `Profundidad: ${{p.depth_min_m.toFixed(0)}}–${{p.depth_max_m.toFixed(0)}} m (med ${{p.depth_median_m.toFixed(0)}} m)<br>` +
            `Área oceánica: ${{p.ocean_area_km2.toFixed(1)}} km² · Pendiente med: ${{p.slope_median_deg.toFixed(1)}}°<br>` +
            `<b>POC:</b> ${{(100*p.poc).toFixed(1)}}% · <b>POD:</b> ${{(100*p.mean_pod).toFixed(1)}}% · <b>POS:</b> ${{(100*p.pos).toFixed(1)}}%<br>` +
            `AUV (300 m): ${{p.auv_survey_hours.toFixed(1)}} h (${{p.trackline_km.toFixed(0)}} km) · MB público: ${{p.multibeam_mapped_pct.toFixed(1)}}%`
          );
        }}
      }}).addTo(map);

      const trackLayer = L.geoJSON(DATA.tracks, {{
        style: {{ color: '#fff3b0', weight: 0.8, opacity: 0.55 }}
      }}).addTo(map);

      const drifterLayer = L.geoJSON(DATA.drifters, {{
        style: f => ({{ color: f.properties.near_isla_estados ? '#66e4cd' : '#5885af', weight: 1.4, opacity: 0.65 }}),
        onEachFeature: (f, l) => l.bindPopup(
          `<b>Boya NOAA GDP #${{f.properties.drifter_id}}</b><br>` +
          `Deriva 96 h: ${{f.properties.disp_nm}} mn rumbo ${{f.properties.bearing_deg}}°<br>` +
          `Cerca de Isla de los Estados (&lt;35 km): ${{f.properties.near_isla_estados ? 'Sí' : 'No'}}`
        )
      }});

      const fixLayer = L.layerGroup().addTo(map);
      const fixStyle = {{
        map_peak: {{ color: '#fff', fillColor: '#ff3b30', radius: 7 }},
        radio_position: {{ color: '#fff', fillColor: '#ffd166', radius: 6 }},
        oil_slick: {{ color: '#fff', fillColor: '#ff8c42', radius: 6 }},
        official_memorial: {{ color: '#ff4d6d', fillColor: '#ffffff', radius: 7 }}
      }};
      DATA.fixes.forEach(pt => {{
        const st = fixStyle[pt.type] || {{ color: '#fff', fillColor: '#66e4cd', radius: 5 }};
        L.circleMarker([pt.lat, pt.lon], {{ ...st, weight: 2, fillOpacity: 0.92 }})
          .bindPopup(`<b>${{pt.label}}</b><br>${{pt.lat.toFixed(5)}}°, ${{pt.lon.toFixed(5)}}°`)
          .addTo(fixLayer);
      }});

      const lmLayer = L.layerGroup().addTo(map);
      DATA.landmarks.forEach(lm => {{
        L.circleMarker([lm.lat, lm.lon], {{ color: '#c9d2cc', fillColor: '#0a2233', radius: 3.5, weight: 1.2, fillOpacity: 0.9 }})
          .bindTooltip(lm.name, {{ direction: 'top', opacity: 0.85 }})
          .addTo(lmLayer);
      }});

      L.control.layers(
        {{ 'Mapa Oscuro (Carto)': darkBase, 'Océano (Esri)': esriOcean }},
        {{
          'Posterior Consenso (Indep.)': heatC,
          'Contornos HPD (50/80/90%)': hpdLayer,
          'Escenario A (Hundimiento rápido)': heatA,
          'Escenario B (Deriva averiada)': heatB,
          'Escenario D (+ B.N.P. 62/919)': heatD,
          'Cobertura Multihaz GMRT': mbLayer,
          'Cajas Prioritarias de Sonar': boxLayer,
          'Líneas de Barrido Tier 1': trackLayer,
          'Isobatas GMRT': isobathLayer,
          'Puntos Históricos & MAP': fixLayer,
          'Boyas Reales NOAA GDP (96h)': drifterLayer,
          'Hitos Geográficos': lmLayer
        }},
        {{ collapsed: false }}
      ).addTo(map);
    }} else {{
      document.getElementById('map').innerHTML =
        '<div style="padding:28px;color:#b4c9d2;"><h3>Modo sin conexión</h3><p>Leaflet CDN no disponible offline; consulte las tablas a la derecha y las 6 placas estáticas de alta resolución en <code>figures/</code>.</p></div>';
    }}
  </script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
