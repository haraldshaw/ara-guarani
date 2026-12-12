"""Master reproducible pipeline for the ARA Guaraní (R-7, 15 Oct 1958) forensic reconstruction.

Downloads and verifies all 18 public datasets into `cache/` against `results/sources.sha256`,
executes all scientific modules (geodesy & IGRF-14, 1958 meteorology & spring tides, GMRT v4.3
+ IBCSO v2 multibeam bathymetry, coupled Lagrangian drift & Bayesian synthesis, Koopman/Stone
optimal sonar planning), writes all research tables, GeoJSON/GPX expedition files, interactive
tactical map, and six archival-grade figures, and verifies published scientific invariants via assertions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from bathymetry import ibcso_coverage_audit, load_gmrt, multibeam_coverage_report, scan_multibeam_anomalies
from bayesian import run_sensitivity_suite
from data_catalog import ARA_GUARANI
from fetch import CACHE, RESULTS, prepare, verify_source_manifest, write_source_manifest
from geodesy import run_geodesy_summary
from metocean import (
    ERA5WindField,
    OceanCurrentField,
    TidalStreamModel,
    compute_geostrophic_validation,
    empirical_drifter_validation,
    fit_ushuaia_harmonic_hindcast,
    load_isd_station,
)
from sonar_plan import compute_optimal_search_curve, design_priority_sonar_boxes
from tactical_map import build_tactical_map

ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = ROOT / "figures"


def build_storm_comparison_table(era5: ERA5WindField) -> pd.DataFrame:
    """Export Oct 14–17 1958 6-hourly synoptic obs (Ushuaia, Río Gallegos, Puerto Williams, Evangelistas) vs ERA5."""
    ush = load_isd_station("ushuaia")
    rg = load_isd_station("rio_gallegos")
    pw = load_isd_station("puerto_williams")
    ev = load_isd_station("evangelistas")
    cor = era5.corridor_timeseries()
    ch_cor = cor[cor["point_index"] == 1].copy()

    rows = []
    for stn_label, df in [
        ("Ushuaia_87938", ush),
        ("RioGallegos_87926", rg),
        ("PuertoWilliams_85968", pw),
        ("Evangelistas_85930", ev),
    ]:
        sub = df[(df["time_utc"] >= "1958-10-14T00:00:00Z") & (df["time_utc"] <= "1958-10-17T18:00:00Z")]
        for r in sub.itertuples():
            rows.append(
                {
                    "source": stn_label,
                    "time_utc": r.time_utc.isoformat(),
                    "hours_since_ref": float(r.hours_since_ref),
                    "slp_hpa": float(r.slp_hpa),
                    "wind_dir_deg": float(r.wind_dir_deg),
                    "wind_speed_kn": float(r.wind_speed_kn),
                }
            )
    sub_e = ch_cor[(ch_cor["time_utc"] >= "1958-10-14T00:00:00Z") & (ch_cor["time_utc"] <= "1958-10-17T18:00:00Z")]
    for r in sub_e.itertuples():
        rows.append(
            {
                "source": "ERA5_CaboHall_Offshore",
                "time_utc": pd.Timestamp(r.time_utc).isoformat(),
                "hours_since_ref": float(r.hours_since_ref),
                "slp_hpa": float(r.mslp_hpa),
                "wind_dir_deg": float(r.wind_dir_10m_deg),
                "wind_speed_kn": float(r.wind_speed_10m_kn),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so scientific invariant assertions remain enabled.")

    parser = argparse.ArgumentParser(description="Rebuild all ARA Guaraní (1958) figures and research tables.")
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Recompute results/sources.sha256 instead of strictly verifying against the pinned manifest.",
    )
    args = parser.parse_args(argv)

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/7] Preparing & strictly verifying public dataset cache (SHA-256)...")
    prepare(verbose=True)
    manifest_path = RESULTS / "sources.sha256"
    if args.refresh_manifest or not manifest_path.exists():
        write_source_manifest(manifest_path)
    else:
        verified = verify_source_manifest(manifest_path)
        print(f"  [verified  ] {len(verified)} cached datasets match {manifest_path.name}")

    print("[2/7] Running archival geodesy & IGRF-14 magnetic audit...")
    decl_df, pos_df, conv_df, kin_df = run_geodesy_summary()
    assert (decl_df["abs_diff_deg"] < 0.005).all(), "IGRF-14 dual-method mismatch"
    true_nm = conv_df[(conv_df["convention"] == "true") & (conv_df["mile_unit"] == "nautical")].iloc[0]
    mag_nm = conv_df[(conv_df["convention"] == "1958_magnetic") & (conv_df["mile_unit"] == "nautical")].iloc[0]
    assert true_nm["ch_to_oil_sw_km"] < 3.5 and true_nm["ch_to_oil_sw_km"] < mag_nm["ch_to_oil_sw_km"]

    decl_df.to_csv(RESULTS / "declination_1958.csv", index=False, float_format="%.5f")
    pos_df.to_csv(RESULTS / "archival_positions.csv", index=False, float_format="%.5f")
    conv_df.to_csv(RESULTS / "convergence_audit.csv", index=False, float_format="%.5f")
    kin_df.to_csv(RESULTS / "transit_kinematics.csv", index=False, float_format="%.4f")

    print("[3/7] Running 1958 storm validation, ocean currents, spring tides & real GDP drifters...")
    era5 = ERA5WindField()
    ocean = OceanCurrentField()
    tide = TidalStreamModel()
    geo_info = compute_geostrophic_validation()
    bias_info = era5.storm_bias_calibration()
    lunar_info = tide.lunar_spring_tide_analysis()
    tide_hindcast_summary, tide_hindcast_df = fit_ushuaia_harmonic_hindcast()
    drifter_val_df = empirical_drifter_validation(gate_lat=-55.05, gate_lon=-65.45, radius_km=45.0, horizons_hr=(24, 48, 72, 96))

    assert 60.0 < geo_info["v_g_kn"] < 70.0, f"Unexpected geostrophic wind: {geo_info['v_g_kn']}"
    assert lunar_info["spring_neap_factor"] > 0.95, "Oct 15 1958 must be near peak spring tide"
    assert tide_hindcast_summary["harmonic_r2"] > 0.80
    assert tide_hindcast_summary["last_contact_1435z_state"] == "ebb_falling"
    assert tide_hindcast_summary["front_peak_1800z_state"] == "flood_rising"
    assert len(drifter_val_df[drifter_val_df["horizon_hr"] == 96]) >= 30

    storm_df = build_storm_comparison_table(era5)
    storm_df.to_csv(RESULTS / "storm_1958_obs_vs_era5.csv", index=False, float_format="%.4f")
    tide_hindcast_df.to_csv(RESULTS / "ushuaia_tide_hindcast_1958.csv", index=False, float_format="%.4f")
    drifter_val_df.to_csv(RESULTS / "drifter_validation.csv", index=False, float_format="%.5f")

    print("[4/7] Loading GMRT v4.3 multibeam bathymetry & running seabed anomaly audit...")
    bathy_regional = load_gmrt("regional")
    bathy_priority = load_gmrt("priority")
    bathy_wide = load_gmrt("wide")
    mb_summary, mb_fixes_df = multibeam_coverage_report(bathy_priority, pos_df)
    anomalies_df = scan_multibeam_anomalies(bathy_priority, min_relief_m=3.5, max_slope_deg=10.0)

    # Verify bathymetric falsification at 10 nm SW Isla Nueva (magnetic lands on 2.7 m shoal < 4.80 m draft)
    in_mag = pos_df[
        (pos_df["fix_key"] == "isla_nueva_emergency")
        & (pos_df["convention"] == "1958_magnetic")
        & (pos_df["mile_unit"] == "nautical")
    ].iloc[0]
    in_true = pos_df[
        (pos_df["fix_key"] == "isla_nueva_emergency")
        & (pos_df["convention"] == "true")
        & (pos_df["mile_unit"] == "nautical")
    ].iloc[0]
    assert float(bathy_regional.depth_m(in_mag.lat, in_mag.lon)) < ARA_GUARANI.draft_m
    assert float(bathy_regional.depth_m(in_true.lat, in_true.lon)) > 50.0
    assert mb_summary["shelf_0_200m_pct"] < 1.0

    mb_fixes_df.to_csv(RESULTS / "multibeam_coverage.csv", index=False, float_format="%.5f")
    anomalies_df.to_csv(RESULTS / "multibeam_anomalies.csv", index=False, float_format="%.5f")

    print("[5/7] Running coupled hydrodynamic drift & multi-evidence Bayesian synthesis...")
    bundle, scen_df, oil_summary_df = run_sensitivity_suite(
        era5, ocean, tide, bathy_regional, bathy_priority, bathy_wide,
        n_vessel_particles=12000, n_oil_particles=4000, debris_per_cell=20, seed=19581015,
    )
    cons_stats = bundle["stats_by_scenario"]["scenario_C_consensus"]
    assert np.isclose(bundle["posteriors"]["scenario_C_consensus"].sum(), 1.0, atol=1e-6)
    assert cons_stats["p_shelf_lt200m"] + cons_stats["p_upper_200_500m"] > 0.80
    assert cons_stats["bnp161_hpd_level"] < 0.75
    assert (oil_summary_df["frac_exceeds_220nm"] < 0.01).all()

    scen_df.to_csv(RESULTS / "sensitivity_matrix.csv", index=False, float_format="%.5f")
    oil_summary_df.to_csv(RESULTS / "oil_96hr_falsification.csv", index=False, float_format="%.4f")
    bundle["weathering"].to_csv(RESULTS / "oil_weathering_curve.csv", index=False, float_format="%.4f")

    print("[6/7] Computing Koopman/Stone optimal sonar search allocation & Tier 1-3 boxes...")
    grid_lats = bundle["grid_lats"]
    grid_lons = bundle["grid_lons"]
    post_c = bundle["posteriors"]["scenario_C_consensus"]

    curve_auv = compute_optimal_search_curve(grid_lats, grid_lons, post_c, bathy_priority, sensor="auv_sss_300m")
    curve_ship = compute_optimal_search_curve(grid_lats, grid_lons, post_c, bathy_priority, sensor="ship_mbes")
    boxes_df, boxes_geojson, tracks_geojson, gpx_xml = design_priority_sonar_boxes(
        grid_lats, grid_lons, post_c, bathy_priority, sensor="auv_sss_300m", n_boxes=4
    )
    assert len(boxes_df) == 4
    assert boxes_df["poc"].sum() > 0.30

    boxes_df.to_csv(RESULTS / "priority_sonar_boxes.csv", index=False, float_format="%.5f")
    (RESULTS / "priority_sonar_boxes.geojson").write_text(json.dumps(boxes_geojson, indent=2), encoding="utf-8")
    (RESULTS / "survey_tracks_tier1.geojson").write_text(json.dumps(tracks_geojson, indent=2), encoding="utf-8")
    (RESULTS / "survey_waypoints_tier1.gpx").write_text(gpx_xml, encoding="utf-8")
    curve_auv.to_csv(RESULTS / "search_curve_auv.csv", index=False, float_format="%.5f")
    curve_ship.to_csv(RESULTS / "search_curve_ship.csv", index=False, float_format="%.5f")

    # Cross-check IBCSO v2 (true RasterPixelIsArea) at fixes, MAP, and all 4 Priority Sonar Boxes
    scen_b_stats = bundle["stats_by_scenario"]["scenario_B_crippled_drift"]
    extra_ibcso_pts = [
        ("consensus_map", "Consensus Physics MAP", float(cons_stats["map_lat"]), float(cons_stats["map_lon"])),
        ("scenario_b_map", "Scenario B Crippled-Drift MAP", float(scen_b_stats["map_lat"]), float(scen_b_stats["map_lon"])),
    ]
    ibcso_summary, ibcso_fixes_df, ibcso_boxes_df = ibcso_coverage_audit(
        bathy_priority, pos_df, extra_points=extra_ibcso_pts, boxes_df=boxes_df
    )
    ibcso_fixes_df.to_csv(RESULTS / "ibcso_v2_fixes.csv", index=False, float_format="%.5f")
    ibcso_boxes_df.to_csv(RESULTS / "ibcso_v2_boxes.csv", index=False, float_format="%.4f")

    print("[7/7] Rendering 6 archival plates & interactive tactical HTML map...")
    import figures

    fig_paths = figures.build_all_figures(
        decl_df, pos_df, conv_df, kin_df,
        era5, ocean, tide, geo_info, bias_info,
        bathy_regional, bathy_priority, bathy_wide, mb_summary, mb_fixes_df, anomalies_df,
        bundle, scen_df, oil_summary_df, drifter_val_df,
        boxes_df, boxes_geojson, tracks_geojson, curve_auv, curve_ship,
        out_dir=FIGURES_DIR,
        tide_hindcast_df=tide_hindcast_df,
        tide_hindcast_summary=tide_hindcast_summary,
        ibcso_summary=ibcso_summary,
        ibcso_boxes_df=ibcso_boxes_df,
    )
    map_path = build_tactical_map(
        pos_df, bathy_priority, bundle, boxes_df, boxes_geojson, tracks_geojson, drifter_val_df,
        out_path=RESULTS / "tactical_map.html",
        mb_summary=mb_summary,
    )

    # Write concise machine-readable run summary JSON
    summary_json = {
        "consensus_map": cons_stats,
        "scenario_B_crippled_drift": bundle["stats_by_scenario"]["scenario_B_crippled_drift"],
        "geostrophic_validation": {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in geo_info.items()},
        "lunar_spring_tide": {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in lunar_info.items()},
        "ushuaia_harmonic_hindcast_1958": tide_hindcast_summary,
        "multibeam_coverage_gmrt": {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in mb_summary.items()},
        "bathymetry_coverage_ibcso_v2": ibcso_summary,
        "ibcso_v2_priority_boxes": ibcso_boxes_df.to_dict(orient="records"),
        "priority_boxes_total_poc": float(boxes_df["poc"].sum()),
        "priority_boxes_total_pos": float(boxes_df["pos"].sum()),
        "priority_boxes_total_auv_hours": float(boxes_df["auv_survey_hours"].sum()),
        "figures_generated": [p.name for p in fig_paths],
        "tactical_map": map_path.name,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    print("\n=== PRIORITY SONAR SEARCH BOXES (CONSENSUS POSTERIOR) ===")
    cols = ["tier", "center_lat", "center_lon", "depth_min_m", "depth_median_m", "depth_max_m", "ocean_area_km2", "poc", "mean_pod", "pos", "auv_survey_hours", "multibeam_mapped_pct"]
    print(boxes_df[cols].round(3).to_string(index=False))
    print(f"\nALL VERIFIED! Generated {len(fig_paths)} plates, tactical map, and expedition deliverables.")


if __name__ == "__main__":
    main()
