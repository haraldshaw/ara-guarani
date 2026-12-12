"""Comprehensive unit, physics, and real-data validation tests for analysis/metocean.py."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import pytest

from data_catalog import CASUALTY_DATE, KNOT_TO_MS, LANDMARKS, NEW_MOON_OCT1958_UTC
from metocean import (
    ERA5WindField,
    OceanCurrentField,
    REF_EPOCH_UTC,
    T_M2_HR,
    TidalStreamModel,
    compute_geostrophic_validation,
    empirical_drifter_validation,
    load_isd_station,
    load_real_drifters,
    met_speed_dir_to_uv,
    summarize_drifter_validation,
    to_hours_since_ref,
    wave_and_hazard_metrics,
)


# ---------------------------------------------------------------------------
# 1. Epoch & meteorological vector sign convention
# ---------------------------------------------------------------------------


def test_ref_epoch_and_hours_conversion():
    assert REF_EPOCH_UTC == datetime(1958, 10, 14, 0, 0, tzinfo=timezone.utc)
    assert np.isclose(to_hours_since_ref(REF_EPOCH_UTC), 0.0)
    assert np.isclose(to_hours_since_ref(CASUALTY_DATE), 38.0 + 35.0 / 60.0)
    assert np.isclose(to_hours_since_ref(datetime(1958, 10, 15, 18, 0, tzinfo=timezone.utc)), 42.0)


@pytest.mark.parametrize(
    ("dir_from_deg", "expected_u", "expected_v"),
    [
        (0.0, 0.0, -10.0),     # N wind blows S
        (360.0, 0.0, -10.0),   # N wind blows S
        (90.0, -10.0, 0.0),    # E wind blows W
        (180.0, 0.0, 10.0),    # S wind blows N
        (270.0, 10.0, 0.0),    # W wind blows E
        (230.0, 10.0 * np.sin(np.deg2rad(50.0)), 10.0 * np.cos(np.deg2rad(50.0))),  # SW -> NE (050°)
    ],
)
def test_meteorological_sign_convention(dir_from_deg, expected_u, expected_v):
    u, v = met_speed_dir_to_uv(10.0, dir_from_deg)
    assert np.isclose(u, expected_u, atol=1e-10)
    assert np.isclose(v, expected_v, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. NOAA Global Hourly ISD 1958 station parser
# ---------------------------------------------------------------------------


def test_load_isd_stations_oct1958_real_data():
    required_cols = {
        "time_utc",
        "hours_since_ref",
        "slp_hpa",
        "wind_dir_deg",
        "wind_speed_ms",
        "wind_speed_kn",
        "u_ms",
        "v_ms",
        "temp_c",
    }
    ush = load_isd_station("ushuaia")
    rg = load_isd_station("rio_gallegos")
    pw = load_isd_station("puerto_williams")
    ev = load_isd_station("evangelistas")

    for df in (ush, rg, pw, ev):
        assert required_cols.issubset(df.columns)
        assert len(df) > 0
        assert df["time_utc"].dt.tz is not None
        assert df["time_utc"].min() >= pd.Timestamp("1958-10-13T00:00:00Z")
        assert df["time_utc"].max() < pd.Timestamp("1958-10-22T00:00:00Z")
        assert df["time_utc"].is_monotonic_increasing

    # Verify 1958-10-15T18:00Z peak storm observations
    t18 = pd.Timestamp("1958-10-15T18:00:00Z")
    u18 = ush.loc[ush["time_utc"] == t18].iloc[0]
    assert np.isclose(u18["slp_hpa"], 982.2, atol=1e-6)
    assert np.isclose(u18["wind_dir_deg"], 230.0, atol=1e-6)
    assert np.isclose(u18["wind_speed_ms"], 36.0, atol=1e-6)
    assert 69.5 < u18["wind_speed_kn"] < 70.5
    # SW (230 deg) blows toward NE (050 deg) -> u > 0, v > 0
    assert u18["u_ms"] > 25.0
    assert u18["v_ms"] > 20.0
    assert np.isclose(np.rad2deg(np.arctan2(u18["u_ms"], u18["v_ms"])) % 360.0, 50.0, atol=1e-6)

    r18 = rg.loc[rg["time_utc"] == t18].iloc[0]
    assert np.isclose(r18["slp_hpa"], 998.9, atol=1e-6)
    assert np.isclose(r18["wind_dir_deg"], 230.0, atol=1e-6)
    assert np.isclose(r18["wind_speed_ms"], 30.9, atol=1e-6)
    assert 59.5 < r18["wind_speed_kn"] < 60.5
    assert r18["u_ms"] > 0.0 and r18["v_ms"] > 0.0

    # Calm observations (999,1,C,0000,1) must have NaN direction but exact 0.0 speed/u/v
    calm = ush.loc[ush["wind_speed_ms"] == 0.0]
    assert len(calm) > 0
    assert calm["wind_dir_deg"].isna().all()
    assert np.allclose(calm["u_ms"], 0.0)
    assert np.allclose(calm["v_ms"], 0.0)

    # Evangelistas has 99999 missing SLP entries -> must become NaN (not 9999.9)
    assert ev["slp_hpa"].isna().sum() > 0
    assert (ev["slp_hpa"].dropna() < 1100.0).all()

    with pytest.raises(KeyError):
        load_isd_station("nonexistent_station")


def test_load_isd_missing_value_edge_cases(tmp_path):
    """Synthetic regression test ensuring 999 / 9999 / 99999 / +9999 / negative temps parse cleanly."""
    csv_text = (
        "STATION,DATE,WND,SLP,TMP\n"
        "87938099999,1958-10-15T00:00:00,\"999,9,9,9999,9\",\"99999,9\",\"+9999,9\"\n"
        "87938099999,1958-10-15T06:00:00,\"230,1,N,0200,1\",\"09850,1\",\"-0025,1\"\n"
        "87938099999,1958-10-15T12:00:00,\"999,1,C,0000,1\",\"10010,1\",\"+0000,1\"\n"
    )
    (tmp_path / "isd_1958_879380_ushuaia.csv").write_text(csv_text)
    df = load_isd_station("ushuaia", cache_dir=tmp_path)
    assert len(df) == 3

    # Row 0: all missing sentinels -> NaN
    assert np.isnan(df.loc[0, "wind_dir_deg"])
    assert np.isnan(df.loc[0, "wind_speed_ms"])
    assert np.isnan(df.loc[0, "u_ms"])
    assert np.isnan(df.loc[0, "v_ms"])
    assert np.isnan(df.loc[0, "slp_hpa"])
    assert np.isnan(df.loc[0, "temp_c"])

    # Row 1: valid SW wind + negative temp
    assert np.isclose(df.loc[1, "wind_speed_ms"], 20.0)
    assert df.loc[1, "u_ms"] > 0.0 and df.loc[1, "v_ms"] > 0.0
    assert np.isclose(df.loc[1, "slp_hpa"], 985.0)
    assert np.isclose(df.loc[1, "temp_c"], -2.5)

    # Row 2: calm wind
    assert np.isnan(df.loc[2, "wind_dir_deg"])
    assert df.loc[2, "wind_speed_ms"] == 0.0
    assert df.loc[2, "u_ms"] == 0.0 and df.loc[2, "v_ms"] == 0.0


# ---------------------------------------------------------------------------
# 3. Geostrophic wind validation
# ---------------------------------------------------------------------------


def test_geostrophic_validation_physics():
    res = compute_geostrophic_validation()
    # Southern Hemisphere Coriolis parameter must be negative (~ -1.17e-4 s^-1)
    assert -1.25e-4 < res["f_coriolis"] < -1.10e-4
    assert np.isclose(res["abs_f_coriolis"], abs(res["f_coriolis"]))

    # Meridional pressure gradient dP/dy > 0 (~4.74e-3 Pa/m)
    assert np.isclose(res["dp_hpa"], 16.7, atol=1e-6)
    assert 0.0044 < res["dp_dy_pa_m"] < 0.0051

    # Westerly geostrophic wind ~33.1 m/s (~64.4 kn), tightly bracketing Ushuaia (70 kn) & RG (60 kn)
    assert res["u_g_ms"] > 30.0
    assert 31.0 < res["v_g_ms"] < 36.0
    assert 60.0 < res["v_g_kn"] < 70.0
    assert np.isclose(res["ushuaia_wind_kn"], 36.0 / KNOT_TO_MS, atol=1e-6)
    assert np.isclose(res["rio_gallegos_wind_kn"], 30.9 / KNOT_TO_MS, atol=1e-6)

    # Pre-satellite ERA5 severely underestimates peak mesoscale storm wind (~2.1x peak, ~4.7x at 18Z)
    assert 1.8 < res["era5_mesoscale_ratio"] < 2.5
    assert res["era5_instantaneous_ratio_18z"] > 3.5


# ---------------------------------------------------------------------------
# 4. ERA5WindField
# ---------------------------------------------------------------------------


def test_era5_wind_field_arrays_vectorization_and_clipping():
    era5 = ERA5WindField()
    assert era5.u10_ms.shape == (216, 5, 7)
    assert era5.v10_ms.shape == (216, 5, 7)
    assert era5.gust10_ms.shape == (216, 5, 7)
    assert era5.mslp_hpa.shape == (216, 5, 7)
    assert era5.w100_ms.shape == (216, 5, 7)
    for arr in (era5.u10_ms, era5.v10_ms, era5.gust10_ms, era5.mslp_hpa, era5.w100_ms):
        assert np.all(np.isfinite(arr))

    # Scalar query
    u_s, v_s = era5.uv_wind(-55.12, -65.56, 42.0)
    p_s = era5.mslp(-55.12, -65.56, 42.0)
    assert isinstance(u_s, np.ndarray) and u_s.shape == ()
    assert isinstance(v_s, np.ndarray) and v_s.shape == ()
    assert isinstance(p_s, np.ndarray) and p_s.shape == ()
    assert 960.0 < float(p_s) < 1030.0

    # Constant scale_factor
    u2, v2 = era5.uv_wind(-55.12, -65.56, 42.0, scale_factor=2.0)
    assert np.isclose(u2, 2.0 * u_s) and np.isclose(v2, 2.0 * v_s)

    # Mixed 2D spatial + scalar time broadcasting
    lats2d, lons2d = np.meshgrid(np.linspace(-55.5, -54.5, 4), np.linspace(-66.5, -64.5, 5), indexing="ij")
    u2d, v2d = era5.uv_wind(lats2d, lons2d, 38.58)
    p2d = era5.mslp(lats2d, lons2d, 38.58)
    assert u2d.shape == (4, 5) and v2d.shape == (4, 5) and p2d.shape == (4, 5)
    assert np.all(np.isfinite(u2d)) and np.all(np.isfinite(p2d))

    # Out-of-bounds coordinates & times clip cleanly without raising
    u_oob, v_oob = era5.uv_wind(-75.0, -90.0, -500.0)
    u_bnd, v_bnd = era5.uv_wind(era5.lats[0], era5.lons[0], era5.hours_since_ref[0])
    assert np.isclose(u_oob, u_bnd) and np.isclose(v_oob, v_bnd)
    p_oob = era5.mslp(-40.0, -40.0, 999.0)
    p_bnd = era5.mslp(era5.lats[-1], era5.lons[-1], era5.hours_since_ref[-1])
    assert np.isclose(p_oob, p_bnd)


def test_era5_corridor_and_storm_bias_calibration():
    era5 = ERA5WindField()
    corr = era5.corridor_timeseries()
    assert len(corr) == 4 * 216
    assert set(corr["point_key"].unique()) == {
        "isla_nueva_sw",
        "cabo_hall_s",
        "cabo_buen_suceso_161",
        "estrecho_le_maire_s",
    }
    assert np.all(np.isfinite(corr["wind_speed_10m_kn"]))
    assert np.all(np.isfinite(corr["mslp_hpa"]))

    cal = era5.storm_bias_calibration()
    assert set(cal["stations"].keys()) == {"ushuaia", "rio_gallegos", "puerto_williams"}
    assert cal["irigoin_cta2_report_kn"] == (80.0, 100.0)
    fn = cal["amplification_fn"]
    # Peaks at 1958-10-15T18:00Z (hour 42), decays back to ~1.0 in post-storm period (Oct 18-19)
    assert np.isclose(float(fn(42.0)), cal["recommended_peak_scale"], atol=1e-9)
    assert float(fn(42.0)) > 1.8
    assert 1.0 <= float(fn(120.0)) < 1.01

    # Callable scale_factor directly accepted by uv_wind
    u_base, v_base = era5.uv_wind(-55.12, -65.56, np.array([42.0, 120.0]))
    u_amp, v_amp = era5.uv_wind(-55.12, -65.56, np.array([42.0, 120.0]), scale_factor=fn)
    assert np.isclose(u_amp[0] / u_base[0], cal["recommended_peak_scale"], atol=1e-6)
    assert np.isclose(u_amp[1] / u_base[1], float(fn(120.0)), atol=1e-6)


# ---------------------------------------------------------------------------
# 5. OceanCurrentField
# ---------------------------------------------------------------------------


def test_ocean_current_field_coastal_fill_and_masks():
    oc = OceanCurrentField()
    assert oc.u_ms_grid.shape == (27, 49)
    assert np.all(np.isfinite(oc.u_ms_grid))
    assert np.all(np.isfinite(oc.v_ms_grid))
    assert np.all(np.isfinite(oc.sst_c_grid))

    # Raw valid ocean cells must remain strictly unaltered
    assert np.allclose(oc.u_ms_grid[oc.valid_mask_mean], oc.raw_u_ms[oc.valid_mask_mean])
    assert np.allclose(oc.v_ms_grid[oc.valid_mask_mean], oc.raw_v_ms[oc.valid_mask_mean])
    assert oc.valid_mask_mean.sum() < oc.valid_mask_mean.size  # coastal/land cells existed and were filled

    # Near-coastal shelf queries must be finite, smooth, and ENE (Cape Horn Current)
    for key in ("cabo_hall", "cabo_buen_suceso", "estrecho_le_maire"):
        lm = LANDMARKS[key]
        u, v = oc.uv_mean(lm.lat, lm.lon)
        sst = oc.sst(lm.lat, lm.lon)
        su, sv = oc.eddy_sigma(lm.lat, lm.lon)
        dval = oc.distance_to_valid_km(lm.lat, lm.lon)
        assert np.isfinite(u) and np.isfinite(v) and np.isfinite(sst)
        assert float(u) > 0.45 and float(v) > 0.15  # Strong ENE Cape Horn Current
        assert 4.5 < float(sst) < 8.5
        assert 0.08 <= float(su) <= 0.80
        assert 0.08 <= float(sv) <= 0.80
        assert 0.0 <= float(dval) < 25.0

    # Distance to nearest valid cell is 0.0 on a valid cell center
    vi, vj = np.argwhere(oc.valid_mask_mean)[0]
    assert np.isclose(float(oc.distance_to_valid_km(oc.lats[vi], oc.lons[vj])), 0.0, atol=1e-6)

    # Eddy sigma floor and cap enforced across entire grid + out-of-bounds
    lat_grid, lon_grid = np.meshgrid(
        np.linspace(-60.0, -48.0, 20), np.linspace(-72.0, -54.0, 20), indexing="ij"
    )
    su_all, sv_all = oc.eddy_sigma(lat_grid, lon_grid)
    assert su_all.shape == (20, 20) and sv_all.shape == (20, 20)
    assert np.all((su_all >= 0.08) & (su_all <= 0.80))
    assert np.all((sv_all >= 0.08) & (sv_all <= 0.80))


# ---------------------------------------------------------------------------
# 6. TidalStreamModel
# ---------------------------------------------------------------------------


def test_lunar_spring_tide_analysis_spring_vs_neap():
    spring = TidalStreamModel.lunar_spring_tide_analysis(CASUALTY_DATE)
    assert np.isclose(spring["days_since_new_moon"], 2.738194, atol=1e-3)
    assert 30.0 < spring["lunar_synodic_phase_deg"] < 37.0
    assert spring["spring_neap_factor"] > 0.95
    assert spring["is_peak_spring_tide"] is True

    # Quarter synodic month after peak spring (Oct 14 20:52Z + 7.38 days -> Oct 22 neap)
    neap_dt = NEW_MOON_OCT1958_UTC + timedelta(days=2.0 + 7.3826)
    neap = TidalStreamModel.lunar_spring_tide_analysis(neap_dt)
    assert neap["spring_neap_factor"] < 0.55
    assert neap["is_peak_spring_tide"] is False
    assert spring["spring_neap_factor"] / neap["spring_neap_factor"] > 1.8


def test_tidal_stream_spatial_and_phase_properties():
    tide = TidalStreamModel()
    t_peak = tide.t_spring_peak_hr  # Oct 14 20:52Z (exact peak spring)

    # 1. Estrecho de Le Maire (-54.83, -64.92): ~1.75 m/s, axis ~015°/195°
    u_lm, v_lm = tide.uv_tide(-54.83, -64.92, t_peak, phase_offset_rad=0.0)
    spd_lm = float(np.hypot(u_lm, v_lm))
    az_lm = float(np.rad2deg(np.arctan2(u_lm, v_lm)) % 360.0)
    assert 1.60 <= spd_lm <= 1.90
    assert abs(az_lm - 15.0) < 4.0

    # 2. South Península Mitre shelf (Cabo Hall - Cabo Buen Suceso): ~0.75 m/s, axis ~070°/250°
    u_pm, v_pm = tide.uv_tide(-55.02, -65.52, t_peak, phase_offset_rad=0.0)
    spd_pm = float(np.hypot(u_pm, v_pm))
    az_pm = float(np.rad2deg(np.arctan2(u_pm, v_pm)) % 360.0)
    assert 0.65 <= spd_pm <= 0.85
    assert abs(az_pm - 70.0) < 5.0

    # 3. Deep Drake Passage (lat < -55.45): decays smoothly offshore (<0.15 m/s)
    u_dp, v_dp = tide.uv_tide(np.array([-55.50, -55.70, -56.00]), -65.50, t_peak)
    spd_dp = np.hypot(u_dp, v_dp)
    assert np.all(spd_dp < 0.15)
    assert spd_dp[0] >= spd_dp[1] >= spd_dp[2]

    # 4. Phase reversal: phase_offset_rad + pi negates velocity exactly
    u_ebb, v_ebb = tide.uv_tide(-54.83, -64.92, t_peak, phase_offset_rad=np.pi)
    assert np.isclose(u_ebb, -u_lm, atol=1e-12)
    assert np.isclose(v_ebb, -v_lm, atol=1e-12)

    # 5. Spring-neap modulation: neap peak (~7.38 days later) is ~51.5% of spring peak
    t_cycle_spring = t_peak + np.linspace(0.0, T_M2_HR, 200)
    t_cycle_neap = t_peak + 7.3826 * 24.0 + np.linspace(0.0, T_M2_HR, 200)
    us, vs = tide.uv_tide(-54.83, -64.92, t_cycle_spring, phase_offset_rad=1.23)
    un, vn = tide.uv_tide(-54.83, -64.92, t_cycle_neap, phase_offset_rad=1.23)
    peak_spring = float(np.max(np.hypot(us, vs)))
    peak_neap = float(np.max(np.hypot(un, vn)))
    assert peak_spring / peak_neap > 1.85


# ---------------------------------------------------------------------------
# 7. Wave & opposing-current hazard metrics
# ---------------------------------------------------------------------------


def test_wave_and_hazard_metrics_regimes():
    # 1. Calm wind -> exact 2.5 m Southern Ocean swell floor, zero Stokes, no warnings
    calm = wave_and_hazard_metrics(0.0, 0.0, -1.0, 0.0)
    assert np.isclose(calm["hs_m"], 2.5, atol=1e-9)
    assert calm["u_stokes_ms"] == 0.0 and calm["v_stokes_ms"] == 0.0
    assert np.isclose(calm["steepening_factor"], 1.0, atol=1e-9)
    assert calm["tide_rip_hazard"] is False
    assert calm["wave_blocking"] is False

    # 2. 58 kn (30 m/s) SW gale: compare opposing ebb vs cross vs following flood current
    uw, vw = met_speed_dir_to_uv(30.0, 230.0)
    ux, vx = float(uw), float(vw)
    # Unit vector along wave propagation (NE 050 deg)
    wx, wy = ux / 30.0, vx / 30.0

    opp = wave_and_hazard_metrics(ux, vx, -1.8 * wx, -1.8 * wy)
    cross = wave_and_hazard_metrics(ux, vx, -1.8 * wy, 1.8 * wx)
    follow = wave_and_hazard_metrics(ux, vx, 1.8 * wx, 1.8 * wy)

    assert 8.0 < opp["hs_m"] < 12.0
    assert 11.0 < opp["tp_s"] < 16.0
    assert np.isclose(opp["u_stokes_ms"], 0.015 * ux)
    assert np.isclose(opp["v_stokes_ms"], 0.015 * vx)
    assert opp["steepening_factor"] > 1.35
    assert np.isclose(cross["steepening_factor"], 1.0, atol=1e-9)
    assert follow["steepening_factor"] < 0.85
    assert opp["tide_rip_hazard"] is True
    assert follow["tide_rip_hazard"] is False

    # 3. Extreme wave-blocking current (U_opp > 0.5 * cg) remains finite and flags wave_blocking
    blocked = wave_and_hazard_metrics(15.0, 0.0, -6.0, 0.0)
    assert np.isfinite(blocked["steepening_factor"])
    assert np.isfinite(blocked["hs_effective_m"])
    assert blocked["wave_blocking"] is True
    assert blocked["tide_rip_hazard"] is True

    # 4. Vectorized array call
    vec = wave_and_hazard_metrics(
        np.array([0.0, 20.0, 30.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, -2.0, 2.0]),
        np.array([0.0, 0.0, 0.0]),
    )
    assert isinstance(vec["hs_m"], np.ndarray) and vec["hs_m"].shape == (3,)
    assert vec["steepening_factor"][1] > 1.3
    assert vec["steepening_factor"][2] < 0.9


# ---------------------------------------------------------------------------
# 8. Real satellite-tracked GDP drifters & empirical validation
# ---------------------------------------------------------------------------


def test_load_real_drifters_cleans_units_and_sentinels():
    for ds in ("corridor", "malvinas"):
        df = load_real_drifters(ds)
        assert len(df) > 2000
        assert df["time_utc"].dt.tz is not None
        # Regression check: NOAA GDP -999999.0 missing velocity sentinels must be converted to NaN
        assert (df["ve"].dropna().abs() <= 5.0).all()
        assert (df["vn"].dropna().abs() <= 5.0).all()
        assert df["latitude"].between(-60.0, -45.0).all()
        assert df["longitude"].between(-75.0, -50.0).all()

    with pytest.raises(ValueError):
        load_real_drifters("invalid_dataset")


def test_empirical_drifter_validation_cabo_hall_gate():
    val = empirical_drifter_validation(gate_lat=-55.05, gate_lon=-65.45, radius_km=45.0)
    assert val.attrs["n_drifters_45km"] >= 30
    assert val.attrs["n_drifters_80km"] >= val.attrs["n_drifters_45km"]

    # Multi-visit drifter 300234063890840 (circumpolar return 2.8 yr later) must appear once per horizon
    sub_mv = val.loc[val["drifter_id"] == 300234063890840]
    assert sub_mv["horizon_hr"].is_unique

    summary = summarize_drifter_validation(val)
    assert list(summary["horizon_hr"]) == [24, 48, 72, 96]
    # Median displacement grows monotonically from 24h to 96h
    assert (np.diff(summary["median_disp_nm"]) > 0).all()

    row96 = summary.loc[summary["horizon_hr"] == 96].iloc[0]
    assert row96["n_drifters"] >= 30
    assert 80.0 < row96["median_disp_nm"] < 120.0
    assert 45.0 < row96["circ_mean_bearing_deg"] < 85.0  # ENE advection
    assert row96["frac_near_isla_estados"] > 0.75
    assert row96["frac_enters_malvinas_ne"] > 0.60


def test_ushuaia_harmonic_hindcast_1958():
    """UHSLC 600 (1996-2024) harmonic fit must achieve R^2 > 0.80 and recover ebb at 14:35Z & flood at 18:00Z."""
    from metocean import fit_ushuaia_harmonic_hindcast

    summary, hind = fit_ushuaia_harmonic_hindcast()
    assert summary["n_valid_hourly_obs"] > 150000
    assert summary["harmonic_r2"] > 0.80
    assert summary["constituent_amplitudes_cm"]["M2"] > 45.0
    assert summary["last_contact_1435z_state"] == "ebb_falling"
    assert summary["front_peak_1800z_state"] == "flood_rising"
    assert len(hind) > 100
    assert np.isfinite(hind["tide_height_cm"]).all()


def test_wave_and_hazard_metrics_propagates_nan():
    """NaN wind/current inputs must propagate NaN rather than silently returning background swell 2.5 m."""
    res = wave_and_hazard_metrics(np.nan, 0.0, 0.0, 0.0)
    assert np.isnan(res["hs_m"])
    assert np.isnan(res["steepening_factor"])
    assert res["tide_rip_hazard"] is False
