"""Unit and cross-validation tests for analysis/geodesy.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest

from data_catalog import LANDMARKS
from geodesy import (
    build_archival_positions,
    build_convergence_audit,
    geodesic_km,
    project_fix,
    transit_kinematics,
    verified_declination_table,
)


def test_igrf14_dual_implementation_agreement():
    """ppigrf and direct spherical-harmonic scalar potential gradient must agree < 0.005 deg."""
    df = verified_declination_table()
    assert len(df) == 5
    assert (df["abs_diff_deg"] < 0.005).all(), f"Max diff: {df['abs_diff_deg'].max()}"
    # Historical 1958 declination across Tierra del Fuego -> Isla de los Estados is +12.5° to +16° East
    assert (df["decl_ppigrf_deg_e"] > 12.0).all()
    assert (df["decl_ppigrf_deg_e"] < 16.5).all()


def test_geodesic_projection_roundtrip():
    """Projecting 7 nm S of Cabo Hall and inverting must recover exact distance and azimuth."""
    lat, lon, az = project_fix("cabo_hall", 180.0, 7.0, 0.0)
    lm = LANDMARKS["cabo_hall"]
    dist_km, back_az = geodesic_km(lm.lat, lm.lon, lat, lon)
    assert np.isclose(dist_km, 7.0 * 1.852, atol=1e-4)
    assert np.isclose(back_az, 180.0, atol=1e-4)
    assert np.isclose(az, 180.0, atol=1e-6)


def test_cabo_hall_and_cbs_oil_slick_convergence():
    """Verify the remarkable <3.5 km convergence between 7 nm S Cabo Hall and 8 nm SW Cabo Buen Suceso."""
    decl_df = verified_declination_table()
    pos_df = build_archival_positions(decl_df)
    conv_df = build_convergence_audit(pos_df)

    true_nm = conv_df[(conv_df["convention"] == "true") & (conv_df["mile_unit"] == "nautical")].iloc[0]
    assert true_nm["ch_to_oil_sw_km"] < 3.5
    assert true_nm["ch_to_oil_220_km"] < 2.8
    # B.N.P. 62/919 Mv 161° lies ~14.4 km ENE (~081°) of 7 nm S Cabo Hall
    assert 13.5 < true_nm["ch_to_bnp161_km"] < 15.5
    assert 75.0 < true_nm["ch_to_bnp161_az_deg"] < 88.0


def test_isla_nueva_transit_kinematics_physical_bounds():
    """Transit from 10 nm SW Isla Nueva to 7 nm S Cabo Hall is ~45 nm ENE (~069°)."""
    decl_df = verified_declination_table()
    pos_df = build_archival_positions(decl_df)
    kin = transit_kinematics(pos_df)
    assert 42.0 < kin["dist_from_centroid_nm"].iloc[0] < 48.0
    assert 60.0 < kin["bearing_deg"].iloc[0] < 78.0
    # Hours decrease monotonically with speed made good
    assert (np.diff(kin["hours_from_centroid"]) < 0).all()


def test_project_fix_rejects_negative_distance():
    """Negative or non-finite range must fail closed with ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        project_fix("cabo_hall", 180.0, -5.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        project_fix("cabo_hall", 180.0, np.nan, 0.0)
    with pytest.raises(ValueError, match="finite"):
        project_fix("cabo_hall", 180.0, np.inf, 0.0)
