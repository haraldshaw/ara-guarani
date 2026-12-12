"""Physics, conservation, and anti-circularity tests for drift.py and bayesian.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest

from bathymetry import load_gmrt
from bayesian import combine_posterior, make_posterior_grid, run_sensitivity_suite
from drift import (
    bunker_c_weathering_fraction,
    deflect_vector_left,
    seepage_oil_likelihood_grid,
    simulate_surface_oil_96hr,
    simulate_vessel_drift,
    step_latlon,
)
from geodesy import geodesic_km
from metocean import ERA5WindField, OceanCurrentField, TidalStreamModel


def test_bunker_c_persists_far_longer_than_mgo():
    """At 6.5°C Subantarctic SST after 96 hr, heavy Bunker C must retain far more surface mass than light MGO."""
    w96 = bunker_c_weathering_fraction(96.0, sst_c=6.5, wind_ms=20.0)
    assert w96["bunker_c_remaining_frac"] > 0.50
    assert w96["diesel_remaining_frac"] < 0.25
    assert w96["bunker_c_remaining_frac"] > 2.5 * w96["diesel_remaining_frac"]
    # Monotonic decay from t=0 to t=96
    w0 = bunker_c_weathering_fraction(0.0, sst_c=6.5, wind_ms=20.0)
    assert np.isclose(w0["bunker_c_remaining_frac"], 1.0)
    assert w96["bunker_c_remaining_frac"] < w0["bunker_c_remaining_frac"]


def test_southern_hemisphere_ekman_left_deflection():
    """Deflecting eastward wind (1, 0) by 15° LEFT in the Southern Hemisphere yields positive northward v."""
    u, v = deflect_vector_left(1.0, 0.0, 15.0)
    assert np.isclose(u, np.cos(np.deg2rad(15.0)), atol=1e-12)
    assert np.isclose(v, np.sin(np.deg2rad(15.0)), atol=1e-12)
    assert v > 0.0
    # Pure SW wind blowing NE (u=1, v=1 -> 045°): 15° left -> 030° (more northward than eastward)
    u2, v2 = deflect_vector_left(1.0, 1.0, 15.0)
    az = (np.rad2deg(np.arctan2(u2, v2))) % 360.0
    assert np.isclose(az, 30.0, atol=1e-9)


def test_step_latlon_matches_wgs84_geodesic():
    """Zero displacement stays put; 10 km eastward step matches WGS84 ellipsoid within 0.6%."""
    la0, lo0 = -55.05, -65.50
    la1, lo1 = step_latlon(la0, lo0, 0.0, 0.0)
    assert float(la1) == la0 and float(lo1) == lo0

    la2, lo2 = step_latlon(la0, lo0, 10000.0, 0.0)
    dist_km, az = geodesic_km(la0, lo0, float(la2), float(lo2))
    assert np.isclose(dist_km, 10.0, rtol=0.006)
    assert np.isclose(az, 90.0, atol=0.2)


def test_vessel_drift_reproducibility_and_sinking_physics():
    """Same seed produces bit-identical ensembles; sinking excursions remain bounded and positive."""
    era5 = ERA5WindField()
    ocean = OceanCurrentField()
    tide = TidalStreamModel()
    bathy_reg = load_gmrt("regional")

    df1 = simulate_vessel_drift(era5, ocean, tide, bathy_reg, n_particles=400, seed=42)
    df2 = simulate_vessel_drift(era5, ocean, tide, bathy_reg, n_particles=400, seed=42)
    assert np.allclose(df1["seabed_lat"], df2["seabed_lat"])
    assert np.allclose(df1["seabed_lon"], df2["seabed_lon"])

    open_df = df1[~df1["grounded"]]
    assert len(open_df) > 300
    assert (open_df["seabed_depth_m"] >= 5.0).all()
    assert (open_df["sink_excursion_m"] >= 0.0).all()
    # On shelf (<300 m), terminal descent is <90 s so underwater excursion must stay < 500 m
    shelf = open_df[open_df["seabed_depth_m"] < 300.0]
    if len(shelf) > 0:
        assert shelf["sink_excursion_m"].max() < 500.0


def test_bayesian_posteriors_normalization_ocean_mask_and_anticircularity():
    """All posteriors sum to 1, put zero mass on land, and consensus is strictly independent of B.N.P. 62/919."""
    era5 = ERA5WindField()
    ocean = OceanCurrentField()
    tide = TidalStreamModel()
    bathy_reg = load_gmrt("regional")
    bathy_pri = load_gmrt("priority")
    bathy_wide = load_gmrt("wide")

    bundle, scen_df, oil_df = run_sensitivity_suite(
        era5, ocean, tide, bathy_reg, bathy_pri, bathy_wide,
        n_vessel_particles=1500, n_oil_particles=600, debris_per_cell=6, seed=19581015,
    )
    grid_lats = bundle["grid_lats"]
    grid_lons = bundle["grid_lons"]
    la2d, lo2d = np.meshgrid(grid_lats, grid_lons, indexing="ij")
    land_2d = bathy_pri.is_land(la2d, lo2d)

    for name, grid in bundle["posteriors"].items():
        assert np.isfinite(grid).all(), f"Non-finite values in {name}"
        assert (grid >= 0.0).all(), f"Negative probability in {name}"
        assert np.isclose(grid.sum(), 1.0, atol=1e-6), f"Posterior {name} sum={grid.sum()}"
        assert float(grid[land_2d].sum()) == 0.0, f"Posterior {name} leaked onto dry land!"

    # Verify anti-circularity: changing B.N.P. 62/919 cannot affect scenario_C_consensus
    ocean_mask = bundle["ocean_mask"]
    rebuilt_C = combine_posterior(
        bundle["priors"]["calibrated"],
        ocean_mask,
        [
            (bundle["likelihoods"]["seepage_sw"], 0.85),
            (bundle["likelihoods"]["debris_isla_estados"] / max(float(bundle["likelihoods"]["debris_isla_estados"].max()), 1e-9), 0.70),
        ],
    )
    assert np.allclose(rebuilt_C, bundle["posteriors"]["scenario_C_consensus"], atol=1e-12)

    # Scenario D (with B.N.P. 62/919) must shift MAP closer to Mv 161° than Scenario C
    s_c = bundle["stats_by_scenario"]["scenario_C_consensus"]
    s_d = bundle["stats_by_scenario"]["scenario_D_with_bnp161"]
    assert s_d["dist_map_to_bnp161_km"] <= s_c["dist_map_to_bnp161_km"] + 0.5
    assert len(scen_df) == 10
    assert len(oil_df) >= 3


def test_edge_inputs_weathering_and_combine_posterior():
    """Empty weathering arrays return empty cleanly; NaN/Inf inputs and invalid weights fail closed."""
    empty_res = bunker_c_weathering_fraction(np.array([]))
    assert empty_res["bunker_c_remaining_frac"].size == 0
    assert empty_res["diesel_remaining_frac"].size == 0

    with pytest.raises(ValueError, match="finite"):
        bunker_c_weathering_fraction(np.nan)
    with pytest.raises(ValueError, match="finite"):
        bunker_c_weathering_fraction(np.inf)
    with pytest.raises(ValueError, match="finite"):
        bunker_c_weathering_fraction(np.array([1.0, np.nan]))
    with pytest.raises(ValueError, match="sst_c must be finite"):
        bunker_c_weathering_fraction(24.0, sst_c=np.nan)
    with pytest.raises(ValueError, match="wind_ms must be finite"):
        bunker_c_weathering_fraction(24.0, wind_ms=np.nan)
    with pytest.raises(ValueError, match="wind_ms must be finite"):
        bunker_c_weathering_fraction(24.0, wind_ms=np.inf)

    mask = np.ones((4, 4), dtype=bool)
    prior = np.full((4, 4), 1.0 / 16.0)
    lik = np.ones((4, 4))
    with pytest.raises(ValueError, match="0 <= w <= 1"):
        combine_posterior(prior, mask, [(lik, 1.5)])
    with pytest.raises(ValueError, match="0 <= w <= 1"):
        combine_posterior(prior, mask, [(lik, np.nan)])

    bad_prior = prior.copy()
    bad_prior[0, 0] = np.nan
    with pytest.raises(ValueError, match="prior_grid must contain only finite"):
        combine_posterior(bad_prior, mask, [(lik, 0.5)])

    bad_lik = lik.copy()
    bad_lik[1, 1] = np.nan
    with pytest.raises(ValueError, match="likelihood grid must contain only finite"):
        combine_posterior(prior, mask, [(bad_lik, 0.5)])


def test_standalone_seepage_and_surface_oil_simulators():
    """Standalone verification of seepage_oil_likelihood_grid and simulate_surface_oil_96hr."""
    era5 = ERA5WindField()
    ocean = OceanCurrentField()
    tide = TidalStreamModel()
    b_pri = load_gmrt("priority")
    b_wide = load_gmrt("wide")

    lats, lons = make_posterior_grid()
    l_seep = seepage_oil_likelihood_grid(ocean, era5, b_pri, lats[::3], lons[::3], -55.0344, -65.5573)
    assert l_seep.shape == (len(lats[::3]), len(lons[::3]))
    assert np.isfinite(l_seep).all()
    assert 0.99 <= l_seep.max() <= 1.0 + 1e-9

    oil_df = simulate_surface_oil_96hr(era5, ocean, tide, b_wide, n_particles=300, wind_mode="calibrated", seed=77)
    assert len(oil_df) == 300
    fl = oil_df[~oil_df["stranded"]]
    assert len(fl) > 20
    assert (fl["dist_cbs_96h_nm"] < 220.0).all()
