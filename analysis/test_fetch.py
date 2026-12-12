"""Regression tests for fetch.py SHA-256 verification, run.py -O fail-closed guard, py.sh hygiene, and tactical_map.py."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from fetch import CACHE, RESULTS, verify_source_manifest, write_source_manifest

ROOT = Path(__file__).resolve().parent.parent


def test_source_manifest_verifies_real_cache():
    """All 18 cached datasets must verify cleanly against results/sources.sha256."""
    verified = verify_source_manifest(RESULTS / "sources.sha256", CACHE)
    assert len(verified) == 18


def test_corrupted_cache_fails_closed_and_preserves_manifest(tmp_path: Path):
    """Regression test (Audit Finding #3): corrupt HTML payload in cache must raise and never overwrite manifest."""
    fake_cache = tmp_path / "cache"
    fake_cache.mkdir()
    good_file = fake_cache / "igrf14coeffs.txt"
    good_file.write_text("# valid igrf header\ng 1 0 -29400\n", encoding="utf-8")

    manifest = tmp_path / "sources.sha256"
    from fetch import sha256_file

    orig_digest = sha256_file(good_file)
    manifest.write_text(f"{orig_digest}  igrf14coeffs.txt\n", encoding="utf-8")

    # Verify clean single-entry baseline passes when require_all=False
    ok = verify_source_manifest(manifest, fake_cache, require_all=False)
    assert ok["igrf14coeffs.txt"] == orig_digest

    # Default require_all=True MUST fail closed on a truncated 1-line manifest
    with pytest.raises(RuntimeError, match="truncated/incomplete"):
        verify_source_manifest(manifest, fake_cache, require_all=True)

    # Empty manifest MUST fail closed even when require_all=False
    empty_manifest = tmp_path / "empty.sha256"
    empty_manifest.write_text("# comment only\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty"):
        verify_source_manifest(empty_manifest, fake_cache, require_all=False)

    # Corrupt file with HTML 503 error page -> must FAIL CLOSED
    good_file.write_text("<html><body>503 Service Unavailable</body></html>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 source manifest verification failed"):
        verify_source_manifest(manifest, fake_cache, require_all=False)

    # Manifest must remain untouched
    assert orig_digest in manifest.read_text(encoding="utf-8")


def test_run_py_fails_closed_under_python_O():
    """Running analysis/run.py with -O (assertions stripped) must fail closed."""
    cmd = [sys.executable, "-O", str(ROOT / "analysis" / "run.py")]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode != 0
    assert "Run without -O" in (proc.stderr + proc.stdout)


def test_py_sh_never_exports_dot_in_ld_library_path():
    """Regression test (Audit Finding #5): scripts/py.sh must never inject '.' into LD_LIBRARY_PATH."""
    py_sh = ROOT / "scripts" / "py.sh"
    env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    proc = subprocess.run(
        [str(py_sh), "-c", "import os; print(os.environ.get('LD_LIBRARY_PATH', ''))"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    ld = proc.stdout.strip()
    parts = [p for p in ld.split(":") if p]
    assert "." not in parts
    assert "" not in ld.split(":") if ld else True


def test_tactical_map_generates_valid_html(tmp_path: Path):
    """Smoke test for tactical_map.build_tactical_map on a lightweight real posterior."""
    from bathymetry import load_gmrt, multibeam_coverage_report
    from bayesian import run_sensitivity_suite
    from geodesy import run_geodesy_summary
    from metocean import ERA5WindField, OceanCurrentField, TidalStreamModel, empirical_drifter_validation
    from sonar_plan import design_priority_sonar_boxes
    from tactical_map import build_tactical_map

    _, pos_df, _, _ = run_geodesy_summary()
    era5 = ERA5WindField()
    ocean = OceanCurrentField()
    tide = TidalStreamModel()
    b_reg = load_gmrt("regional")
    b_pri = load_gmrt("priority")
    b_wide = load_gmrt("wide")
    mb_summary, _ = multibeam_coverage_report(b_pri, pos_df)
    drifter_val = empirical_drifter_validation(horizons_hr=(96,))
    bundle, _, _ = run_sensitivity_suite(
        era5, ocean, tide, b_reg, b_pri, b_wide,
        n_vessel_particles=500, n_oil_particles=200, debris_per_cell=4, seed=99,
    )
    boxes_df, boxes_geo, tracks_geo, _ = design_priority_sonar_boxes(
        bundle["grid_lats"], bundle["grid_lons"], bundle["posteriors"]["scenario_C_consensus"], b_pri, n_boxes=2
    )
    out_html = tmp_path / "tactical_test.html"
    build_tactical_map(pos_df, b_pri, bundle, boxes_df, boxes_geo, tracks_geo, drifter_val, out_html, mb_summary=mb_summary)
    content = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "ARA GUARANÍ (R-7)" in content
    assert "Tier 1A" in content
    assert "const DATA =" in content
