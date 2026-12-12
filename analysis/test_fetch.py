"""Regression tests for fetch.py SHA-256 verification, run.py -O fail-closed guard, py.sh hygiene, and tactical_map.py."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from fetch import (
    CACHE,
    ERA5_CORRIDOR_PTS,
    ERA5_LATS_GRID,
    ERA5_LONS_GRID,
    RESULTS,
    download,
    fetch_era5_grid,
    session,
    sha256_file,
    verify_source_manifest,
    write_source_manifest,
)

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


def test_download_rejects_http_200_html_error_page(tmp_path: Path):
    """Regression test (Audit R3 HIGH): download() must catch HTML error pages even on .tmp suffix."""
    attempts = {"count": 0}

    class _HTMLHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            attempts["count"] += 1
            body = b"\xef\xbb\xbf  <!DOCTYPE html><html><body>503 Maintenance</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _HTMLHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        dest = tmp_path / "igrf14coeffs.txt"
        with pytest.raises(RuntimeError, match="HTML error page"):
            download(f"http://127.0.0.1:{port}/igrf14coeffs.txt", dest, session(), retries=2, backoff_s=0.0)
        assert not dest.exists()
        assert not dest.with_suffix(".txt.tmp").exists()
        assert attempts["count"] == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_era5_fetch_strips_generationtime_ms_for_deterministic_hash(tmp_path: Path):
    """Regression test (Audit R3 BLOCKER): two Open-Meteo replies differing in generationtime_ms hash identically."""
    n_pts = len(ERA5_LATS_GRID) * len(ERA5_LONS_GRID) + len(ERA5_CORRIDOR_PTS)
    call_idx = {"n": 0}

    class _ERA5Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            call_idx["n"] += 1
            gen_ms = 2.7786 if call_idx["n"] == 1 else 9.4123
            # Also vary key order between calls to ensure canonical sort_keys serialization
            if call_idx["n"] == 1:
                payload = [
                    {
                        "latitude": -55.0,
                        "longitude": -65.0,
                        "generationtime_ms": gen_ms,
                        "hourly": {"time": ["1958-10-15T18:00"], "pressure_msl": [987.8]},
                    }
                    for _ in range(n_pts)
                ]
            else:
                payload = [
                    {
                        "hourly": {"pressure_msl": [987.8], "time": ["1958-10-15T18:00"]},
                        "generationtime_ms": gen_ms,
                        "longitude": -65.0,
                        "latitude": -55.0,
                    }
                    for _ in range(n_pts)
                ]
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _ERA5Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1/archive"
        p1 = fetch_era5_grid(tmp_path / "run1.json", session(), base_url=base_url, retries=2, backoff_s=0.0)
        p2 = fetch_era5_grid(tmp_path / "run2.json", session(), base_url=base_url, retries=2, backoff_s=0.0)
        assert sha256_file(p1) == sha256_file(p2)
        parsed = json.loads(p1.read_text(encoding="utf-8"))
        assert len(parsed["points"]) == n_pts
        assert all("generationtime_ms" not in pt for pt in parsed["points"])
    finally:
        srv.shutdown()
        srv.server_close()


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
    build_tactical_map(
        pos_df, b_pri, bundle, boxes_df, boxes_geo, tracks_geo, drifter_val, out_html,
        mb_summary=mb_summary, bathy_regional=b_reg,
    )
    content = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "ARA GUARANÍ (R-7)" in content
    assert "Tier 1A" in content
    assert "const DATA =" in content
    # Regression assertions from Blind Web QA Audit (Blockers #1-#3, High #4-#6, Medium #7-#11)
    assert "cartocdn.com" not in content
    assert "maxNativeZoom: 10" in content
    assert "collapsed: true" in content
    assert "L.geoJSON(DATA.tracks, { interactive: false" in content
    assert 'integrity="sha256-' in content
    assert 'rel="icon"' in content
    assert 'property="og:image"' in content
    assert 'name="twitter:card"' in content
    assert '<main class="map-wrap">' in content
    assert "bathyBasePane" in content
    assert "heatPane" in content
    assert "drifterLayer.setStyle(drifterStyle)" in content
    assert "Posición B.N.P. 62/919 (con prior)" in content
    assert "kpi-mb90" in content
    assert "keyboard: false" in content
    assert "offline-mode" in content
    assert "activeScenarioCode" in content
    assert "Acercar mapa" in content
    assert "Isobata Coast" not in content
    assert "Consensus Physics MAP" not in content
    assert "Isla Nueva (centroid)" not in content
    assert "data:image/webp;base64," in content
    # Entry redirect page must also carry OG/Twitter cards, favicon, and history-replacing redirect
    idx_html = (ROOT / "index.html").read_text(encoding="utf-8")
    assert 'property="og:image"' in idx_html
    assert 'name="twitter:card"' in idx_html
    assert 'rel="icon"' in idx_html
    assert "window.location.replace('results/tactical_map.html')" in idx_html
