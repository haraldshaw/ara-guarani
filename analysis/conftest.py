"""Pytest session setup: ensure public datasets exist in cache/ before test collection runs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from fetch import manifest_files, prepare


@pytest.fixture(scope="session", autouse=True)
def ensure_public_cache() -> None:
    """Populate `cache/` automatically if any required public dataset is missing.

    Set `GUARANI_AUTO_FETCH=0` to disable automatic downloads in offline CI runs.
    """
    missing = [p for p in manifest_files() if not (p.exists() and p.stat().st_size > 0)]
    if not missing:
        return
    if os.environ.get("GUARANI_AUTO_FETCH", "1") == "0":
        pytest.fail(
            f"Missing {len(missing)} cached datasets (e.g. {missing[0].name}) and GUARANI_AUTO_FETCH=0. "
            "Run `python analysis/fetch.py` or set GUARANI_CACHE to an existing cache directory."
        )
    prepare(verbose=False)
