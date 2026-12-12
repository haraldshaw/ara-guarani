"""Fetch and cache all public archival, geophysical, oceanographic, and bathymetric datasets.

All downloads are stored under `cache/` (git-ignored) and verified via SHA-256 checksums
written to `results/sources.sha256`. Set `GUARANI_CACHE` to reuse an existing cache directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import requests

from data_catalog import ISD_STATIONS_1958

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("GUARANI_CACHE", str(ROOT / "cache")))
RESULTS = ROOT / "results"

USER_AGENT = "ARAGuaraniForensicStudy/1.0 (scientific research; reproducible maritime archaeology)"

# 1. NOAA / IAGA IGRF-14 official spherical harmonic coefficients
IGRF14_URL = "https://www.ngdc.noaa.gov/IAGA/vmod/coeffs/igrf14coeffs.txt"

# 2. Open-Meteo ERA5 Historical Reanalysis (hourly, 1940-present, no key required)
# Regular spatial grid over Drake Passage / Tierra del Fuego / Malvinas Current (5x7 = 35 pts)
# plus 4 fine offshore corridor points along ARA Guaraní's track.
ERA5_LATS_GRID = [-56.5, -55.5, -54.5, -53.0, -51.5]
ERA5_LONS_GRID = [-68.0, -66.5, -65.0, -63.5, -62.0, -60.5, -59.0]
ERA5_CORRIDOR_PTS = [
    (-55.35, -66.78),  # 10 nm SW Isla Nueva offshore
    (-55.12, -65.56),  # 7 nm S Cabo Hall offshore
    (-55.08, -65.33),  # Mv 161 / 6.5 nm Cabo Buen Suceso offshore
    (-54.90, -64.95),  # Estrecho de Le Maire south mouth
]

# 3. NOAA AOML Global Drifter Program ERDDAP (October climatology, eddy variance, and real 6-hr tracks)
GDP_MONTHLY_URL = (
    "https://erddap.aoml.noaa.gov/gdp/erddap/griddap/drifter_monthlymeans.csv"
    "?U[(10):1:(10)][(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",V[(10):1:(10)][(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",SST[(10):1:(10)][(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",eU[(10):1:(10)][(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",eV[(10):1:(10)][(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
)
GDP_VARIANCE_URL = (
    "https://erddap.aoml.noaa.gov/gdp/erddap/griddap/drifter_currentvariance.csv"
    "?Up2bar[(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",Vp2bar[(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",rA[(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",rB[(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",angle[(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
    ",N[(-69.0):1:(-57.0)][(-57.0):1:(-50.5)]"
)
# Real satellite-tracked 6-hour drifters transiting the southern Tierra del Fuego / Le Maire corridor
# Upper-bounded in time so upstream NOAA AOML appends never invalidate the pinned SHA-256 manifest.
GDP_DRIFTERS_CORRIDOR_URL = (
    "https://erddap.aoml.noaa.gov/gdp/erddap/tabledap/drifter_6hour_qc.csv"
    "?ID,time,latitude,longitude,ve,vn,sst"
    "&latitude%3E=-56.0&latitude%3C=-54.5&longitude%3E=-67.2&longitude%3C=-63.5"
    "&time%3C=2025-06-30T23:59:59Z"
)
# Wider South Atlantic / Malvinas follow-on box (2015-2025) to track real drifters downstream 4-10 days!
GDP_DRIFTERS_MALVINAS_URL = (
    "https://erddap.aoml.noaa.gov/gdp/erddap/tabledap/drifter_6hour_qc.csv"
    "?ID,time,latitude,longitude,ve,vn,sst"
    "&latitude%3E=-56.2&latitude%3C=-50.5&longitude%3E=-67.2&longitude%3C=-57.0"
    "&time%3E=2015-01-01T00:00:00Z&time%3C=2025-06-30T23:59:59Z"
)

# 4. GMRT v4.3 Global Multi-Resolution Topography (Lamont-Doherty / MGDS)
GMRT_BASE = "https://www.gmrt.org/services/GridServer"
GMRT_REQUESTS = {
    "gmrt_regional_topo.nc": (
        f"{GMRT_BASE}?minlongitude=-67.5&maxlongitude=-63.4&minlatitude=-55.8&maxlatitude=-54.5"
        "&format=netcdf&resolution=default&layer=topo"
    ),
    "gmrt_regional_mask.nc": (
        f"{GMRT_BASE}?minlongitude=-67.5&maxlongitude=-63.4&minlatitude=-55.8&maxlatitude=-54.5"
        "&format=netcdf&resolution=default&layer=topo-mask"
    ),
    "gmrt_priority_topo.nc": (
        f"{GMRT_BASE}?minlongitude=-66.0&maxlongitude=-64.8&minlatitude=-55.35&maxlatitude=-54.85"
        "&format=netcdf&resolution=high&layer=topo"
    ),
    "gmrt_priority_mask.nc": (
        f"{GMRT_BASE}?minlongitude=-66.0&maxlongitude=-64.8&minlatitude=-55.35&maxlatitude=-54.85"
        "&format=netcdf&resolution=high&layer=topo-mask"
    ),
    "gmrt_wide_topo.nc": (
        f"{GMRT_BASE}?minlongitude=-69.0&maxlongitude=-57.5&minlatitude=-57.0&maxlatitude=-50.5"
        "&format=netcdf&resolution=low&layer=topo"
    ),
}


# 5. UHSLC Research Quality Hourly Tide Gauge — Station 600 (Ushuaia, 1996-2024)
# Used to fit exact astronomical harmonic constituents (M2,S2,N2,K2,K1,O1,P1,Q1,M4)
# and deterministically hindcast the 1958-10-15 astronomical tidal phase.
UHSLC_USHUAIA_URL = "https://uhslc.soest.hawaii.edu/data/csv/rqds/atlantic/hourly/h600a.csv"

# 6. IBCSO v2 (Dorschel et al. 2022, PANGAEA 937574) source-type (TID) & cruise-ID (RID) rasters
# Cross-checks GMRT v4.3 multibeam coverage against all compiled Southern Ocean bathymetry
# (including RV Polarstern PS97, GAP98, EW9101, and Olex.xyz commercial trawler soundings).
IBCSO_RID_URL = "https://download.pangaea.de/dataset/937574/files/IBCSO_v2_RID_WGS84.tif"
IBCSO_TID_URL = "https://download.pangaea.de/dataset/937574/files/IBCSO_v2_TID_WGS84.tif"


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


ERA5_VOLATILE_KEYS = frozenset({"generationtime_ms"})


def _canonicalize_era5_payload(payload: list[dict]) -> dict:
    """Strip per-request server timing keys and wrap ERA5 batch response for deterministic hashing."""
    cleaned_points = [
        {k: v for k, v in item.items() if k not in ERA5_VOLATILE_KEYS}
        if isinstance(item, dict)
        else item
        for item in payload
    ]
    return {
        "requested_grid_lats": ERA5_LATS_GRID,
        "requested_grid_lons": ERA5_LONS_GRID,
        "requested_corridor_pts": ERA5_CORRIDOR_PTS,
        "points": cleaned_points,
    }


def _validate_downloaded_payload(dest: Path, target_name: str | None = None) -> None:
    """Reject empty files or HTML error pages saved where data files are expected.

    Checks unconditionally (regardless of `.tmp` suffix during atomic downloads) because none of
    the scientific datasets fetched by this pipeline are HTML documents.
    """
    label = target_name or dest.name
    size = dest.stat().st_size
    if size <= 0:
        raise RuntimeError(f"Downloaded empty payload for {label}")
    raw_head = dest.read_bytes()[:512]
    if raw_head.startswith(b"\xef\xbb\xbf"):
        raw_head = raw_head[3:]
    head = raw_head.lstrip().lower()
    if (
        head.startswith(b"<!doctype html")
        or head.startswith(b"<html")
        or head.startswith(b"<head")
        or head.startswith(b"<body")
        or (head.startswith(b"<?xml") and b"<html" in head)
    ):
        raise RuntimeError(f"Received HTML error page instead of data payload for {label}")


def download(
    url: str,
    dest: Path,
    sess: requests.Session,
    timeout: int = 90,
    retries: int = 3,
    backoff_s: float = 2.0,
) -> Path:
    """Download `url` to `dest` atomically if not already cached."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    last_err = None
    for attempt in range(retries):
        try:
            with sess.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)
            _validate_downloaded_payload(tmp, target_name=dest.name)
            tmp.replace(dest)
            return dest
        except Exception as err:
            last_err = err
            if tmp.exists():
                tmp.unlink()
            if attempt + 1 < retries and backoff_s > 0.0:
                time.sleep(backoff_s * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def fetch_era5_grid(
    dest: Path,
    sess: requests.Session,
    base_url: str = "https://archive-api.open-meteo.com/v1/archive",
    retries: int = 3,
    backoff_s: float = 2.0,
) -> Path:
    """Download ERA5 hourly reanalysis for Oct 13-21, 1958 across the full 2D grid + corridor."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    coords: list[tuple[float, float]] = []
    for la in ERA5_LATS_GRID:
        for lo in ERA5_LONS_GRID:
            coords.append((la, lo))
    coords.extend(ERA5_CORRIDOR_PTS)

    lat_str = ",".join(f"{la:.2f}" for la, _ in coords)
    lon_str = ",".join(f"{lo:.2f}" for _, lo in coords)
    url = (
        f"{base_url}"
        f"?latitude={lat_str}&longitude={lon_str}"
        "&start_date=1958-10-13&end_date=1958-10-21"
        "&hourly=pressure_msl,wind_speed_10m,wind_direction_10m,wind_gusts_10m,wind_speed_100m,temperature_2m"
        "&wind_speed_unit=ms&timezone=UTC"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    last_err = None
    for attempt in range(retries):
        try:
            r = sess.get(url, timeout=90)
            r.raise_for_status()
            payload = r.json()
            if not isinstance(payload, list) or len(payload) != len(coords):
                raise RuntimeError(
                    f"Unexpected ERA5 batch response length: {len(payload) if isinstance(payload, list) else type(payload)}"
                )
            out = _canonicalize_era5_payload(payload)
            tmp.write_text(json.dumps(out, separators=(",", ":"), sort_keys=True), encoding="utf-8")
            _validate_downloaded_payload(tmp, target_name=dest.name)
            tmp.replace(dest)
            return dest
        except Exception as err:
            last_err = err
            if tmp.exists():
                tmp.unlink()
            if attempt + 1 < retries and backoff_s > 0.0:
                time.sleep(backoff_s * (attempt + 1))
    raise RuntimeError(f"Failed to fetch ERA5 grid from {base_url}: {last_err}")


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest for `path`."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_files(cache_dir: Path | None = None) -> list[Path]:
    cdir = Path(cache_dir) if cache_dir is not None else CACHE
    files = [
        cdir / "igrf14coeffs.txt",
        cdir / "era5_1958_oct13_21.json",
        cdir / "gdp_monthlymeans_oct.csv",
        cdir / "gdp_currentvariance.csv",
        cdir / "gdp_drifters_corridor_6hr.csv",
        cdir / "gdp_drifters_malvinas_6hr.csv",
        cdir / "uhslc_h600a_ushuaia.csv",
        cdir / "ibcso_v2_rid.tif",
        cdir / "ibcso_v2_tid.tif",
    ]
    for stn in ISD_STATIONS_1958.values():
        files.append(cdir / stn["filename"])
    for fname in GMRT_REQUESTS:
        files.append(cdir / fname)
    return files


def prepare(verbose: bool = True, cache_dir: Path | None = None) -> list[Path]:
    """Download all 18 public datasets into `cache_dir` (default CACHE) if missing."""
    cdir = Path(cache_dir) if cache_dir is not None else CACHE
    cdir.mkdir(parents=True, exist_ok=True)
    sess = session()
    tasks = [
        ("IGRF-14 geomagnetic model", IGRF14_URL, cdir / "igrf14coeffs.txt"),
        ("NOAA GDP October mean currents", GDP_MONTHLY_URL, cdir / "gdp_monthlymeans_oct.csv"),
        ("NOAA GDP eddy variance tensor", GDP_VARIANCE_URL, cdir / "gdp_currentvariance.csv"),
        ("NOAA GDP corridor 6-hr drifters", GDP_DRIFTERS_CORRIDOR_URL, cdir / "gdp_drifters_corridor_6hr.csv"),
        ("NOAA GDP Malvinas 6-hr drifters", GDP_DRIFTERS_MALVINAS_URL, cdir / "gdp_drifters_malvinas_6hr.csv"),
        ("UHSLC 600 Ushuaia hourly tide gauge", UHSLC_USHUAIA_URL, cdir / "uhslc_h600a_ushuaia.csv"),
        ("IBCSO v2 source cruise IDs (RID)", IBCSO_RID_URL, cdir / "ibcso_v2_rid.tif"),
        ("IBCSO v2 source types (TID)", IBCSO_TID_URL, cdir / "ibcso_v2_tid.tif"),
    ]
    for stn in ISD_STATIONS_1958.values():
        url = f"https://noaa-global-hourly-pds.s3.amazonaws.com/1958/{stn['id']}.csv"
        tasks.append((f"NOAA ISD 1958 {stn['name']}", url, cdir / stn["filename"]))
    for fname, url in GMRT_REQUESTS.items():
        tasks.append((f"GMRT {fname}", url, cdir / fname))

    for label, url, dest in tasks:
        existed = dest.exists() and dest.stat().st_size > 0
        download(url, dest, sess)
        if verbose:
            tag = "cached" if existed else "downloaded"
            print(f"  [{tag:10s}] {label:38s} ({dest.stat().st_size / 1024:8.1f} KB)")

    era_dest = cdir / "era5_1958_oct13_21.json"
    existed = era_dest.exists() and era_dest.stat().st_size > 0
    fetch_era5_grid(era_dest, sess)
    if verbose:
        tag = "cached" if existed else "downloaded"
        print(f"  [{tag:10s}] {'ERA5 1958-10-13..21 39-pt grid':38s} ({era_dest.stat().st_size / 1024:8.1f} KB)")
    return manifest_files(cdir)


def verify_source_manifest(
    manifest_path: Path | None = None,
    cache_dir: Path | None = None,
    require_all: bool = True,
) -> dict[str, str]:
    """Verify every cached dataset against the pinned SHA-256 manifest.

    Fails closed (`RuntimeError`) if the manifest is empty, truncated (when `require_all=True`,
    all 18 files from `manifest_files` must be present), or if any cached file is missing,
    contains an HTML error payload, or does not match its recorded SHA-256 digest.
    """
    mpath = Path(manifest_path) if manifest_path is not None else (RESULTS / "sources.sha256")
    cdir = Path(cache_dir) if cache_dir is not None else CACHE
    if not mpath.exists():
        raise FileNotFoundError(f"SHA-256 manifest not found: {mpath}")

    expected: dict[str, str] = {}
    for raw_line in mpath.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed manifest line in {mpath}: {raw_line!r}")
        expected[parts[1]] = parts[0].lower()

    if not expected:
        raise RuntimeError(f"SHA-256 manifest is empty (fail-closed): {mpath}")

    if require_all:
        required_names = {p.name for p in manifest_files(cdir)}
        missing_from_manifest = sorted(required_names - set(expected.keys()))
        if missing_from_manifest:
            raise RuntimeError(
                f"SHA-256 manifest {mpath.name} is truncated/incomplete (missing {len(missing_from_manifest)} entries): "
                + ", ".join(missing_from_manifest[:6])
            )

    mismatches: list[str] = []
    verified: dict[str, str] = {}
    for fname, exp_hash in expected.items():
        fpath = cdir / fname
        if not fpath.exists():
            mismatches.append(f"MISSING {fname}")
            continue
        try:
            _validate_downloaded_payload(fpath)
        except Exception as exc:
            mismatches.append(f"INVALID {fname}: {exc}")
            continue
        actual = sha256_file(fpath)
        if actual != exp_hash:
            mismatches.append(f"MISMATCH {fname}: expected {exp_hash[:12]}..., got {actual[:12]}...")
        else:
            verified[fname] = actual

    if mismatches:
        raise RuntimeError(
            "SHA-256 source manifest verification failed (refusing to overwrite manifest):\n  - "
            + "\n  - ".join(mismatches)
        )
    return verified


def write_source_manifest(out_path: Path | None = None, cache_dir: Path | None = None) -> Path:
    """Compute SHA-256 digests of every downloaded input file for reproducibility."""
    out = Path(out_path) if out_path is not None else (RESULTS / "sources.sha256")
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for p in manifest_files(cache_dir):
        _validate_downloaded_payload(p)
        lines.append(f"{sha256_file(p)}  {p.name}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download and verify ARA Guaraní public datasets.")
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="Recompute and overwrite results/sources.sha256 instead of verifying against it.",
    )
    args = parser.parse_args()
    print("Preparing ARA Guaraní (1958) public data cache...")
    prepare(verbose=True)
    manifest = RESULTS / "sources.sha256"
    if args.refresh_manifest:
        m = write_source_manifest(manifest)
        print(f"Wrote SHA-256 manifest: {m}")
    else:
        v = verify_source_manifest(manifest, require_all=True)
        print(f"Verified {len(v)} cached datasets against SHA-256 manifest: {manifest}")
