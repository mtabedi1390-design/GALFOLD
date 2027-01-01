#!/usr/bin/env python3
"""Acquire a TNG50-1 snapshot-99 stellar-particle cohort as canonical catalogs.

Runs where ``TNG_API_KEY`` is available (the Kaggle kernel reads it from the
notebook secret ``TNG_API_KEY``; GitHub Actions never handles it). The key is
read from the environment only, sent as an ``api-key`` header, never written
to disk, never printed, never placed in a URL, a manifest or a command-line
argument.

Pipeline (fail-closed at every stage):

1. ``verify_authentication`` — one authenticated metadata request. An
   authentication rejection (401/403) stops the run immediately (exit 4)
   before any cutout is requested.
2. ``validate_subhalo`` — the subhalo must exist in TNG50-1 at snapshot 99 and
   contain stars; its API stellar mass is recorded for the consistency check.
   Transient failures (403/429/5xx/transport) are retried with bounded
   backoff; only 401 aborts the whole run.
3. ``fetch_cutout`` — resumable download of
   ``/api/TNG50-1/snapshots/99/subhalos/{id}/cutout.hdf5?stars=Coordinates,Masses,GFM_StellarFormationTime,ParticleIDs``.
   Every failure is classified by HTTP cause (401 authentication, 404 missing
   object, 429 rate limit, 5xx server, transport) — never assumed to be an
   invalid key.
4. ``validate_raw_cutout`` — readable HDF5, PartType4 with the required fields,
   finite coordinates, positive masses, and no formation scale factor above the
   snapshot's (negative values are TNG's wind-phase flags: step 5 removes them
   and the count is recorded; rejecting them would discard whole galaxies).
5. ``convert_raw_cutout`` — genuine stars only (``GFM_StellarFormationTime > 0``;
   wind-phase particles removed), centred on the median genuine star, physical
   units from the snapshot header (x_kpc = x_ckpc/h / h, M = m_1e10Msun/h * 1e10/h).
6. Mass consistency — the cutout's total stellar mass must agree with the API
   subhalo stellar mass (the genuine-star mass is lower by the wind-phase mass).
7. Enclosed mass fractions of the reconstruction domain (|x| < E for the
   training half-extent and the reference 16.13 kpc) per galaxy.
8. ``verify_completeness`` — every acquired catalog reloads under the strict
   schema (``require_genuine_stars=True``), hashes match the manifest, counts
   agree, no credential value appears in any output file (byte search; only
   the boolean result is reported), and the content declaration confirms that
   the dataset contains *intrinsic stellar particle catalogs only* — no
   projected maps, no SKIRT images, no synthetic data.

Cohort: mass-stratified selection from the public TNG50-SKIRT Atlas catalogue
(Baes et al. 2024), deterministic ranks, independent of the seed. The
requested ``cohort_size`` galaxies are the *primaries*; the mass-midpoints
between consecutive primaries are *spares*. A primary that fails acquisition
or validation is replaced by the nearest unused spare in mass rank (ties ->
lower mass), each spare at most once, so the final cohort always holds exactly
``cohort_size`` validated galaxies when enough candidates exist, stays
mass-stratified, and every rejection is recorded with its cause. The run fails
closed when the cohort cannot be filled.

Request pacing: a process-wide pacer bounds the request start rate (default
0.25 s between request starts, i.e. at most 4 requests/s across all workers)
on top of the bounded worker count.

Disk guard: the run aborts (fail-closed) before the output directory's free
space drops below ``--min-free-gib``.

Outputs (flat dataset directory): ``<subhalo_id>.hdf5`` per galaxy,
``manifest.json`` (final cohort records + rejected candidates + substitutions),
``dataset_info.json`` (provenance), ``dataset_validation.json`` (validation +
enclosed-fraction statistics).

Exit codes: 0 success; 2 cohort could not be filled; 3 no key; 4 authentication
rejected; 5 completeness verification failed; 6 multi-session acquisition stopped
at ``--max-new`` with the cohort incomplete (resumable; nothing is wrong).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from galfold import cohort as C  # noqa: E402
from galfold.adapters.tng_raw import convert_raw_cutout  # noqa: E402
# Do not import galfold.geolift here: that package initializer loads PyTorch.
# The acquisition host is intentionally CPU/lightweight; this geometric mask
# is the same strict cubic-domain predicate as geolift.particle.in_box.
def in_box(coords, extent):
    import numpy as np
    return np.all(np.abs(coords) < extent, axis=1)

from galfold.schema import GENUINE_STAR_FILTER, SCHEMA_VERSION  # noqa: E402

CUTOUT_FIELDS = "Coordinates,Masses,GFM_StellarFormationTime,ParticleIDs"
# Kept in sync with galfold.geolift.data.HALF_EXTENT_KPC; duplicated here
# so the acquisition host does not need to install the full PyTorch stack.
HALF_EXTENT_KPC = 16.13
TRAINING_HALF_EXTENT_KPC = 24.0
MASS_CONSISTENCY_TOL = 0.02  # |M_cutout - M_api| / M_api (when the API provides the mass)
MASS_CONSISTENCY_TOL_CATALOG = 0.05  # |M_cutout - M_catalogue| / M_catalogue (public Atlas catalogue)

CONTENT_DECLARATION = {
    "content_class": "intrinsic_stellar_particle_catalogs",
    "particle_type": "PartType4 (stars), GFM_StellarFormationTime > 0 only",
    "contains": {"intrinsic_particle_distribution": True, "projected_mass_maps": False,
                 "skirt_images": False, "synthetic_observations": False,
                 "synthetic_particles": False, "dark_matter": False},
}

# Rejection causes that are deterministic properties of the object: retrying
# on a resumed run would only repeat the same result (and re-download it).
DETERMINISTIC_REJECTIONS = ("mass_inconsistent", "object_not_found")


class HttpFailure(RuntimeError):
    def __init__(self, status: int, url_path: str, body: str):
        self.status, self.url_path, self.body = status, url_path, body[:200]
        super().__init__(f"HTTP {status} for {url_path}: {self.body}")


def classify(status: int) -> str:
    if status == 401:
        return "authentication_rejected"
    if status == 403:
        return "permission_denied"
    if status == 404:
        return "object_not_found"
    if status == 429:
        return "rate_limited"
    if status >= 500:
        return "server_error"
    return f"http_{status}"


class RequestPacer:
    """Process-wide lower bound on the interval between HTTP request starts."""

    def __init__(self, min_interval_s: float):
        self.min_interval_s = float(min_interval_s)
        self._lock = threading.Lock()
        self._next_start = 0.0

    def wait(self) -> None:
        if self.min_interval_s <= 0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_start)
            self._next_start = start + self.min_interval_s
        delay = start - now
        if delay > 0:
            time.sleep(delay)


PACER = RequestPacer(0.25)


def classify_detail(value: object) -> str:
    if isinstance(value, HttpFailure):
        return classify(value.status)
    return f"transport:{type(value).__name__}"


def _get_json(path: str, key: str, timeout: int = 120) -> dict:
    """Authenticated GET of an API JSON resource (key in header only)."""
    url = f"{C.API}{path}"
    req = urllib.request.Request(url, headers={"api-key": key, "Accept": "application/json"})
    PACER.wait()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise HttpFailure(exc.code, path, body) from None


def verify_authentication(key: str) -> dict:
    """One authenticated request; raises HttpFailure on rejection (never retries)."""
    sim = _get_json("/TNG50-1/", key)
    name = sim.get("name") or sim.get("simulation") or "TNG50-1"
    if str(name) != "TNG50-1":
        raise RuntimeError(f"unexpected simulation metadata: {name!r}")
    return {"http_status": 200, "simulation": "TNG50-1",
            "snapshots_listed": isinstance(sim.get("snapshots"), list),
            "scope": "metadata endpoint only; cutout access is validated by the first cutout request"}


def select_cohort(catalogue: List[dict], n: int, seed: int, n_bins: int = 8) -> List[dict]:
    """Mass-stratified, deterministic cohort: evenly spaced ranks in stellar mass.

    Ranks ``floor((k + 1/2) * len(rows) / n)`` over the mass-sorted catalogue
    are strictly increasing for ``n <= len(rows)`` (spacing >= 1), so the
    cohort is unique and spans the whole mass range without seed-dependent
    gaps. ``seed`` is kept in the signature for manifest reproducibility.
    """
    rows = [r for r in catalogue if r["stellar_mass"] == r["stellar_mass"]]
    rows.sort(key=lambda r: r["stellar_mass"])
    if n >= len(rows):
        picked = list(rows)
    else:
        picked = [rows[int((k + 0.5) * len(rows) / n)] for k in range(n)]
    picked.sort(key=lambda r: r["subhalo_id"])
    return picked


def candidate_ranks(catalogue: List[dict], n: int) -> Dict[str, List[int]]:
    """Ranks (into the mass-sorted catalogue) of the ``n`` primaries and the spares.

    Primaries are exactly ``select_cohort(catalogue, n)``. Spares are the
    mass-midpoints between consecutive primaries plus one below the first and
    one above the last, so every primary has a spare on each side in mass.
    """
    rows = [r for r in catalogue if r["stellar_mass"] == r["stellar_mass"]]
    rows.sort(key=lambda r: r["stellar_mass"])
    L = len(rows)
    if n > L:
        # the catalogue cannot supply the cohort: take every row as a primary so the
        # run acquires what exists and then fails closed with an explicit problem
        return {"rows": rows, "primary_ranks": list(range(L)), "spare_ranks": []}
    prim = [int((k + 0.5) * L / n) for k in range(n)]
    spares = []
    if prim:
        spares.append(prim[0] // 2)
        for a, b in zip(prim[:-1], prim[1:]):
            mid = (a + b) // 2
            if mid != a and mid != b and mid not in spares:
                spares.append(mid)
        spares.append((prim[-1] + L - 1) // 2 if (prim[-1] + L - 1) // 2 != prim[-1] else L - 1)
    spares = sorted({s for s in spares if s not in prim})
    return {"rows": rows, "primary_ranks": prim, "spare_ranks": spares}


def validate_subhalo(subhalo_id: int, key: str, retries: int = 5) -> dict:
    """Subhalo must exist at snapshot 99 of TNG50-1 and contain stars.

    The official subhalo JSON uses ``snap`` and the ``len_STARS`` / ``mass_STARS``
    keys (capitalised suffixes); other API versions use ``snapnum`` / ``results``.
    Missing metadata never rejects a galaxy — the snapshot identity is already
    fixed by the endpoint path — but it is recorded so the consistency check
    states what it could verify.

    Transient failures (403/429/5xx/transport) are retried with bounded backoff.
    A 401 raises ``PermissionError`` (the run aborts: the key is rejected);
    a persistent 404 raises ``LookupError`` (this candidate is rejected).
    """
    path = f"/TNG50-1/snapshots/{C.SNAPSHOT}/subhalos/{subhalo_id}/"
    last: Optional[BaseException] = None
    for attempt in range(retries):
        try:
            d = _get_json(path, key)
            break
        except HttpFailure as exc:
            last = exc
            if exc.status == 401:
                raise PermissionError(f"authentication rejected (HTTP 401) for subhalo {subhalo_id}") from None
            if exc.status == 404:
                raise LookupError(f"subhalo {subhalo_id} not found at snapshot {C.SNAPSHOT}") from None
            if attempt + 1 < retries:
                time.sleep(min(60, 5 * (2 ** attempt)))
                continue
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(min(60, 5 * (2 ** attempt)))
                continue
    else:
        raise RuntimeError(f"subhalo metadata unavailable after {retries} attempts: {classify_detail(last)}")
    snap = d.get("snap", d.get("snapnum"))
    if snap is not None and int(snap) != int(C.SNAPSHOT):
        raise ValueError(f"subhalo {subhalo_id} is not at snapshot {C.SNAPSHOT}")
    n_stars = d.get("len_STARS", d.get("len_stars"))
    if n_stars is not None and int(n_stars) <= 0:
        raise ValueError(f"subhalo {subhalo_id} has no stellar particles")
    res = d.get("results") or {}
    mass = d.get("mass_stars", d.get("mass_STARS", res.get("mass_stars")))  # 1e10 Msun / h
    if mass is not None:
        mass = float(mass)
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError(f"subhalo {subhalo_id} has invalid API stellar mass")
    return {"snap": snap, "len_stars_api": (int(n_stars) if n_stars is not None else None),
            "mass_stars_api_1e10Msun_per_h": mass,
            "api_metadata_complete": None not in (snap, n_stars, mass)}


def _safe_detail(value: object, key: str, limit: int = 240) -> str:
    """Return bounded diagnostics without exposing API or signed-download tokens."""
    detail = str(value)
    if key:
        detail = detail.replace(key, "[REDACTED]")
    detail = re.sub(r"(?i)(token|api[_-]?key)\s*[=:]\s*([^&\s\"']+)",
                    r"\1=[REDACTED]", detail)
    detail = re.sub(r"https?://data-[^/\s\"']+/[^\s\"']+",
                    "[redacted TNG data URL]", detail)
    return detail[:limit]


def fetch_cutout(subhalo_id: int, dest: Path, key: str, retries: int = 5,
                 chunk: int = 1 << 20) -> dict:
    """Resumable TNG cutout download using the documented requests/redirect flow.

    TNG cutout endpoints may redirect to a signed data host. Requests follows
    that redirect as in the official API example. HTTP 403 is recorded as
    permission_denied (not a bad key) and retried with bounded backoff because
    transient 403s from the cutout service have been reported by the project.
    """
    import requests

    url = f"{C.API}/TNG50-1/snapshots/{C.SNAPSHOT}/subhalos/{subhalo_id}/cutout.hdf5"
    params = {"stars": CUTOUT_FIELDS}
    path = f"/api/TNG50-1/snapshots/{C.SNAPSHOT}/subhalos/{subhalo_id}/cutout.hdf5"
    part = dest.with_name(dest.name + ".part")
    last = None
    attempt = 0
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        headers = {"api-key": key}
        if have:
            headers["Range"] = f"bytes={have}-"
        PACER.wait()
        try:
            with requests.get(url, params=params, headers=headers, stream=True,
                              allow_redirects=True, timeout=(30, 600)) as resp:
                if resp.status_code >= 400:
                    last = HttpFailure(resp.status_code, path, resp.text[:200])
                    if resp.status_code in (401, 404):
                        break
                    if resp.status_code == 403 and attempt + 1 < retries:
                        time.sleep(min(60, 5 * (2 ** attempt)))
                        continue
                    if resp.status_code == 429 and attempt + 1 < retries:
                        retry_after = resp.headers.get("Retry-After")
                        delay = int(retry_after) if retry_after and retry_after.isdigit() else min(60, 5 * (2 ** attempt))
                        time.sleep(delay)
                        continue
                    if resp.status_code >= 500 and attempt + 1 < retries:
                        time.sleep(min(60, 5 * (2 ** attempt)))
                        continue
                    break

                response_status = int(resp.status_code)
                content_length = resp.headers.get("Content-Length")
                if have and response_status == 206:
                    mode = "ab"
                    expected = int(content_length) + have if content_length else None
                else:
                    # If the server ignores Range and returns 200, restart the
                    # partial file instead of appending duplicate bytes.
                    mode = "wb"
                    have = 0
                    expected = int(content_length) if content_length else None
                with part.open(mode) as fh:
                    for block in resp.iter_content(chunk_size=chunk):
                        if block:
                            fh.write(block)
            if expected is not None and part.stat().st_size != expected:
                raise OSError(f"short read {part.stat().st_size}/{expected}")
            part.replace(dest)
            return {"http_status": response_status, "bytes": dest.stat().st_size, "attempts": attempt + 1}
        except requests.RequestException as exc:
            last = exc
            part.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(min(60, 5 * (2 ** attempt)))
        except (OSError, TimeoutError) as exc:
            last = exc
            part.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(min(60, 5 * (2 ** attempt)))
    rec = {"http_status": getattr(last, "status", None), "attempts": attempt + 1}
    rec["failure"] = classify(last.status) if isinstance(last, HttpFailure) else f"transport:{type(last).__name__}"
    rec["detail"] = _safe_detail(last, key) if last is not None else "unknown"
    part.unlink(missing_ok=True)
    return rec


def validate_raw_cutout(path: Path) -> dict:
    """Structural validation of a raw cutout before conversion (fail-closed)."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as fh:
        if "PartType4" not in fh or "Header" not in fh:
            raise ValueError("cutout lacks PartType4 or Header")
        grp = fh["PartType4"]
        missing = [f for f in CUTOUT_FIELDS.split(",") if f not in grp]
        if missing:
            raise ValueError(f"cutout lacks fields {missing}")
        n = int(grp["Coordinates"].shape[0])
        if n == 0:
            raise ValueError("cutout has zero stellar particles")
        x = np.asarray(grp["Coordinates"][:: max(1, n // 5000)])
        m = np.asarray(grp["Masses"], np.float64)  # all particles: the mass budget is checked exactly
        s = np.asarray(grp["GFM_StellarFormationTime"], np.float64)
    if not (np.isfinite(x).all() and np.isfinite(m).all() and np.isfinite(s).all()):
        raise ValueError("non-finite values in the cutout")
    if not (m > 0).all():
        raise ValueError("non-positive stellar masses in the cutout")
    # Negative formation times are TNG's wind-phase flags (observed on a small
    # number of PartType4 entries in real TNG50-1 cutouts); the genuine-star
    # filter removes them in the conversion and the count is reported below.
    # Only a scale factor above the snapshot's own is physically impossible
    # (float32 tolerance for a == 1 at z == 0).
    if s.max() > 1.0 + 1e-6:
        raise ValueError("GFM_StellarFormationTime above the snapshot scale factor")
    wind = s <= 0.0
    return {"n_raw": n, "sft_min": float(s.min()), "sft_max": float(s.max()), "hdf5_readable": True,
            "mass_all_1e10Msun_per_h": float(m.sum()), "n_wind_phase_raw": int(wind.sum()),
            "mass_wind_phase_1e10Msun_per_h": float(m[wind].sum())}


def enclosed_fractions(canon_path: Path, half_extents=(TRAINING_HALF_EXTENT_KPC, HALF_EXTENT_KPC)) -> dict:
    """Enclosed genuine-star mass fraction of the cubic domains |x| < E."""
    import h5py
    import numpy as np

    with h5py.File(canon_path, "r") as fh:
        x = np.asarray(fh["Coordinates_physical_kpc"])
        m = np.asarray(fh["Masses_Msun"])
    total = float(m.sum(dtype=np.float64))
    out = {}
    for E in half_extents:
        out[f"mass_fraction_in_box_{E:g}kpc"] = float(m[in_box(x, E)].sum(dtype=np.float64) / max(total, 1e-30))
    r = np.linalg.norm(x, axis=1)
    order = np.argsort(r)
    cum = np.cumsum(m[order]) / max(total, 1e-30)
    out["r_half_genuine_kpc"] = float(r[order][int(np.searchsorted(cum, 0.5))]) if len(r) else None
    return out


def _summary(values: List[float]) -> dict:
    import numpy as np

    v = np.array([x for x in values if x == x], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
            "mean": float(v.mean())}


def verify_completeness(out: Path, manifest: dict, key: str,
                        expected_count: int | None = None) -> dict:
    """Reload every acquired catalog under the strict schema; hashes, counts, no credential."""
    import hashlib

    from galfold.adapters.hdf5 import CanonicalHDF5Adapter

    problems = []
    acq = {k: g for k, g in manifest["galaxies"].items() if g.get("status") in ("acquired", "cached")}
    for sid, g in acq.items():
        p = out / f"{sid}.hdf5"
        if not p.exists():
            problems.append(f"{sid}: file missing"); continue
        try:
            cat = CanonicalHDF5Adapter(p).load_catalog(require_genuine_stars=True)
            if not cat.genuine_stars_proven or not (cat.stellar_formation_time > 0).all():
                problems.append(f"{sid}: genuine-star contract not proven")
            if int(cat.masses_msun.shape[0]) != int(g.get("n_genuine_stars", -1)):
                problems.append(f"{sid}: star count differs from manifest")
        except Exception as exc:  # fail-closed: unreadable or invalid catalogs are reported
            problems.append(f"{sid}: {type(exc).__name__}")
        if g.get("sha256") and g["sha256"] != C._sha256(p):
            problems.append(f"{sid}: sha256 differs from manifest")
    if manifest["acquired"] != len(acq):
        problems.append("manifest acquired count differs from galaxy records")
    if expected_count is not None:
        if int(manifest.get("requested", -1)) != int(expected_count):
            problems.append("manifest requested count differs from expected cohort size")
        if len(manifest.get("galaxies", {})) != int(expected_count):
            problems.append("manifest galaxy-record count differs from expected cohort size")
        if int(manifest.get("acquired", -1)) != int(expected_count):
            problems.append("acquired galaxy count differs from expected cohort size")
        if int(manifest.get("failed", 0)) != 0:
            problems.append("one or more cohort galaxies are missing")
        if len({g.get("role") for g in acq.values()} - {"primary", "spare"}) != 0:
            problems.append("unknown cohort role in manifest")
    # files on disk must correspond one-to-one to the final cohort
    stray = sorted(p.stem for p in out.glob("*.hdf5") if p.stem.isdigit() and p.stem not in acq)
    if stray:
        problems.append(f"{len(stray)} HDF5 files are not part of the final cohort")
    # credential containment: byte search of every output file; result is a boolean only
    key_bytes = key.encode("utf-8") if key else b""
    leaked = bool(key_bytes) and any(key_bytes in p.read_bytes() for p in out.iterdir() if p.is_file() and p.suffix != ".hdf5")
    leaked = leaked or (bool(key_bytes) and any(key_bytes in p.read_bytes() for p in out.iterdir() if p.suffix == ".hdf5"))
    if leaked:
        problems.append("credential value found in an output file")
    return {"passed": not problems, "problems": problems, "galaxies_checked": len(acq),
            "credential_in_outputs": bool(leaked), "schema_version": SCHEMA_VERSION,
            "genuine_star_filter": GENUINE_STAR_FILTER}


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def _acquire_one(k: int, row: dict, out: Path, raw_dir: Path, key: str, role: str,
                 storage_dtype: str) -> dict:
    """Acquire, validate and convert one subhalo; safe to run in a worker thread."""
    sid = int(row["subhalo_id"])
    dest = out / f"{sid}.hdf5"
    raw = raw_dir / f"{sid}_cutout.hdf5"
    meta = {"sid": sid, "role": role, "catalog_rank": int(row.get("_rank", -1)),
            "catalog_stellar_mass_msun": float(row["stellar_mass"])}

    try:
        sub = validate_subhalo(sid, key)
    except PermissionError as exc:
        return {**meta, "record": {"status": "failed", "stage": "validate_subhalo",
                "http_status": 401, "failure": "authentication_rejected", "detail": _safe_detail(exc, key)},
                "failure_class": "authentication_rejected", "abort": True}
    except (LookupError, ValueError, RuntimeError) as exc:
        cls = ("object_not_found" if isinstance(exc, LookupError)
               else f"validate:{type(exc).__name__}")
        return {**meta, "record": {"status": "failed", "stage": "validate_subhalo",
                "failure": cls, "detail": _safe_detail(exc, key)},
                "failure_class": cls, "abort": False}

    # Reuse a completed raw response left by an interrupted local run; otherwise
    # fetch_cutout resumes its own .part file using HTTP Range.
    rec = None
    if raw.is_file():
        try:
            validate_raw_cutout(raw)
            rec = {"http_status": 200, "bytes": raw.stat().st_size,
                   "attempts": 0, "resumed_completed_raw": True}
        except Exception:
            raw.unlink(missing_ok=True)
    if rec is None:
        rec = fetch_cutout(sid, raw, key)
        if "failure" in rec:
            cls = rec["failure"]
            status = rec.get("http_status")
            return {**meta, "record": {"status": "failed", "stage": "download", **rec,
                    "detail": _safe_detail(rec.get("detail", ""), key)},
                    "failure_class": cls, "abort": status == 401}

    try:
        raw_rec = validate_raw_cutout(raw)
        conv = convert_raw_cutout(raw, dest, subhalo_id=sid, storage_dtype=storage_dtype)
        raw.unlink(missing_ok=True)

        h = float(conv["h"])
        mass_all_msun = float(raw_rec["mass_all_1e10Msun_per_h"]) * 1e10 / h
        mass_genuine_msun = float(conv["total_mass_msun"])
        mass_genuine_1e10Msun_per_h = mass_genuine_msun * h / 1e10
        m_cat = float(row["stellar_mass"])
        if not math.isfinite(m_cat) or m_cat <= 0:
            raise ValueError(f"subhalo {sid} has invalid Atlas stellar_mass")
        rel_err_cat = abs(mass_genuine_msun - m_cat) / m_cat
        mass_api = sub.get("mass_stars_api_1e10Msun_per_h")
        rel_err_api = (abs(mass_genuine_1e10Msun_per_h - float(mass_api)) / float(mass_api)
                       if mass_api is not None else None)
        consistent = rel_err_cat <= MASS_CONSISTENCY_TOL_CATALOG and \
                     (rel_err_api is None or rel_err_api <= MASS_CONSISTENCY_TOL)
        record = {"status": "acquired" if consistent else "failed", "role": role,
                  "catalog_rank": int(row.get("_rank", -1)), **rec, **sub, **raw_rec,
                  **{name: conv[name] for name in
                     ("n_raw", "n_genuine_stars", "n_wind_removed", "total_mass_msun", "z", "h", "sha256",
                      "storage_dtype")},
                  "mass_all_msun": mass_all_msun, "mass_genuine_msun": mass_genuine_msun,
                  "mass_genuine_1e10Msun_per_h": mass_genuine_1e10Msun_per_h,
                  "mass_consistency_rel_err_catalog": rel_err_cat,
                  "mass_consistency_rel_err_api": rel_err_api,
                  "mass_consistency_rel_err": rel_err_cat, "mass_consistent": consistent,
                  "catalog_stellar_mass_msun": m_cat,
                  "catalog_half_mass_radius_kpc": row.get("half_mass_radius"),
                  "file_bytes": int(dest.stat().st_size) if dest.exists() else 0}
        try:
            record.update(enclosed_fractions(dest))
        except Exception as exc:
            record["enclosed_fraction_error"] = type(exc).__name__
        if not consistent:
            dest.unlink(missing_ok=True)
            return {**meta, "record": record, "failure_class": "mass_inconsistent", "abort": False}
        return {**meta, "record": record, "failure_class": None, "abort": False}
    except Exception as exc:
        raw.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        cls = f"convert:{type(exc).__name__}"
        return {**meta, "record": {"status": "failed", "stage": "convert", **rec,
                "failure": cls, "detail": _safe_detail(exc, key)},
                "failure_class": cls, "abort": False}


def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(str(path)).free


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="dataset directory (flat)")
    ap.add_argument("--raw-dir", required=True, type=Path, help="scratch for raw cutouts")
    ap.add_argument("--cohort-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--workers", type=int, default=4, help="bounded parallel TNG requests (1-8)")
    ap.add_argument("--request-interval-s", type=float, default=0.25,
                    help="minimum interval between HTTP request starts across all workers")
    ap.add_argument("--storage-dtype", choices=("float64", "float32"), default="float64",
                    help="on-disk dtype of canonical float datasets (readers upcast to float64)")
    ap.add_argument("--min-free-gib", type=float, default=2.0,
                    help="abort (fail-closed) when free space under --out drops below this")
    ap.add_argument("--max-new", type=int, default=0,
                    help="multi-session acquisition: stop after this many NEW galaxies (exit 6 when the "
                         "cohort is still incomplete; a later session resumes from the manifest)")
    ap.add_argument("--verify-only", action="store_true",
                    help="no network, no key: re-validate the catalogs already present under --out "
                         "(strict schema, SHA-256, counts) and write dataset_validation.json")
    args = ap.parse_args(argv)
    if not 1 <= int(args.workers) <= 8:
        ap.error("--workers must be between 1 and 8")
    if args.request_interval_s < 0:
        ap.error("--request-interval-s must be non-negative")
    PACER.min_interval_s = float(args.request_interval_s)
    key = os.environ.get("TNG_API_KEY", "").strip()
    if not key and not args.verify_only:
        print("TNG_API_KEY is not set in this environment (nothing attempted).", flush=True)
        return 3
    args.out.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    min_free_bytes = int(args.min_free_gib * 1024 ** 3)
    # 1. authentication is verified before anything else; a rejection stops the run
    if args.verify_only:
        auth = {"scope": "verify-only (no network request)"}
    else:
        try:
            auth = verify_authentication(key)
        except HttpFailure as exc:
            print(json.dumps({"stage": "authentication", "http_status": exc.status, "failure": classify(exc.status)}), flush=True)
            return 4
        except Exception as exc:
            print(json.dumps({"stage": "authentication", "failure": f"transport:{type(exc).__name__}"}), flush=True)
            return 4
        print(json.dumps({"stage": "authentication", **auth}), flush=True)
    cache = args.raw_dir / "catalogue.txt"
    catalogue = C.fetch_catalogue(cache)
    ranks = candidate_ranks(catalogue, args.cohort_size)
    rows = ranks["rows"]
    primary_rank_set = set(ranks["primary_ranks"])
    n = int(args.cohort_size)
    n_primaries = len(ranks["primary_ranks"])
    catalogue_short = n_primaries < n
    if len({rows[r]["subhalo_id"] for r in ranks["primary_ranks"]}) != n_primaries:
        raise SystemExit("primary cohort contains duplicate subhalos; refusing to continue")
    for r in ranks["primary_ranks"] + ranks["spare_ranks"]:
        rows[r]["_rank"] = r
    print(f"catalogue={len(catalogue)} primaries={n} spares={len(ranks['spare_ranks'])} "
          f"filter={GENUINE_STAR_FILTER} storage_dtype={args.storage_dtype} "
          f"free_gib={_free_bytes(args.out) / 1024 ** 3:.1f}", flush=True)
    primary_ids = [str(int(rows[r]["subhalo_id"])) for r in ranks["primary_ranks"]]
    candidate_ids = primary_ids + [str(int(rows[r]["subhalo_id"])) for r in ranks["spare_ranks"]]
    failures: Dict[str, int] = {}
    t0 = time.time()

    # Resume only records whose candidate identity, checksum and canonical schema
    # all match. An unverified HDF5 file is never silently accepted as cached.
    manifest: Dict[str, object] = {
        "requested": n, "cohort_size_requested": n, "simulation": "TNG50-1", "snapshot": int(C.SNAPSHOT),
        "cohort_subhalo_ids": [], "primary_subhalo_ids": primary_ids, "candidate_subhalo_ids": candidate_ids,
        "acquired": 0, "failed": n, "galaxies": {}, "rejected": {}, "substitutions": [],
        "acquisition_workers": int(args.workers), "request_interval_s": float(args.request_interval_s),
        "storage_dtype": args.storage_dtype, "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    galaxies: Dict[str, dict] = {}
    rejected: Dict[str, dict] = {}
    prior_path = args.out / "manifest.json"
    if prior_path.is_file():
        try:
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            if prior.get("candidate_subhalo_ids") == candidate_ids and \
                    prior.get("storage_dtype", "float64") == args.storage_dtype:
                from galfold.adapters.hdf5 import CanonicalHDF5Adapter
                for sid in candidate_ids:
                    old = (prior.get("galaxies") or {}).get(sid) or {}
                    dest = args.out / f"{sid}.hdf5"
                    if old.get("status") not in ("acquired", "cached") or not dest.is_file():
                        continue
                    if not old.get("sha256") or C._sha256(dest) != old["sha256"]:
                        continue
                    try:
                        cat = CanonicalHDF5Adapter(dest).load_catalog(require_genuine_stars=True)
                        if not cat.genuine_stars_proven or not (cat.stellar_formation_time > 0).all():
                            continue
                    except Exception:
                        continue
                    cached = dict(old)
                    cached["status"] = "cached"
                    galaxies[sid] = cached
                for sid, rec in (prior.get("rejected") or {}).items():
                    cls = str(rec.get("failure_class") or "")
                    if sid not in galaxies and (cls in DETERMINISTIC_REJECTIONS or cls.startswith("convert:")
                                                or cls.startswith("validate:")):
                        rejected[sid] = rec
                print(f"Resume: {len(galaxies)} verified catalogs reused, {len(rejected)} deterministic "
                      "rejections reused.", flush=True)
        except Exception as exc:
            print(f"Resume manifest ignored: {type(exc).__name__}", flush=True)
    # stray files from a previous, differently composed cohort are never trusted
    for stray in args.out.glob("*.hdf5"):
        if stray.stem.isdigit() and stray.stem not in galaxies and stray.stem not in candidate_ids:
            stray.unlink(missing_ok=True)
            print(f"Removed stray catalog {stray.name} (not a candidate of this cohort).", flush=True)
    seeded = len(galaxies)  # galaxies reused from earlier sessions (never re-downloaded)
    manifest["galaxies"] = galaxies
    manifest["rejected"] = rejected
    manifest["acquired"] = len(galaxies)
    manifest["failed"] = n - len(galaxies)
    _write_json(args.out / "manifest.json", manifest)
    if args.verify_only and len(galaxies) < n:
        print(json.dumps({"stage": "verify-only", "acquired": len(galaxies), "requested": n,
                          "problem": "incomplete cohort"}), flush=True)

    def refresh_manifest() -> None:
        cohort_ids = sorted(galaxies, key=int)
        manifest["galaxies"] = galaxies
        manifest["rejected"] = rejected
        manifest["cohort_subhalo_ids"] = cohort_ids
        manifest["acquired"] = len(galaxies)
        manifest["failed"] = max(0, n - len(galaxies))
        manifest["candidates_rejected"] = len(rejected)
        manifest["failure_classes"] = failures
        manifest["elapsed_s"] = round(time.time() - t0, 1)
        manifest["storage_bytes"] = int(sum(g.get("file_bytes", 0) for g in galaxies.values()))
        _write_json(args.out / "manifest.json", manifest)

    def unused_candidates() -> List[dict]:
        used = set(galaxies) | set(rejected)
        return [rows[r] for r in ranks["primary_ranks"] + ranks["spare_ranks"]
                if str(int(rows[r]["subhalo_id"])) not in used]

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def run_batch(batch: List[dict], label: str) -> None:
        """Submit one bounded batch; record every result atomically as it completes."""
        aborted = None
        stopped = False
        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="tng-cutout") as pool:
            futures = {pool.submit(_acquire_one, k, row, args.out, args.raw_dir, key,
                                   "primary" if row["_rank"] in primary_rank_set else "spare",
                                   args.storage_dtype): row for k, row in enumerate(batch)}
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                row = futures[future]
                sid = str(int(row["subhalo_id"]))
                try:
                    result = future.result()
                except Exception as exc:
                    cls = f"worker:{type(exc).__name__}"
                    result = {"sid": int(sid), "role": "primary" if row["_rank"] in primary_rank_set else "spare",
                              "record": {"status": "failed", "stage": "worker", "failure": cls,
                                         "detail": _safe_detail(exc, key)}, "failure_class": cls, "abort": False}
                if result.get("failure_class"):
                    cls = result["failure_class"]
                    failures[cls] = failures.get(cls, 0) + 1
                    rec = dict(result["record"])
                    rec["failure_class"] = cls
                    rec["role"] = result.get("role")
                    rec["catalog_rank"] = row["_rank"]
                    rejected[sid] = rec
                    galaxies.pop(sid, None)
                else:
                    galaxies[sid] = result["record"]
                    rejected.pop(sid, None)
                if result.get("abort") and aborted is None:
                    aborted = str(result["record"].get("failure", "aborted"))
                refresh_manifest()
                done = len(galaxies) + len(rejected)
                if done % 10 == 0 or done == len(candidate_ids):
                    print(f"[{label}] {done}/{len(candidate_ids)} candidates processed: acquired={len(galaxies)}/{n} "
                          f"rejected={len(rejected)} free_gib={_free_bytes(args.out) / 1024 ** 3:.1f} "
                          f"workers={args.workers} elapsed={time.time() - t0:.0f}s", flush=True)
                if _free_bytes(args.out) < min_free_bytes and aborted is None:
                    aborted = "disk_budget_exhausted"
                # multi-session acquisition: once this session's quota of new galaxies is
                # reached no further request starts (running ones finish and are recorded)
                if args.max_new and len(galaxies) - seeded >= args.max_new:
                    stopped = True
                if aborted is not None or stopped:
                    for pending in futures:
                        pending.cancel()
        manifest["aborted"] = aborted
        manifest["stopped_at_max_new"] = bool(stopped)

    # phase 1: the primaries
    todo = unused_candidates()
    primaries = [row for row in todo if row["_rank"] in primary_rank_set]
    print(f"Starting acquisition: workers={args.workers}, pending_primaries={len(primaries)}, "
          f"cached={len(galaxies)}", flush=True)
    if args.verify_only:
        primaries = []  # verification only: nothing is requested from the API
    if args.max_new:
        # exact session quota: never submit more candidates than new galaxies allowed
        primaries = primaries[:max(0, args.max_new + seeded - len(galaxies))]
    run_batch(primaries, "primaries")
    # phase 2: deterministic nearest-in-mass substitution of failed primaries
    while not args.verify_only and not manifest.get("aborted") and not manifest.get("stopped_at_max_new") and len(galaxies) < n:
        pool = unused_candidates()
        if not pool:
            break
        # every still-missing slot is a failed/absent primary: walk outward from
        # its rank over unused candidates, alternating lower/higher mass
        missing_primaries = [r for r in ranks["primary_ranks"]
                             if str(int(rows[r]["subhalo_id"])) not in galaxies]
        chosen = []
        taken = set()
        for r in missing_primaries:
            candidates = sorted(pool, key=lambda row_: (abs(int(row_["_rank"]) - r), int(row_["_rank"])))
            for row in candidates:
                sid = str(int(row["subhalo_id"]))
                if sid not in taken:
                    taken.add(sid)
                    chosen.append(row)
                    manifest["substitutions"].append(
                        {"primary_subhalo_id": int(rows[r]["subhalo_id"]), "replaced_by_subhalo_id": int(sid),
                         "primary_rank": int(r), "spare_rank": int(row["_rank"]),
                         "primary_failure": (rejected.get(str(int(rows[r]["subhalo_id"]))) or {}).get("failure_class")})
                    break
        if not chosen:
            break
        print(f"Substitution pass: {len(chosen)} spares for {len(missing_primaries)} failed primaries "
              f"(acquired={len(galaxies)}/{n}).", flush=True)
        first_new = len(manifest["substitutions"]) - len(chosen)
        if args.max_new:
            chosen = chosen[:max(0, args.max_new + seeded - len(galaxies))]
            manifest["substitutions"] = manifest["substitutions"][:first_new + len(chosen)]
        run_batch(chosen, "substitution")
        for entry in manifest["substitutions"][first_new:]:
            entry["outcome"] = ("acquired" if str(entry["replaced_by_subhalo_id"]) in galaxies
                                else (rejected.get(str(entry["replaced_by_subhalo_id"])) or {}).get("failure_class", "rejected"))
    refresh_manifest()
    manifest["failure_classes"] = failures
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(args.out / "manifest.json", manifest)
    acq = [g for g in galaxies.values() if g.get("status") in ("acquired", "cached")]
    info = {"simulation": "TNG50-1", "snapshot": int(C.SNAPSHOT), "redshift": 0.0,
            "genuine_star_filter": GENUINE_STAR_FILTER, "schema_version": SCHEMA_VERSION,
            "content_declaration": CONTENT_DECLARATION,
            "cohort_size_requested": n,
            "cohort_rule": "mass-stratified ranks over the public TNG50-SKIRT Atlas catalogue (selection only; no SKIRT data used); "
                           "failed primaries replaced by the nearest unused spare in mass rank",
            "seed": args.seed, "catalogue_url": C.CATALOGUE_URL, "catalogue_rows": len(catalogue),
            "catalogue_sha256": C._sha256(cache) if cache.exists() else None,
            "authentication_check": auth,
            "training_half_extent_kpc": TRAINING_HALF_EXTENT_KPC,
            "storage_dtype": args.storage_dtype,
            "acquired": len(acq), "failed": n - len(acq), "candidates_rejected": len(rejected),
            "substitutions": len(manifest["substitutions"]),
            "failure_classes": failures, "aborted": manifest.get("aborted"),
            "genuine_stars_total": int(sum(g.get("n_genuine_stars", 0) for g in acq)),
            "wind_phase_excluded_total": int(sum(g.get("n_wind_removed", 0) for g in acq)),
            "storage_bytes": int(sum(g.get("file_bytes", 0) for g in acq)),
            "generated_utc": datetime.now(timezone.utc).isoformat()}
    _write_json(args.out / "manifest.json", manifest)
    _write_json(args.out / "dataset_info.json", info)
    if len(acq) == 0:
        failure_samples = [
            {"subhalo_id": sid, "role": rec.get("role"), "stage": rec.get("stage"), "http_status": rec.get("http_status"),
             "failure": rec.get("failure_class"), "detail": _safe_detail(rec.get("detail", ""), key)}
            for sid, rec in rejected.items()
        ][:5]
        print(json.dumps({"acquired": 0, "requested": n, "aborted": manifest.get("aborted"),
                          "failure_classes": failures, "failure_samples": failure_samples}), flush=True)
        return 2
    # completeness verification before publication (a partial cohort fails closed here)
    partial = bool(manifest.get("stopped_at_max_new")) and len(acq) < n
    ver = verify_completeness(args.out, manifest, key, expected_count=None if partial else n)
    if partial:
        ver["problems"].append(f"partial cohort: {len(acq)} of {n} acquired in this session chain "
                               f"(session limit {args.max_new} new galaxies reached; a later session resumes)")
        ver["passed"] = False
    if catalogue_short:
        ver["problems"].append(
            f"catalogue supplied only {n_primaries} rows for requested cohort size {n}")
        ver["passed"] = False
    if len(acq) < n and not ver["problems"]:
        ver["problems"].append(f"only {len(acq)} of {n} requested galaxies could be acquired")
        ver["passed"] = False
    validation = {"passed": ver["passed"], "problems": ver["problems"], "galaxies_checked": ver["galaxies_checked"],
                  "credential_in_outputs": ver["credential_in_outputs"], "schema_version": ver["schema_version"],
                  "genuine_star_filter": ver["genuine_star_filter"], "content_declaration": CONTENT_DECLARATION,
                  "requested": n, "acquired": len(acq), "candidates_rejected": len(rejected),
                  "substitutions": len(manifest["substitutions"]), "storage_dtype": args.storage_dtype,
                  "storage_bytes": info["storage_bytes"],
                  "mass_consistency_rel_err_catalog": _summary([g.get("mass_consistency_rel_err_catalog") for g in acq]),
                  "mass_consistency_rel_err_api": _summary([g.get("mass_consistency_rel_err_api") for g in acq]),
                  "api_metadata_complete_fraction": _summary([1.0 if g.get("api_metadata_complete") else 0.0 for g in acq]),
                  "mass_fraction_in_box_training": _summary([g.get(f"mass_fraction_in_box_{TRAINING_HALF_EXTENT_KPC:g}kpc") for g in acq]),
                  "mass_fraction_in_box_16kpc": _summary([g.get(f"mass_fraction_in_box_{HALF_EXTENT_KPC:g}kpc") for g in acq]),
                  "r_half_genuine_kpc": _summary([g.get("r_half_genuine_kpc") for g in acq]),
                  "genuine_stars_per_galaxy": _summary([g.get("n_genuine_stars") for g in acq]),
                  "wind_phase_number_fraction": _summary([(g.get("n_wind_removed", 0) / max(g.get("n_raw", 1), 1)) for g in acq]),
                  "wind_phase_mass_fraction": _summary([(g.get("mass_wind_phase_1e10Msun_per_h", 0.0) /
                                                         max(g.get("mass_all_1e10Msun_per_h", 1e-30), 1e-30)) for g in acq])}
    _write_json(args.out / "dataset_validation.json", validation)
    print(json.dumps({k: validation[k] for k in ("passed", "problems", "galaxies_checked", "credential_in_outputs",
                                                   "requested", "acquired", "substitutions",
                                                   "mass_consistency_rel_err_catalog", "mass_fraction_in_box_training")}), flush=True)
    return 0 if ver["passed"] else (6 if partial else 5)


if __name__ == "__main__":
    raise SystemExit(main())
