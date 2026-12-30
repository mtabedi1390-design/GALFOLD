#!/usr/bin/env python3
"""Acquire a TNG50-1 snapshot-99 stellar-particle cohort as canonical catalogs.

Runs where ``TNG_API_KEY`` is available (GitHub Actions secret). The key is read
from the environment only, sent as an ``api-key`` header, never written to disk,
never printed, never placed in a URL, a manifest or a command-line argument.

Pipeline (fail-closed at every stage):

1. ``verify_authentication`` — one authenticated metadata request. An
   authentication rejection (401/403) stops the run immediately (exit 4)
   before any cutout is requested.
2. ``validate_subhalo`` — the subhalo must exist in TNG50-1 at snapshot 99 and
   contain stars; its API stellar mass is recorded for the consistency check.
3. ``fetch_cutout`` — resumable download of
   ``/api/TNG50-1/snapshots/99/subhalos/{id}/cutout.hdf5?stars=Coordinates,Masses,GFM_StellarFormationTime,ParticleIDs``.
   Every failure is classified by HTTP cause (401/403 authentication, 404
   missing object, 429 rate limit, 5xx server, transport) — never assumed to
   be an invalid key.
4. ``validate_raw_cutout`` — readable HDF5, PartType4 with the required fields,
   finite coordinates, positive masses, SFT in [0, 1].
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
(Baes et al. 2024), deterministic ranks, independent of the seed.

Outputs (flat dataset directory): ``<subhalo_id>.hdf5`` per galaxy,
``manifest.json`` (per-galaxy record), ``dataset_info.json`` (provenance),
``dataset_validation.json`` (validation + enclosed-fraction statistics),
``dataset-metadata.json`` (written by the workflow).

Exit codes: 0 success; 2 nothing acquired; 3 no key; 4 authentication rejected;
5 completeness verification failed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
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


def _get_json(path: str, key: str, timeout: int = 120) -> dict:
    """Authenticated GET of an API JSON resource (key in header only)."""
    url = f"{C.API}{path}"
    req = urllib.request.Request(url, headers={"api-key": key, "Accept": "application/json"})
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


def validate_subhalo(subhalo_id: int, key: str) -> dict:
    """Subhalo must exist at snapshot 99 of TNG50-1 and contain stars.

    The official subhalo JSON uses ``snap`` and the ``len_STARS`` / ``mass_STARS``
    keys (capitalised suffixes); other API versions use ``snapnum`` / ``results``.
    Missing metadata never rejects a galaxy — the snapshot identity is already
    fixed by the endpoint path — but it is recorded so the consistency check
    states what it could verify.
    """
    path = f"/TNG50-1/snapshots/{C.SNAPSHOT}/subhalos/{subhalo_id}/"
    d = _get_json(path, key)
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
            if attempt + 1 < retries:
                time.sleep(min(60, 5 * (2 ** attempt)))
        except (OSError, TimeoutError) as exc:
            last = exc
            if attempt + 1 < retries:
                time.sleep(min(60, 5 * (2 ** attempt)))
    rec = {"http_status": getattr(last, "status", None), "attempts": attempt + 1}
    rec["failure"] = classify(last.status) if isinstance(last, HttpFailure) else f"transport:{type(last).__name__}"
    rec["detail"] = _safe_detail(last, key) if last is not None else "unknown"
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
    if s.min() < 0.0 or s.max() > 1.0:
        raise ValueError("GFM_StellarFormationTime outside [0, 1] (scale factor expected)")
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
    total = float(m.sum())
    out = {}
    for E in half_extents:
        out[f"mass_fraction_in_box_{E:g}kpc"] = float(m[in_box(x, E)].sum() / max(total, 1e-30))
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
            problems.append("one or more galaxies failed acquisition")
    # credential containment: byte search of every output file; result is a boolean only
    key_bytes = key.encode("utf-8")
    leaked = any(key_bytes in p.read_bytes() for p in out.iterdir() if p.is_file() and p.suffix != ".hdf5")
    leaked = leaked or any(key_bytes in p.read_bytes() for p in out.iterdir() if p.suffix == ".hdf5")
    if leaked:
        problems.append("credential value found in an output file")
    return {"passed": not problems, "problems": problems, "galaxies_checked": len(acq),
            "credential_in_outputs": bool(leaked), "schema_version": SCHEMA_VERSION,
            "genuine_star_filter": GENUINE_STAR_FILTER}


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)




def _acquire_one(k: int, row: dict, out: Path, raw_dir: Path, key: str) -> dict:
    """Acquire, validate and convert one subhalo; safe to run in a worker thread."""
    sid = int(row["subhalo_id"])
    dest = out / f"{sid}.hdf5"
    raw = raw_dir / f"{sid}_cutout.hdf5"

    try:
        sub = validate_subhalo(sid, key)
    except HttpFailure as exc:
        cls = classify(exc.status)
        return {"sid": sid, "record": {"status": "failed", "stage": "validate_subhalo",
                "http_status": exc.status, "failure": cls, "detail": _safe_detail(exc, key)},
                "failure_class": cls, "abort": exc.status in (401, 403)}
    except Exception as exc:
        cls = f"validate:{type(exc).__name__}"
        return {"sid": sid, "record": {"status": "failed", "stage": "validate_subhalo",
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
            return {"sid": sid, "record": {"status": "failed", "stage": "download", **rec,
                    "detail": _safe_detail(rec.get("detail", ""), key)},
                    "failure_class": cls, "abort": status in (401, 403)}

    try:
        raw_rec = validate_raw_cutout(raw)
        conv = convert_raw_cutout(raw, dest, subhalo_id=sid)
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
        record = {"status": "acquired" if consistent else "failed", **rec, **sub, **raw_rec,
                  **{name: conv[name] for name in
                     ("n_raw", "n_genuine_stars", "n_wind_removed", "total_mass_msun", "z", "h", "sha256")},
                  "mass_all_msun": mass_all_msun, "mass_genuine_msun": mass_genuine_msun,
                  "mass_genuine_1e10Msun_per_h": mass_genuine_1e10Msun_per_h,
                  "mass_consistency_rel_err_catalog": rel_err_cat,
                  "mass_consistency_rel_err_api": rel_err_api,
                  "mass_consistency_rel_err": rel_err_cat, "mass_consistent": consistent,
                  "catalog_stellar_mass_msun": m_cat,
                  "catalog_half_mass_radius_kpc": row.get("half_mass_radius")}
        try:
            record.update(enclosed_fractions(dest))
        except Exception as exc:
            record["enclosed_fraction_error"] = type(exc).__name__
        if not consistent:
            dest.unlink(missing_ok=True)
            return {"sid": sid, "record": record, "failure_class": "mass_inconsistent", "abort": False}
        return {"sid": sid, "record": record, "failure_class": None, "abort": False}
    except Exception as exc:
        raw.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        cls = f"convert:{type(exc).__name__}"
        return {"sid": sid, "record": {"status": "failed", "stage": "convert",
                "failure": cls, "detail": _safe_detail(exc, key)},
                "failure_class": cls, "abort": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="dataset directory (flat)")
    ap.add_argument("--raw-dir", required=True, type=Path, help="scratch for raw cutouts")
    ap.add_argument("--cohort-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--workers", type=int, default=4, help="bounded parallel TNG requests (1-8)")
    args = ap.parse_args(argv)
    if not 1 <= int(args.workers) <= 8:
        ap.error("--workers must be between 1 and 8")
    key = os.environ.get("TNG_API_KEY", "").strip()
    if not key:
        print("TNG_API_KEY is not set in this environment (nothing attempted).", flush=True)
        return 3
    args.out.mkdir(parents=True, exist_ok=True)
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    # 1. authentication is verified before anything else; a rejection stops the run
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
    rows = select_cohort(catalogue, args.cohort_size, args.seed)
    print(f"catalogue={len(catalogue)} selected={len(rows)} filter={GENUINE_STAR_FILTER}", flush=True)
    cohort_ids = [str(int(row["subhalo_id"])) for row in rows]
    manifest: Dict[str, dict] = {
        "requested": len(rows), "cohort_size_requested": int(args.cohort_size),
        "cohort_subhalo_ids": cohort_ids, "acquired": 0, "failed": 0, "galaxies": {},
        "acquisition_workers": int(args.workers),
    }
    failures: Dict[str, int] = {}
    t0 = time.time()

    # Resume only records whose cohort identity, checksum and canonical schema
    # all match. An unverified HDF5 file is never silently accepted as cached.
    prior_path = args.out / "manifest.json"
    if prior_path.is_file():
        try:
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            if prior.get("cohort_subhalo_ids") == cohort_ids:
                from galfold.adapters.hdf5 import CanonicalHDF5Adapter
                for sid in cohort_ids:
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
                    manifest["galaxies"][sid] = cached
        except Exception as exc:
            print(f"Resume manifest ignored: {type(exc).__name__}", flush=True)

    manifest["acquired"] = len(manifest["galaxies"])
    _write_json(args.out / "manifest.json", manifest)
    todo = [(k, row) for k, row in enumerate(rows) if str(int(row["subhalo_id"])) not in manifest["galaxies"]]
    print(f"Starting acquisition: workers={args.workers}, pending={len(todo)}, cached={manifest['acquired']}", flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="tng-cutout") as pool:
        futures = {pool.submit(_acquire_one, k, row, args.out, args.raw_dir, key): row
                   for k, row in todo}
        for future in as_completed(futures):
            if future.cancelled():
                continue
            row = futures[future]
            sid = str(int(row["subhalo_id"]))
            try:
                result = future.result()
            except Exception as exc:
                cls = f"worker:{type(exc).__name__}"
                result = {"sid": int(sid), "record": {"status": "failed", "stage": "worker",
                           "failure": cls, "detail": _safe_detail(exc, key)},
                           "failure_class": cls, "abort": False}
            manifest["galaxies"][sid] = result["record"]
            if result.get("failure_class"):
                cls = result["failure_class"]
                failures[cls] = failures.get(cls, 0) + 1
            if result.get("abort"):
                manifest["aborted"] = result["record"].get("failure", "permission_denied")
                for pending in futures:
                    if pending is not future:
                        pending.cancel()

            manifest["acquired"] = sum(
                1 for value in manifest["galaxies"].values()
                if value.get("status") in ("acquired", "cached")
            )
            manifest["failed"] = sum(
                1 for value in manifest["galaxies"].values() if value.get("status") == "failed"
            )
            completed += 1
            manifest["elapsed_s"] = round(time.time() - t0, 1)
            _write_json(args.out / "manifest.json", manifest)
            if completed % 10 == 0 or completed == len(todo):
                print(f"[{len(manifest['galaxies'])}/{len(rows)}] acquired={manifest['acquired']} "
                      f"failed={manifest['failed']} workers={args.workers} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)

    manifest["failure_classes"] = failures
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    _write_json(args.out / "manifest.json", manifest)
    acq = [g for g in manifest["galaxies"].values()
           if g.get("status") in ("acquired", "cached")]
    info = {"simulation": "TNG50-1", "snapshot": int(C.SNAPSHOT), "redshift": 0.0,
            "genuine_star_filter": GENUINE_STAR_FILTER, "schema_version": SCHEMA_VERSION,
            "content_declaration": CONTENT_DECLARATION,
            "cohort_size_requested": len(rows),
            "cohort_rule": "mass-stratified ranks over the public TNG50-SKIRT Atlas catalogue (selection only; no SKIRT data used)",
            "seed": args.seed, "catalogue_url": C.CATALOGUE_URL, "catalogue_rows": len(catalogue),
            "catalogue_sha256": C._sha256(cache) if (cache.exists() and hasattr(C, "_sha256")) else None,
            "authentication_check": auth,
            "training_half_extent_kpc": TRAINING_HALF_EXTENT_KPC,
            "acquired": manifest["acquired"], "failed": manifest["failed"], "failure_classes": failures,
            "aborted": manifest.get("aborted"),
            "genuine_stars_total": int(sum(g.get("n_genuine_stars", 0) for g in acq)),
            "wind_phase_excluded_total": int(sum(g.get("n_wind_removed", 0) for g in acq)),
            "generated_utc": datetime.now(timezone.utc).isoformat()}
    _write_json(args.out / "manifest.json", manifest)
    _write_json(args.out / "dataset_info.json", info)
    if manifest["acquired"] == 0:
        failure_samples = [
            {"subhalo_id": sid, "stage": rec.get("stage"), "http_status": rec.get("http_status"),
             "failure": rec.get("failure"), "detail": _safe_detail(rec.get("detail", ""), key)}
            for sid, rec in manifest["galaxies"].items() if rec.get("status") == "failed"
        ][:3]
        print(json.dumps({"acquired": 0, "failed": manifest["failed"],
                          "failure_classes": failures, "aborted": manifest.get("aborted"),
                          "failure_samples": failure_samples}), flush=True)
        return 2
    # 8. completeness verification before publication
    ver = verify_completeness(args.out, manifest, key, expected_count=len(rows))
    if len(rows) != int(args.cohort_size):
        ver["problems"].append(
            f"catalogue supplied only {len(rows)} rows for requested cohort size {args.cohort_size}"
        )
        ver["passed"] = False
    validation = {"passed": ver["passed"], "problems": ver["problems"], "galaxies_checked": ver["galaxies_checked"],
                  "credential_in_outputs": ver["credential_in_outputs"], "schema_version": ver["schema_version"],
                  "genuine_star_filter": ver["genuine_star_filter"], "content_declaration": CONTENT_DECLARATION,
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
                                                   "mass_consistency_rel_err_catalog", "mass_fraction_in_box_training")}), flush=True)
    return 0 if ver["passed"] else 5


if __name__ == "__main__":
    raise SystemExit(main())
