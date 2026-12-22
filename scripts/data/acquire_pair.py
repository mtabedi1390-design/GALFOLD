"""Bounded acquisition of one DR2 + PartType4 pair on a GitHub runner.

This script exists to prove the *data path* end to end before any training
run: credential presence, TNG API reachability, archive integrity, units and
provenance. It acquires exactly one subhalo by default and never touches a GPU.

Credential handling
-------------------
The key is read from ``TNG_API_KEY`` (the contract in ``src/galfold/cohort.py``)
and is used only as the official ``api-key`` request header. It is never
printed, never written to the manifest, never placed in a URL, and never
included in any diagnostic or artifact. Only a boolean presence flag is
recorded.

Exit codes
----------
0  acquired and verified
2  credential or configuration refusal (nothing downloaded)
3  verification failure (downloaded material is not trustworthy)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from galfold.cohort import (  # noqa: E402
    API,
    RUN,
    SNAPSHOT,
    AcquisitionError,
    download,
    product_url,
)

SUBHALO_META = f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{{subhalo}}/"


def _key() -> str:
    """Return the key, refusing loudly (exit 2) when it is absent."""
    value = os.environ.get("TNG_API_KEY", "")
    if not value:
        print(
            "REFUSED: TNG_API_KEY is not present in this environment.\n"
            "This workflow requires the GitHub Actions secret TNG_API_KEY.\n"
            "Repository variables are deliberately not accepted as a fallback.\n"
            "Nothing was downloaded. No credential value is shown here.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_api(subhalo: int, key: str) -> Dict[str, Any]:
    """One small authenticated request, before any bulk download."""
    url = SUBHALO_META.format(subhalo=subhalo)
    request = urllib.request.Request(url, headers={"api-key": key})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            code = response.status
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        print(f"API PROBE FAILED: HTTP {exc.code} for {url} (key not shown)", file=sys.stderr)
        raise SystemExit(3)
    except Exception as exc:  # network/DNS/parse
        print(f"API PROBE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(3)
    keep = {
        k: payload.get(k)
        for k in ("id", "name", "mass_stars", "pos_x", "pos_y", "pos_z", "snum", "subhalo_id")
        if k in payload
    }
    return {"status": code, "fields": keep}


def verify_atlas(path: Path) -> Dict[str, Any]:
    """Structural check of the DR2 SKIRT Atlas archive (tar.gz of FITS).

    Beyond listing members this opens the first FITS image and records its
    header, because the whole point of the first pair is to establish what the
    DR2 products actually are: broadband SKIRT intensity in MJy/sr, not mass.
    """
    if not tarfile.is_tarfile(path):
        raise SystemExit(f"VERIFY FAILED: {path.name} is not a readable tar archive")
    fits_members: List[str] = []
    dirs: List[str] = []
    with tarfile.open(path, "r:gz") as tar:
        first_image = None
        for member in tar:
            if member.isdir():
                dirs.append(member.name)
                continue
            if not member.isfile():
                continue
            low = member.name.lower()
            if low.endswith((".fits", ".fit")):
                fits_members.append(member.name)
                if first_image is None:
                    first_image = member
        if not fits_members:
            raise SystemExit(f"VERIFY FAILED: no FITS members inside {path.name}")

        header_info: Dict[str, Any] = {}
        try:
            from astropy.io import fits

            handle = tar.extractfile(first_image)
            with fits.open(handle, memmap=False) as hdul:
                primary = dict(hdul[0].header)
                header_info = {
                    "member": first_image.name,
                    "NAXIS": primary.get("NAXIS"),
                    "NAXIS1": primary.get("NAXIS1"),
                    "NAXIS2": primary.get("NAXIS2"),
                    "BUNIT": primary.get("BUNIT"),
                    "TELESCOP": primary.get("TELESCOP"),
                    "OBJECT": primary.get("OBJECT"),
                    "HDUCOUNT": len(hdul),
                }
        except Exception as exc:  # noqa: BLE001 - recorded, then fails below
            header_info = {"error": f"{type(exc).__name__}: {exc}"}

    if header_info.get("error"):
        raise SystemExit(f"VERIFY FAILED: cannot read the FITS header: {header_info['error']}")

    # Kaggle expands tar.gz on ingest, so the archive digest cannot be checked
    # against a mounted dataset. Record a digest per member instead: that
    # survives expansion and is a strictly tighter check than one archive hash.
    member_digests: Dict[str, str] = {}
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            if not (member.isfile() and member.name.lower().endswith((".fits", ".fit"))):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
            member_digests[Path(member.name).name] = digest.hexdigest()
    bunit = str(header_info.get("BUNIT") or "").lower()
    if "mjy" not in bunit and "sr" not in bunit:
        raise SystemExit(f"VERIFY FAILED: unexpected FITS BUNIT {bunit!r}; expected an MJy/sr intensity map")
    return {
        "tar_members_fits": len(fits_members),
        "fits_names_sorted": sorted(fits_members)[:20],
        "directories": sorted(dirs)[:10],
        "first_image_header": header_info,
        "product_kind": "skirt_broadband_intensity (MJy/sr) - not a mass density",
        "member_sha256": member_digests,
        "n_member_digests": len(member_digests),
    }


def verify_cutout(path: Path) -> Dict[str, Any]:
    """Structural check of the TNG PartType4 cutout (HDF5)."""
    import h5py  # imported here so the module stays importable without h5py

    with h5py.File(path, "r") as handle:
        groups = list(handle.keys())
        out: Dict[str, Any] = {"top_level": groups}
        pt4 = handle.get("PartType4")
        if pt4 is None:
            raise SystemExit("VERIFY FAILED: cutout has no PartType4 group")
        out["parttype4_datasets"] = sorted(pt4.keys())
        for field in ("Masses", "Coordinates"):
            if field not in pt4:
                raise SystemExit(f"VERIFY FAILED: PartType4/{field} missing")
        n_particles = int(pt4["Masses"].shape[0])
        masses = pt4["Masses"][:]
        coords = pt4["Coordinates"][:]
        # Units: TNG masses are 1e10 Msun/h, coordinates are ckpc/h.
        out["n_particles"] = n_particles
        out["mass_sum_code"] = float(masses.sum())
        out["mass_sum_1e10_msun_over_h"] = float(masses.sum())
        out["coord_min"] = [float(x) for x in coords.min(axis=0)] if n_particles else []
        out["coord_max"] = [float(x) for x in coords.max(axis=0)] if n_particles else []
        if n_particles == 0:
            raise SystemExit("VERIFY FAILED: cutout contains zero PartType4 particles")
        if not masses.sum() > 0:
            raise SystemExit("VERIFY FAILED: PartType4 masses sum to zero")
        header_attrs = {k: str(v) for k, v in handle.attrs.items()}
        out["hdf5_attrs"] = header_attrs
    return out


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded DR2 + PartType4 acquisition")
    parser.add_argument("--subhalo", type=int, default=503987)
    parser.add_argument("--out", type=Path, default=Path("acquired"))
    args = parser.parse_args(argv)

    key = _key()  # refuses before any network activity when absent
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    print("Credential: TNG_API_KEY present; value never printed, never stored, never in a URL.")
    probe = probe_api(args.subhalo, key)
    print(f"API probe: HTTP {probe['status']} for subhalo {args.subhalo}")

    records: Dict[str, Any] = {}
    paths = {
        "atlas": out / f"skirt_atlas2_{args.subhalo}.tar.gz",
        "cutout": out / f"cutout_{args.subhalo}.hdf5",
    }
    for kind, dest in paths.items():
        url = product_url(args.subhalo, kind)
        record = download(url, dest)
        record["sha256"] = record.get("sha256") or _sha256(dest)
        record["url"] = url  # no credential in the URL by construction
        records[kind] = record
        print(f"{kind}: {record['status']} {record['bytes']} bytes sha256={record['sha256'][:16]}...")

    atlas_check = verify_atlas(paths["atlas"])
    cutout_check = verify_cutout(paths["cutout"])

    # Mass accounting: the API's mass_stars is in 1e10 Msun/h, the same code
    # unit as PartType4/Masses, so the cutout must reproduce it.
    api_mass = probe["fields"].get("mass_stars")
    if api_mass:
        ratio = float(cutout_check["mass_sum_code"]) / float(api_mass)
        cutout_check["api_mass_stars_code"] = float(api_mass)
        cutout_check["mass_ratio_cutout_over_api"] = ratio
        if not 0.5 <= ratio <= 2.0:
            raise SystemExit(
                f"VERIFY FAILED: cutout stellar mass {cutout_check['mass_sum_code']:.4g} is "
                f"{ratio:.3f}x the API mass_stars {float(api_mass):.4g}; wrong subhalo or fields"
            )
        print(f"mass accounting: cutout/API = {ratio:.6f}")
    print(f"atlas: {atlas_check['tar_members_fits']} FITS members")
    print(f"cutout: {cutout_check['n_particles']} PartType4 particles")

    manifest = {
        "schema": "galfold.tng_pair_manifest/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "simulation": RUN,
        "snapshot": SNAPSHOT,
        "subhalo_id": args.subhalo,
        "credential": {"name": "TNG_API_KEY", "present": True, "value_recorded": False},
        "subhalo_identity": {
            "requested": args.subhalo,
            "api_id": probe["fields"].get("id") if isinstance(probe.get("fields"), dict) else None,
            "matched": (probe["fields"].get("id") == args.subhalo),
        },
        "api_probe": probe,
        "products": records,
        "verification": {"atlas": atlas_check, "cutout": cutout_check},
        "units": {
            "parttype4_masses": "1e10 Msun / h (TNG code units)",
            "parttype4_coordinates": "ckpc / h (TNG code units)",
            "dr2_intensity_maps": "MJy/sr (intensity, NOT mass)",
            "note": "SKIRT broadband images are intensity and must never be treated as mass maps.",
        },
        "environment": {
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
            "github_sha": os.environ.get("GITHUB_SHA"),
        },
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"manifest written: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AcquisitionError as exc:
        print(f"ACQUISITION ERROR: {exc}", file=sys.stderr)
        raise SystemExit(3)
