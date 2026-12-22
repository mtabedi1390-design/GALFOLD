"""Verify a published Kaggle dataset without relying on Kaggle's bulk ZIP route.

Kaggle may expand the original atlas archive at ingest. This audit therefore
downloads the recorded manifest first, then retrieves each manifest-listed FITS
member individually and recomputes its SHA-256. The PartType4 cutout is checked
independently by both byte digest and its scientific particle/mass summary.

No intensity map is converted to mass. Only the FO/EO broadband intensity
products are checked for BUNIT=MJy/sr; physical diagnostic maps such as
stellarmass.fits are not misclassified as intensity maps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

INTENSITY_PREFIXES = (
    "GALEX_", "PACS_", "SCUBA2_", "SDSS_", "SPIRE_",
    "UKIDSS_", "WISE_", "2MASS_", "VISTA_",
)
MODEL_VIEWS = {"FO", "EO"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_cli(args: list[str], retries: int = 3) -> subprocess.CompletedProcess[str]:
    last: subprocess.CompletedProcess[str] | None = None
    for attempt in range(retries):
        last = subprocess.run(args, text=True, capture_output=True)
        if last.returncode == 0:
            return last
        if attempt + 1 < retries:
            time.sleep(2 ** attempt)
    assert last is not None
    raise RuntimeError(
        f"Kaggle command failed ({last.returncode}): {' '.join(args)}\n"
        f"{last.stderr[-2000:]}"
    )


def download_file(handle: str, relative_path: str, output_dir: Path, retries: int = 4) -> Tuple[bool, str]:
    command = [
        "kaggle", "datasets", "download", handle,
        "--file", relative_path,
        "--path", str(output_dir),
        "--unzip",
    ]
    error = ""
    for attempt in range(retries):
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode == 0:
            return True, ""
        error = (result.stderr or result.stdout or f"exit={result.returncode}")[-1500:]
        if attempt + 1 < retries:
            time.sleep(3 * (attempt + 1))
    return False, error


def bunit_is_mjy_sr(filename: str) -> bool:
    """Whether this is one of the FO/EO broadband FITS inputs, not a mass map."""
    stem = Path(filename).stem
    if stem.endswith("_nodust"):
        stem = stem[: -len("_nodust")]
    parts = stem.split("_")
    view_index = next((i for i, part in enumerate(parts) if part in MODEL_VIEWS), None)
    if view_index is None or view_index + 1 >= len(parts):
        return False
    band = "_".join(parts[view_index + 1 :])
    return band.startswith(INTENSITY_PREFIXES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handle", default=None, help="Kaggle owner/dataset handle")
    parser.add_argument("--out", type=Path, default=Path("mounted"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    if args.workers < 1 or args.workers > 8:
        parser.error("--workers must be between 1 and 8")

    username = os.environ.get("KAGGLE_USERNAME", "tahaabedi")
    handle = args.handle or os.environ.get("KAGGLE_DATASET_HANDLE")
    if not handle:
        slug = os.environ.get("SLUG")
        handle = f"{username}/{slug}" if slug else ""
    if not handle or "/" not in handle:
        parser.error("pass --handle owner/dataset or set KAGGLE_DATASET_HANDLE / SLUG")

    report: Dict[str, Any] = {
        "schema": "galfold.kaggle_member_audit/v2",
        "dataset_handle": handle,
        "workers": args.workers,
        "status": "running",
        "products": {},
        "atlas_members": {},
        "input_bunit": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        status_result = run_cli(["kaggle", "datasets", "status", handle, "--format", "json"])
        status = json.loads(status_result.stdout)
        report["dataset_status"] = status
        if status.get("status") != "ready":
            raise RuntimeError(f"Kaggle dataset is not ready: {status}")

        # Download manifest independently: the full-dataset archive endpoint is
        # deliberately not used because it returns 404 for this 294-member dataset.
        ok, error = download_file(handle, "manifest.json", args.out)
        manifest_path = args.out / "manifest.json"
        if not ok or not manifest_path.exists():
            raise RuntimeError(f"could not retrieve manifest.json: {error}")
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        report["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
        report["manifest_schema"] = manifest.get("schema")

        products = manifest.get("products") or {}
        verification = manifest.get("verification") or {}
        cutout_record = products.get("cutout") or {}
        atlas_record = products.get("atlas") or {}
        expected = (verification.get("atlas") or {}).get("member_sha256") or {}
        if not cutout_record.get("sha256") or not cutout_record.get("path"):
            raise RuntimeError("manifest lacks cutout path/SHA-256")
        if not atlas_record.get("path") or not expected:
            raise RuntimeError("manifest lacks atlas path or per-member SHA-256 digests")
        report["expected_atlas_members"] = len(expected)
        if len(expected) != int((verification.get("atlas") or {}).get("n_member_digests", len(expected))):
            raise RuntimeError("manifest n_member_digests does not match the digest map")

        # The uploaded archive is expanded by Kaggle to a directory bearing the
        # archive's stem, e.g. skirt_atlas2_503987.tar.gz -> skirt_atlas2_503987/.
        archive_name = Path(str(atlas_record["path"])).name
        atlas_dir = archive_name[:-7] if archive_name.endswith(".tar.gz") else Path(archive_name).stem
        report["atlas_directory"] = atlas_dir

        # Cutout: retrieve and verify exact bytes, then independently reopen HDF5.
        cutout_name = Path(str(cutout_record["path"])).name
        ok, error = download_file(handle, cutout_name, args.out)
        cutout_path = args.out / cutout_name
        if not ok or not cutout_path.exists():
            report["products"]["cutout"] = {"present": False, "download_error": error}
            raise RuntimeError(f"could not retrieve PartType4 cutout: {error}")
        cutout_sha = sha256_file(cutout_path)
        cutout_bytes = cutout_path.stat().st_size
        cutout_sha_ok = cutout_sha == cutout_record["sha256"]
        cutout_size_ok = cutout_bytes == int(cutout_record.get("bytes", cutout_bytes))
        import h5py
        with h5py.File(cutout_path, "r") as h5:
            if "PartType4" not in h5:
                raise RuntimeError("downloaded cutout has no PartType4 group")
            group = h5["PartType4"]
            if "Masses" not in group or "Coordinates" not in group:
                raise RuntimeError("PartType4 lacks Masses or Coordinates")
            particle_count = int(group["Masses"].shape[0])
            mass_sum = float(group["Masses"][:].sum(dtype="float64"))
        original_cutout = (manifest.get("verification") or {}).get("cutout") or {}
        expected_count = original_cutout.get("n_particles")
        expected_mass = original_cutout.get("mass_sum_code")
        mass_rel_error = (
            abs(mass_sum - float(expected_mass)) / abs(float(expected_mass))
            if expected_mass not in (None, 0) else None
        )
        report["products"]["cutout"] = {
            "present": True,
            "bytes": cutout_bytes,
            "sha256": cutout_sha,
            "sha256_matches_manifest": cutout_sha_ok,
            "size_matches_manifest": cutout_size_ok,
            "parttype4_particles": particle_count,
            "parttype4_mass_sum_code": mass_sum,
            "particle_count_matches_manifest": (
                particle_count == int(expected_count) if expected_count is not None else None
            ),
            "mass_sum_relative_error_vs_manifest": mass_rel_error,
        }

        # Download all 294 FITS members as individual files. A bounded worker pool
        # prevents API bursts while avoiding 294 sequential round trips.
        member_results: Dict[str, Dict[str, Any]] = {}
        tasks = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for member_name in sorted(expected):
                filename = Path(member_name).name
                relative_path = f"{atlas_dir}/{filename}"
                future = pool.submit(download_file, handle, relative_path, args.out)
                tasks[future] = (filename, relative_path, expected[member_name])
            for future in as_completed(tasks):
                filename, relative_path, wanted = tasks[future]
                try:
                    ok, error = future.result()
                except Exception as exc:  # noqa: BLE001
                    ok, error = False, f"{type(exc).__name__}: {exc}"
                path = args.out / relative_path
                if not ok or not path.exists():
                    member_results[filename] = {
                        "present": False,
                        "sha256_matches_manifest": False,
                        "download_error": error,
                    }
                    continue
                digest = sha256_file(path)
                member_results[filename] = {
                    "present": True,
                    "bytes": path.stat().st_size,
                    "sha256_matches_manifest": digest == wanted,
                }

        matched = sum(
            bool(item.get("present") and item.get("sha256_matches_manifest"))
            for item in member_results.values()
        )
        missing = sum(not item.get("present") for item in member_results.values())
        mismatched = sum(
            bool(item.get("present") and not item.get("sha256_matches_manifest"))
            for item in member_results.values()
        )
        report["atlas_members"] = {
            "expected": len(expected),
            "downloaded": len(member_results) - missing,
            "matched": matched,
            "missing": missing,
            "mismatched": mismatched,
            "member_results": member_results,
        }

        # Validate the unit contract for every FO/EO broadband intensity input.
        bunit_results: Dict[str, Dict[str, Any]] = {}
        intensity_names = [Path(name).name for name in expected if bunit_is_mjy_sr(name)]
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise RuntimeError("astropy is required to verify FITS BUNIT headers") from exc
        for filename in sorted(set(intensity_names)):
            path = args.out / atlas_dir / filename
            if not path.exists():
                bunit_results[filename] = {"present": False, "BUNIT": None, "valid": False}
                continue
            header = fits.getheader(path, 0)
            bunit = str(header.get("BUNIT") or "").strip()
            normalized = "".join(bunit.lower().split())
            bunit_results[filename] = {
                "present": True,
                "BUNIT": bunit,
                "valid": normalized == "mjy/sr",
            }
        bunit_valid = sum(bool(x.get("valid")) for x in bunit_results.values())
        bunit_invalid = len(bunit_results) - bunit_valid
        report["input_bunit"] = {
            "expected": "MJy/sr",
            "checked": len(bunit_results),
            "valid": bunit_valid,
            "invalid_or_missing": bunit_invalid,
            "files": bunit_results,
        }

        cutout_ok = (
            cutout_sha_ok and cutout_size_ok
            and (expected_count is None or particle_count == int(expected_count))
            and (mass_rel_error is None or mass_rel_error <= 1e-8)
        )
        atlas_ok = matched == len(expected) and missing == 0 and mismatched == 0
        bunit_ok = len(bunit_results) > 0 and bunit_invalid == 0
        report["checks"] = {
            "cutout_bytes_verified": bool(cutout_ok),
            "all_atlas_member_sha256_verified": bool(atlas_ok),
            "all_fo_eo_intensity_bunit_mjy_sr": bool(bunit_ok),
        }
        report["all_checksums_verified"] = bool(cutout_sha_ok and cutout_size_ok and atlas_ok)
        report["passed"] = bool(cutout_ok and atlas_ok and bunit_ok)
        report["status"] = "passed" if report["passed"] else "failed"
    except Exception as exc:  # noqa: BLE001
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"

    report_path = Path("audit_results.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps({
        "status": report.get("status"),
        "dataset_status": report.get("dataset_status"),
        "manifest_sha256": report.get("manifest_sha256"),
        "atlas_members": {
            k: v for k, v in (report.get("atlas_members") or {}).items()
            if k != "member_results"
        },
        "input_bunit": {
            k: v for k, v in (report.get("input_bunit") or {}).items()
            if k != "files"
        },
        "cutout": report.get("products", {}).get("cutout"),
        "error": report.get("error"),
    }, indent=2))
    return 0 if report.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
