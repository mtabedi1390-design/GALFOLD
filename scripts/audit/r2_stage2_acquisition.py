"""Stage-2 paced acquisition: the frozen six calibration + four validation galaxies.

One galaxy at a time (concurrency 1). Per galaxy: download the atlas once,
enumerate members, extract ONLY O1-O5 SDSS ugriz dust and _nodust members,
validate FITS and interpret the pixel scale from declared CUNIT metadata.
The archive is deleted immediately after extraction to bound disk use.
"""
from __future__ import annotations
import hashlib, json, re, shutil, sys, tarfile, tempfile, time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "audit"))
from galfold.cohort import download, product_url
from wcs_units import classify_scale

SPLIT = _REPO / "docs/evidence/r2_camera_audit_split.json"
OUT = _REPO / "docs/evidence/r2_camera_audit/stage2_manifest.json"
CALIBRATION = [208816, 601997, 544697, 208818, 582137, 184935]
VALIDATION = [63891, 63871, 418335, 610988]
VIEWS = ("O1", "O2", "O3", "O4", "O5")
BANDS = ("u", "g", "r", "i", "z")
WCS_KEYS = ("CUNIT1", "CUNIT2", "CDELT1", "CDELT2", "CTYPE1", "CTYPE2",
            "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def wanted(name: str) -> bool:
    base = Path(name).name
    if not base.lower().endswith(".fits") or "SDSS" not in base:
        return False
    return any(re.search(rf"_{v}_SDSS_{b}(_nodust)?\.fits$", base) for v in VIEWS for b in BANDS)


def validate(path: Path) -> dict:
    from astropy.io import fits
    info: dict = {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
    try:
        with fits.open(path, memmap=False) as hdul:
            header, data = hdul[0].header, None
            for hdu in hdul:
                if hdu.data is not None:
                    data = hdu.data; break
            if data is None:
                info.update(readable=False, error="no image HDU"); return info
            arr = np.asarray(data)
            finite = np.isfinite(arr)
            info.update(readable=True, shape=list(arr.shape), dtype=str(arr.dtype),
                        bunit=header.get("BUNIT"),
                        finite_fraction=round(float(finite.mean()), 6) if arr.size else 0.0)
            values = arr[finite]
            if values.size:
                info["min"], info["max"] = float(values.min()), float(values.max())
            info["wcs_header"] = {k: header.get(k) for k in WCS_KEYS}
            info["scale"] = classify_scale(header, n_pixels=arr.shape[-1])
            return info
    except Exception as exc:  # noqa: BLE001
        info.update(readable=False, error=f"{type(exc).__name__}: {exc}"); return info


def probe(sid: int, role: str, workroot: Path) -> dict:
    work = workroot / str(sid); work.mkdir(parents=True, exist_ok=True)
    archive = work / f"atlas_{sid}.tar.gz"
    started = time.time()
    rec: dict = {"subhalo": sid, "role": role}
    record = download(product_url(sid, "atlas"), archive)
    rec["archive"] = {"status": record.get("status"), "bytes": record.get("bytes"),
                      "sha256": record.get("sha256"),
                      "mib": round(archive.stat().st_size / 2**20, 1),
                      "download_s": round(time.time() - started, 1)}
    members: list[str] = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                members.append(member.name)
    rec["members_total"] = len(members)
    selected = sorted(n for n in members if wanted(n))
    expected = {f"TNG{sid}_{v}_SDSS_{b}{suf}.fits"
                for v in VIEWS for b in BANDS for suf in ("", "_nodust")}
    rec["selected"] = len(selected)
    rec["missing"] = sorted(expected - set(selected))
    rec["unexpected"] = sorted(set(selected) - expected)[:20]
    extracted: list[dict] = []
    with tarfile.open(archive, "r:gz") as tar:
        for name in selected:
            try:
                handle = tar.extractfile(name)
            except KeyError:
                continue
            if handle is None:
                continue
            target = work / Path(name).name
            target.write_bytes(handle.read())
            extracted.append(validate(target))
    rec["files"] = extracted
    readable = [f for f in extracted if f.get("readable")]
    scales = [f["scale"] for f in extracted if f.get("scale")]
    rec["validation"] = {
        "files": len(extracted), "readable": len(readable),
        "all_readable": bool(extracted) and len(readable) == len(extracted),
        "shapes": sorted({tuple(f.get("shape") or ()) for f in readable}),
        "bunits": sorted({str(f.get("bunit")) for f in readable}),
        "finite_all": all(f.get("finite_fraction", 0) == 1.0 for f in readable) if readable else False,
        "scale_statuses": sorted({s["status"] for s in scales}),
        "scale_kind": sorted({str(s.get("kind")) for s in scales}),
        "pixel_scale_pc": sorted({s.get("pixel_scale_pc") for s in scales if s.get("status") == "ok"}),
        "pixel_scale_arcsec": sorted({s.get("pixel_scale_arcsec") for s in scales if s.get("status") == "ok"}),
        "fov_kpc": sorted({s.get("fov_kpc") for s in scales if s.get("status") == "ok"}),
        "repr_scale": scales[0] if scales else None,
    }
    rec["storage_mib"] = round(sum(f["bytes"] for f in extracted) / 2**20, 1)
    rec["timing_s"] = round(time.time() - started, 1)
    shutil.rmtree(work, ignore_errors=True)  # archive deleted after extraction
    return rec


def main() -> int:
    text = SPLIT.read_text() if SPLIT.exists() else ""
    present = {int(x) for x in re.findall(r"\b(\d{4,7})\b", text)}
    verified = all(sid in present for sid in CALIBRATION + VALIDATION)
    if not verified:
        missing = [s for s in CALIBRATION + VALIDATION if s not in present]
        print(f"::error::split ids absent from {SPLIT.name}: {missing}", file=sys.stderr)
        return 5
    manifest: dict = {"schema": "galfold.r2_stage2_manifest/v1", "stage": 2,
                      "concurrency": 1, "split_ids_verified_against": SPLIT.name,
                      "calibration": CALIBRATION, "validation": VALIDATION,
                      "views": list(VIEWS), "bands": list(BANDS), "galaxies": []}
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        for sid in CALIBRATION + VALIDATION:
            role = "calibration" if sid in CALIBRATION else "validation"
            print(f"[{role}] {sid}: acquiring", flush=True)
            manifest["galaxies"].append(probe(sid, role, Path(tmp)))
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(manifest, indent=2) + "\n")  # incremental
            g = manifest["galaxies"][-1]
            print(f"[{role}] {sid}: {g['selected']} files, readable={g['validation']['readable']}, "
                  f"scale={g['validation']['scale_statuses']}, {g['timing_s']}s", flush=True)
    gals = manifest["galaxies"]
    manifest["totals"] = {
        "galaxies": len(gals), "all_selected_complete": all(not g["missing"] for g in gals),
        "all_readable": all(g["validation"]["all_readable"] for g in gals),
        "archive_mib": round(sum(g["archive"]["mib"] for g in gals), 1),
        "extracted_mib": round(sum(g["storage_mib"] for g in gals), 1),
        "wall_s": round(sum(g["timing_s"] for g in gals), 1),
        "scale_statuses": sorted({s for g in gals for s in g["validation"]["scale_statuses"]}),
        "pixel_scale_pc": sorted({p for g in gals for p in g["validation"]["pixel_scale_pc"]}),
        "fov_kpc": sorted({p for g in gals for p in g["validation"]["fov_kpc"]}),
    }
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
