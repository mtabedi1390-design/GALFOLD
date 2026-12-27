"""Stage-1 single-galaxy archive probe for the R2 camera audit.

Downloads ONE DR2 atlas archive (concurrency 1), enumerates every member
without unpacking, classifies the O1-O5 / FO / EO x SDSS band x dust(_nodust)
products, extracts only the required members, validates them as FITS, and
checks that the dust-free members correspond to the dust-attenuated ones.

Nothing here fits a galaxy, assumes a member naming scheme, or touches the
frozen split. Ambiguity is recorded, never resolved by guesswork.
"""
from __future__ import annotations
import hashlib, json, re, sys, tarfile, time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from galfold.cohort import download, product_url

SUBHALO = int(sys.argv[1]) if len(sys.argv) > 1 else 208816
WORK = Path("/tmp/r2probe")
OUT = _REPO / "docs/evidence/r2_camera_audit/single_galaxy_probe.json"
VIEWS = ("O1", "O2", "O3", "O4", "O5", "FO", "EO")
BANDS = {"u": r"(^|[^a-z])u([^a-z]|$)", "g": r"(^|[^a-z])g([^a-z]|$)",
         "r": r"(^|[^a-z])r([^a-z]|$)", "i": r"(^|[^a-z])i([^a-z]|$)",
         "z": r"(^|[^a-z])z([^a-z]|$)"}


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(name: str) -> dict:
    stem = Path(name).stem
    upper = stem.upper()
    views = [view for view in VIEWS if re.search(rf"(^|[^A-Z0-9]){view}([^A-Z0-9]|$)", upper)]
    bands = [band for band, pattern in BANDS.items() if re.search(pattern, stem, re.I)]
    nodust = "nodust" in stem.lower().replace("_", "")
    return {"member": name, "views": views, "bands": bands,
            "dust_variant": "nodust" if nodust else "dust_attenuated",
            # NB: Path.stem strips the extension, so test the full member name.
            "is_fits": name.lower().endswith((".fits", ".fit", ".fits.gz"))}


def validate(path: Path) -> dict:
    from astropy.io import fits
    info: dict = {"member": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
    try:
        with fits.open(path, memmap=False) as hdul:
            info["hdus"] = len(hdul)
            data = next((h.data for h in hdul if h.data is not None), None)
            header = hdul[0].header
            if data is None:
                info["readable"] = False; info["error"] = "no image HDU"; return info
            arr = np.asarray(data)
            info.update({"readable": True, "shape": list(arr.shape), "dtype": str(arr.dtype),
                         "bunit": header.get("BUNIT"), "n_axes": int(arr.ndim)})
            finite = np.isfinite(arr)
            info["finite_fraction"] = round(float(finite.mean()), 6) if arr.size else 0.0
            values = arr[finite]
            if values.size:
                info["stats"] = {"min": float(values.min()), "max": float(values.max()),
                                 "median": float(np.median(values)), "mean": float(values.mean())}
            cdelt = [abs(float(header.get(k))) for k in ("CDELT1", "CDELT2") if header.get(k)]
            info["cdelt_deg"] = cdelt or None
            if cdelt and arr.ndim >= 2:
                info["fov_deg"] = [cdelt[0] * arr.shape[-1], cdelt[1] * arr.shape[-2]]
            info["axis_guess"] = ("y,x" if arr.ndim == 2 else
                                  "band,y,x" if arr.ndim == 3 else f"{arr.ndim}d")
            info["_compact"] = arr.astype(np.float64)
            return info
    except Exception as exc:  # noqa: BLE001
        info.update({"readable": False, "error": f"{type(exc).__name__}: {exc}"})
        return info


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"schema": "galfold.r2_single_galaxy_probe/v1", "stage": 1,
                      "subhalo": SUBHALO, "concurrency": 1, "views_expected": list(VIEWS),
                      "bands_expected": ["u", "g", "r", "i", "z"]}
    archive = WORK / f"atlas_{SUBHALO}.tar.gz"
    started = time.time()
    record = download(product_url(SUBHALO, "atlas"), archive)
    manifest["archive"] = {"status": record.get("status"), "bytes": record.get("bytes"),
                           "sha256": record.get("sha256"),
                           "download_s": round(time.time() - started, 1),
                           "size_mib": round(archive.stat().st_size / 2**20, 1)}

    # Enumerate every member; extract nothing at this point.
    members: list[dict] = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                members.append({"name": member.name, "bytes": member.size})
    manifest["archive"]["members_total"] = len(members)
    manifest["archive"]["member_listing"] = members
    classified = [classify(m["name"]) for m in members]
    manifest["classification"] = {
        "fits_members": [c["member"] for c in classified if c["is_fits"]],
        "by_view": {v: [c["member"] for c in classified if v in c["views"]] for v in VIEWS},
        "sdss_members": [c["member"] for c in classified if c["is_fits"] and c["bands"]
                         and re.search(r"SDSS", c["member"], re.I)],
        "dust_members": [c["member"] for c in classified if c["is_fits"] and c["bands"] and c["dust_variant"] == "dust_attenuated"],
        "nodust_members": [c["member"] for c in classified if c["is_fits"] and c["bands"] and c["dust_variant"] == "nodust"],
        "unclassified_fits": [c["member"] for c in classified if c["is_fits"] and not c["views"]],
    }
    manifest["coverage"] = {v: {"present": bool(manifest["classification"]["by_view"][v]),
                                "count": len(manifest["classification"]["by_view"][v])} for v in VIEWS}

    # Extract only SDSS-band image members (both dust variants).
    wanted = set(manifest["classification"]["sdss_members"])
    extracted: list[dict] = []
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name in wanted:
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                target = WORK / Path(member.name).name
                target.write_bytes(handle.read())
                extracted.append({"member": member.name, "path": target.name,
                                  "bytes": target.stat().st_size})
    manifest["extracted"] = extracted
    manifest["extraction"] = {"requested": len(wanted), "extracted": len(extracted),
                              "storage_mib": round(sum(e["bytes"] for e in extracted) / 2**20, 1)}

    # Validate each extracted FITS file.
    validations: list[dict] = []
    compact: dict[str, np.ndarray] = {}
    for entry in extracted:
        info = validate(WORK / entry["path"])
        if "_compact" in info:
            compact[entry["path"]] = info.pop("_compact")
        else:
            info.pop("_compact", None)
        info["member"] = entry["member"]
        validations.append(info)
    manifest["validation"] = validations

    # Dust-attenuated vs dust-free correspondence, per (view, band).
    pairs: list[dict] = []
    for entry in classified:
        if not entry["is_fits"] or not entry["bands"] or entry["dust_variant"] != "dust_attenuated":
            continue
        base = Path(entry["member"]).name
        for other in classified:
            if other["dust_variant"] != "nodust" or not other["is_fits"]:
                continue
            if sorted(other["bands"]) != sorted(entry["bands"]) or sorted(other["views"]) != sorted(entry["views"]):
                continue
            a, b = compact.get(base), compact.get(Path(other["member"]).name)
            if a is None or b is None or a.shape != b.shape:
                pairs.append({"view": entry["views"], "band": entry["bands"],
                              "dust": base, "nodust": Path(other["member"]).name,
                              "comparable": False}); continue
            fa, fb = np.isfinite(a), np.isfinite(b)
            both = fa & fb
            corr = float(np.corrcoef(a[both], b[both])[0, 1]) if both.sum() > 10 else None
            ratio = (a[both] / b[both]) if both.sum() else np.array([np.nan])
            pairs.append({"view": entry["views"], "band": entry["bands"], "dust": base,
                          "nodust": Path(other["member"]).name, "comparable": True,
                          "same_shape": True, "corr": None if corr is None else round(corr, 6),
                          "ratio_median": round(float(np.nanmedian(ratio)), 4),
                          "fraction_attenuated": round(float(np.mean(ratio < 0.999)), 4)})
            break
    manifest["dust_pairs"] = pairs

    manifest["timing_s"] = round(time.time() - started, 1)
    manifest["gate"] = {
        "o1_o5_present": all(manifest["coverage"][v]["present"] for v in ("O1", "O2", "O3", "O4", "O5")),
        "fo_eo_controls_present": all(manifest["coverage"][v]["present"] for v in ("FO", "EO")),
        "sdss_bands_present": {b: any(b in c["bands"] for c in classified if c["is_fits"]) for b in BANDS},
        "dust_and_nodust_present": bool(manifest["classification"]["dust_members"]) and bool(manifest["classification"]["nodust_members"]),
        "fits_all_readable": all(v.get("readable") for v in validations) if validations else False,
        "pairs_comparable": sum(1 for p in pairs if p.get("comparable")),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"archive": manifest["archive"]["size_mib"], "members": len(members),
                      "gate": manifest["gate"], "extraction": manifest["extraction"],
                      "timing_s": manifest["timing_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
