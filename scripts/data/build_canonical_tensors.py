"""Build the canonical, versioned Cohort-128 tensor dataset.

This replaces the ad-hoc GCBP-U cache for cohort work. It is deliberately
torch-free: the scientific data layer must not depend on a training framework.

What it produces, per galaxy (npz, one file):

* ``images_<view>`` ``(5, 100, 100)`` float32 - attenuated ``u, g, r, i, z``
  SKIRT intensity in ``MJy/sr``, block-averaged 8x8 from the native 800x800
  products (surface-brightness preserving), with the frozen image-plane transform
  ``[[-1,0],[0,1]]`` applied exactly once at ingestion.
* ``target`` ``(64, 64, 64)`` float32 - genuine-star mass per voxel in ``Msun`` on
  the fixed 80 kpc cube centred on ``SubhaloPos``. Wind-phase particles
  (``GFM_StellarFormationTime <= 0``) never enter it and are recorded separately.
* ``meta`` - identity, partition, populations, units, provenance, diagnostics.

Plus ``normalization.json`` fitted on the training partition only, a per-galaxy
manifest with checksums, and a dataset manifest binding everything to the split
checksum and the contract versions.

Usage::

    python scripts/data/build_canonical_tensors.py --count 128 \
        --tensors /tmp/cohort128_tensors --evidence docs/evidence/cohort128_loader
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold.cohort import API, RUN, SNAPSHOT, download, product_url  # noqa: E402

IMAGE_SIZE = 100          # stored image side: 800 -> 100 by a factor-8 block mean
DOWN_FACTOR = 800 // IMAGE_SIZE
FROZEN = np.array(CC.FROZEN_IMAGE_MATRIX)


# ------------------------------------------------------------------- utilities
def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def array_digest(arrays: Dict[str, np.ndarray]) -> str:
    """Deterministic identity over the stored tensors (dtype, shape, bytes)."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        digest.update(name.encode())
        digest.update(str(arr.dtype).encode())
        digest.update(str(arr.shape).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def api_metadata(sid: int) -> Dict[str, object]:
    import urllib.error
    import urllib.request

    url = f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/"
    key = os.environ.get("TNG_API_KEY", "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"api-key": key}),
                                    timeout=300) as handle:
            meta = json.loads(handle.read().decode())
        return {"ok": True, "id": meta.get("id"), "snap": meta.get("snap"),
                "pos": [meta.get("pos_x"), meta.get("pos_y"), meta.get("pos_z")],
                "mass_stars": meta.get("mass_stars"), "windmass": meta.get("windmass"),
                "mass_gas": meta.get("mass_gas"), "sfr": meta.get("sfr")}
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        secret = os.environ.get("TNG_API_KEY", "")
        if secret and len(secret) > 6:
            text = text.replace(secret, "<redacted>")
        return {"ok": False, "error": f"{type(exc).__name__}: {text[:200]}"}


def read_member(tar: "tarfile.TarFile", name: str) -> "tuple[np.ndarray, str, str]":
    """Read one FITS member: returns ``(image, BUNIT, sha256 of the member bytes)``."""
    from astropy.io import fits

    handle = tar.extractfile(name)
    if handle is None:
        raise CC.ContractError(f"member {name} could not be read")
    payload = handle.read()
    with fits.open(io.BytesIO(payload), memmap=False) as hdul:
        for hdu in hdul:
            if getattr(hdu, "data", None) is not None and getattr(hdu.data, "ndim", 0) == 2:
                return (np.asarray(hdu.data, dtype=np.float64),
                        (hdu.header.get("BUNIT") or ""), hashlib.sha256(payload).hexdigest())
    raise CC.ContractError(f"member {name} has no 2-D image HDU")


def block_mean(image: np.ndarray, size: int) -> np.ndarray:
    """Area-average to exactly ``size``; surface brightness is preserved, flux is not lost."""
    if image.ndim != 2:
        raise CC.ContractError(f"expected 2-D image, got {image.shape}")
    if image.shape[0] % size or image.shape[1] % size:
        raise CC.ContractError(f"{image.shape} is not divisible into {size}")
    factor = image.shape[0] // size
    out = image.reshape(size, factor, size, factor).mean(axis=(1, 3))
    if out.shape != (size, size):
        raise CC.ContractError("block-mean contract violated")
    return out


# ---------------------------------------------------------- pure tensorisation
def tensorise_particles(coords: np.ndarray, masses: np.ndarray, sft: np.ndarray,
                        ids: np.ndarray, header: Dict[str, float], origin: np.ndarray,
                        contract: CC.TargetContract = CC.TARGET_CONTRACT) -> Dict[str, object]:
    """Build the genuine-star mass cube from one cutout's PartType4 arrays.

    Pure: no I/O, no network, no model. ``origin`` is ``SubhaloPos`` in the same units as
    ``coords`` (comoving ckpc/h); both are converted to physical kpc with ``a/h`` before
    subtraction, then wrapped with the box period, so the fixed domain is centred on the
    galaxy for every member of the cohort. Wind-phase particles (``SFT <= 0``) are
    excluded from the target and reported separately.
    """
    h = float(header.get("HubbleParam", 0.6774))
    a = float(header.get("Time", 1.0))
    box_ckpch = float(header.get("BoxSize", 0.0))
    mass_unit = float(header.get("Mass_Unit", 1e10))
    if (coords.ndim != 2 or coords.shape[1] != 3
            or masses.shape != (coords.shape[0],) or sft.shape != (coords.shape[0],)):
        raise CC.ContractError("PartType4 arrays disagree in length")

    mass_msun = masses * mass_unit / h
    genuine = sft > 0
    if not genuine.any():
        raise CC.ContractError("no genuine stars (SFT > 0) in PartType4")

    box_kpc = box_ckpch / h * a
    rel = coords / h * a - np.asarray(origin, dtype=float) / h * a
    if box_kpc > 0:
        rel = (rel + box_kpc / 2.0) % box_kpc - box_kpc / 2.0

    volume, diagnostics = CC.voxelise(rel[genuine], mass_msun[genuine], contract)
    return {
        "volume": volume,
        "populations": {
            "n_particles_total": int(coords.shape[0]),
            "n_genuine": int(genuine.sum()),
            "n_wind": int((~genuine).sum()),
            "genuine_mass_msun": float(mass_msun[genuine].sum()),
            "wind_mass_msun": float(mass_msun[~genuine].sum()),
            "particle_ids_unique": bool(np.unique(ids).size == ids.size),
            "excluded_wind_from_target": True,
        },
        "units": {"hubble": h, "scale_factor": a, "box_kpc": box_kpc,
                  "mass_unit_msun": mass_unit,
                  "coord_conversion": "ckpc/h comoving -> kpc via a/h",
                  "mass_conversion": "1e10 Msun/h -> Msun via /h"},
        "target_diagnostics": diagnostics,
    }


def tensorise_images(tar: "tarfile.TarFile") -> "tuple[Dict[str, np.ndarray], Dict[str, object]]":
    """Read the five contracted views, apply the frozen transform exactly once.

    The transform is applied here and nowhere else: the stored tensor is the model input
    orientation, so re-applying it downstream would silently mirror the galaxy twice.
    """
    names = [m.name for m in tar.getmembers() if m.isfile()]
    audit = CC.audit_member_inventory(names)
    if audit["unrecognised"]:
        raise CC.ContractError(f"unclassified archive members: "
                               f"{audit['unrecognised'][:5]}")
    if audit["missing_input_cells"]:
        raise CC.ContractError(f"archive is missing canonical input cells: "
                               f"{audit['missing_input_cells'][:5]}")

    lookup: Dict[str, str] = {}
    galaxies = sorted({entry.get("galaxy") for entry in audit["members"]
                       if entry["category"] == "canonical_input"})
    if len(galaxies) != 1:
        raise CC.ContractError(f"archive mixes input members from several galaxies: {galaxies}")
    for entry in audit["members"]:
        if entry["category"] != "canonical_input":
            continue
        key = f"{entry['view']}_{entry['band']}"
        if key not in lookup or entry["member"] < lookup[key]:
            lookup[key] = entry["member"]

    images: Dict[str, np.ndarray] = {}
    inputs_by_view: Dict[str, Dict[str, object]] = {}
    units_seen: set = set()
    for view in CC.VIEWS:
        stack = np.zeros((len(CC.BANDS), IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        members: Dict[str, object] = {}
        for index, band in enumerate(CC.BANDS):
            name = lookup[f"{view}_{band}"]
            native, bunit, member_sha = read_member(tar, name)
            unit = (bunit or "").strip()
            if unit and unit != CC.INTENSITY_UNIT:
                raise CC.ContractError(f"{name} declares BUNIT {unit!r}, "
                                       f"contract requires {CC.INTENSITY_UNIT}")
            units_seen.add(unit or "<unset>")
            if native.shape != (800, 800):
                raise CC.ContractError(f"{name} has shape {native.shape}, not 800x800")
            coarse = block_mean(native, IMAGE_SIZE)
            stack[index] = np.ascontiguousarray(coarse[:, ::-1]).astype(np.float32)
            members[band] = {"member": name, "sha256": member_sha,
                             "bunit": unit or "<unset>"}
        images[view] = stack
        inputs_by_view[view] = members

    return images, {
        "bands": list(CC.BANDS), "views": list(CC.VIEWS),
        "shape": [len(CC.BANDS), IMAGE_SIZE, IMAGE_SIZE],
        "unit": CC.INTENSITY_UNIT, "dust_treatment": CC.DUST_TREATMENT,
        "downsampling": f"block mean {DOWN_FACTOR}x{DOWN_FACTOR} from 800x800",
        "image_transform": FROZEN.tolist(),
        "transform_applied_at": "ingestion, exactly once",
        "units_declared_in_members": sorted(units_seen),
        "inputs_by_view": inputs_by_view,
        "member_audit": audit,
    }


# --------------------------------------------------------------- one galaxy
def build_galaxy(sid: int, partition: str, work: Path,
                 contract: CC.TargetContract = CC.TARGET_CONTRACT) -> Dict[str, object]:
    """Download, extract and tensorise one galaxy. Raw bytes are deleted afterwards."""
    import h5py

    t0 = time.time()
    record: Dict[str, object] = {"galaxy_id": sid, "partition": partition,
                                 "snapshot": SNAPSHOT, "errors": [], "ok": False}
    cutout = work / f"cutout_{sid}.hdf5"
    atlas = work / f"atlas_{sid}.tar.gz"
    try:
        meta_api = api_metadata(sid)
        record["api"] = {k: meta_api.get(k) for k in ("ok", "id", "snap", "error")}
        if meta_api.get("id") is not None and int(meta_api["id"]) != sid:
            raise CC.ContractError(f"API returned subhalo {meta_api['id']} for {sid}")
        if not meta_api.get("ok"):
            raise CC.ContractError(f"subhalo metadata unavailable: {meta_api.get('error')}")

        # ---------- particles: genuine stars only ----------
        dl = download(product_url(sid, "cutout"), cutout, retries=3, timeout=3600)
        record["cutout"] = {k: dl.get(k) for k in ("status", "bytes", "sha256", "attempts")}
        origin = np.asarray(meta_api["pos"], dtype=float)
        if not np.isfinite(origin).all():
            raise CC.ContractError("SubhaloPos unavailable; centring convention cannot be met")
        with h5py.File(cutout, "r") as handle:
            group = handle["PartType4"]
            header = handle["Header"] if "Header" in handle else handle
            quantities = tensorise_particles(
                coords=np.asarray(group["Coordinates"], dtype=np.float64),
                masses=np.asarray(group["Masses"], dtype=np.float64),
                sft=np.asarray(group["GFM_StellarFormationTime"], dtype=np.float64),
                ids=np.asarray(group["ParticleIDs"], dtype=np.int64),
                header=dict(header.attrs),
                origin=origin,
                contract=contract,
            )
        volume = quantities.pop("volume")
        record.update({k: v for k, v in quantities.items()})
        if meta_api.get("mass_stars"):
            mass_unit = quantities["units"]["mass_unit_msun"]
            api_star = float(meta_api["mass_stars"]) * mass_unit / quantities["units"]["hubble"]
            record["catalogue"] = {
                "api_mass_stars_msun": api_star,
                "api_windmass_msun": (float(meta_api["windmass"]) * mass_unit
                                      / quantities["units"]["hubble"]
                                      if meta_api.get("windmass") is not None else None),
                "relative_residual_ppm": abs(float(
                    quantities["populations"]["genuine_mass_msun"]) - api_star) / api_star * 1e6
                    if api_star else None,
            }

        # ---------- images: O1-O5 attenuated, frozen transform once ----------
        dl = download(product_url(sid, "atlas"), atlas, retries=3, timeout=3600)
        record["atlas"] = {k: dl.get(k) for k in ("status", "bytes", "sha256", "attempts")}
        archive_sha = hashlib.sha256(atlas.read_bytes()).hexdigest()
        record["archive_sha256"] = archive_sha

        member_audit: Dict[str, object] = {}
        with tarfile.open(atlas, "r:gz") as tar:
            images, image_info = tensorise_images(tar)
        member_audit = image_info.pop("member_audit")
        record["images"] = image_info
        record["provenance"] = {
            "galaxy_id": sid, "partition": partition, "snapshot": SNAPSHOT,
            "split_membership_sha256": None,  # filled by the driver from the split
            "input_allowlist": [f"{v}_SDSS_{b}" for v in CC.VIEWS for b in CC.BANDS],
            "target_source": "PartType4 GFM_StellarFormationTime > 0 (genuine stars)",
            "target_unit": CC.TARGET_CONTRACT.unit,
            "target_contract": CC.TARGET_CONTRACT.version,
            "view_contract": CC.VIEW_CONTRACT_VERSION,
            "data_contract": CC.DATA_CONTRACT_VERSION,
            "archive_sha256": archive_sha,
            "inputs_by_view": image_info["inputs_by_view"],
        }
        record["member_audit"] = {k: member_audit[k] for k in
                                  ("counts_by_category", "n_members",
                                   "canonical_input_members", "missing_input_cells",
                                   "duplicate_input_cells", "unrecognised", "clean",
                                   "complete")}
        record["member_list"] = member_audit["members"]

        arrays = {f"images_{view}": images[view] for view in CC.VIEWS}
        arrays["target"] = volume.astype(np.float32)
        record["tensor_sha256"] = array_digest(arrays)
        record["arrays"] = arrays
        record["ok"] = True
        return record
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(f"{type(exc).__name__}: {exc}")
        record["traceback"] = traceback.format_exc()[-1200:]
        return record
    finally:
        record["duration_s"] = round(time.time() - t0, 1)
        for path in (cutout, atlas):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def save_galaxy(record: Dict[str, object], root: Path) -> Path:
    out = root / "galaxies" / f"{record['galaxy_id']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = record.pop("arrays")
    meta = {k: v for k, v in record.items()
            if k not in ("arrays", "traceback", "member_list", "provenance")}
    meta["provenance"] = record.get("provenance")
    np.savez_compressed(out, meta=np.array(json.dumps(meta)), **arrays)
    return out


# --------------------------------------------------------------------- driver
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build the canonical Cohort-128 tensors")
    ap.add_argument("--split", type=Path, default=Path("docs/evidence/cohort128/split.json"))
    ap.add_argument("--tensors", type=Path, default=Path("/tmp/cohort128_tensors"))
    ap.add_argument("--evidence", type=Path, default=Path("docs/evidence/cohort128_loader"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/cohort128_build_work"))
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--max-galaxies", type=int, default=None,
                    help="stop after N new galaxies (resumable)")
    ap.add_argument("--minute-budget", type=float, default=240.0)
    args = ap.parse_args(argv)

    root, ev = args.tensors, args.evidence
    root.mkdir(parents=True, exist_ok=True)
    (root / "galaxies").mkdir(exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)

    split = CC.load_canonical_split(args.split, expected_counts=CC.EXPECTED_COUNTS)
    manifest_path = root / "galaxies.jsonl"
    done: Dict[int, Dict] = {}
    if manifest_path.exists():
        for line in manifest_path.read_text().splitlines():
            try:
                row = json.loads(line)
                done[int(row["galaxy_id"])] = row
            except (json.JSONDecodeError, KeyError):
                continue

    started = time.time()
    order: List[tuple] = []
    for partition in ("train", "val", "test"):
        for sid in split.partitions[partition]:
            order.append((partition, sid))

    built = 0
    failures: List[Dict] = []
    for partition, sid in order:
        existing = done.get(sid)
        # a resumable artifact is only reusable when it was built under the current
        # contracts; anything else is rebuilt rather than silently mixed in
        if (existing and existing.get("ok")
                and existing.get("data_contract_version") == CC.DATA_CONTRACT_VERSION
                and existing.get("target_contract_version") == CC.TARGET_CONTRACT_VERSION
                and (root / "galaxies" / f"{sid}.npz").exists()):
            continue
        if args.max_galaxies is not None and built >= args.max_galaxies:
            print("galaxy budget reached", flush=True)
            break
        if (time.time() - started) / 60.0 > args.minute_budget:
            print("time budget reached", flush=True)
            break
        print(f"[{partition}] {sid}: building", flush=True)
        record = build_galaxy(sid, partition, args.work)
        if record.get("provenance") is not None:
            record["provenance"]["split_membership_sha256"] = split.membership_sha256
        if record.get("ok"):
            path = save_galaxy(record, root)
            record["npz_bytes"] = path.stat().st_size
            done[sid] = {k: record[k] for k in ("galaxy_id", "partition", "snapshot",
                                                "tensor_sha256", "archive_sha256",
                                                "npz_bytes", "ok")}
            done[sid]["data_contract_version"] = CC.DATA_CONTRACT_VERSION
            done[sid]["target_contract_version"] = CC.TARGET_CONTRACT_VERSION
            with manifest_path.open("a") as fh:
                fh.write(json.dumps(done[sid]) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            members_dir = ev / "members"
            members_dir.mkdir(parents=True, exist_ok=True)
            members = record.get("member_list") or []
            (members_dir / f"{sid}.json").write_text(json.dumps({
                "galaxy_id": sid, "partition": partition, "n_members": len(members),
                "counts_by_category": record["member_audit"]["counts_by_category"],
                "members": members,
            }, indent=1) + "\n")
            built += 1
            print(f"[{partition}] {sid}: ok ({record.get('duration_s')}s, "
                  f"{record['npz_bytes']/1e6:.2f} MB)", flush=True)
        else:
            failures.append({"galaxy_id": sid, "partition": partition,
                             "errors": record.get("errors"),
                             "traceback": record.get("traceback")})
            print(f"[{partition}] {sid}: FAILED {record.get('errors')}", flush=True)

    complete = {sid for sid, row in done.items()
                if row.get("ok") and (root / "galaxies" / f"{sid}.npz").exists()}
    n_expected = min(args.count, len(order))
    print(f"complete tensors: {len(complete)} / {n_expected}", flush=True)

    # ---------- train-only normalization ----------
    normalization = None
    if complete:
        by_band: Dict[str, List[np.ndarray]] = {b: [] for b in CC.BANDS}
        for sid in sorted(complete):
            if split.partition_of(sid) != "train":
                continue
            with np.load(root / "galaxies" / f"{sid}.npz", allow_pickle=False) as blob:
                for view in CC.VIEWS:
                    arr = blob[f"images_{view}"]
                    for index, band in enumerate(CC.BANDS):
                        by_band[band].append(arr[index])
        normalization = CC.fit_normalization(by_band)
        (root / "normalization.json").write_text(json.dumps(normalization.as_dict(), indent=2) + "\n")
        (ev / "normalization.json").write_text(json.dumps(normalization.as_dict(), indent=2) + "\n")

    # ---------- dataset manifest ----------
    counts = {p: sum(1 for sid in split.partitions[p] if sid in complete)
              for p in split.partitions}
    dataset_manifest = {
        "schema": CC.TENSOR_SCHEMA_VERSION,
        "data_contract_version": CC.DATA_CONTRACT_VERSION,
        "target_contract": CC.TARGET_CONTRACT.as_dict(),
        "input_contract": {
            "bands": list(CC.BANDS), "channel_order": list(CC.BANDS),
            "views": list(CC.VIEWS), "dust_treatment": CC.DUST_TREATMENT,
            "unit": CC.INTENSITY_UNIT, "stored_image_size": IMAGE_SIZE,
            "native_image_size": 800, "native_pixel_kpc": 0.1,
            "field_of_view_kpc": 80.0, "downsampling": f"block mean {DOWN_FACTOR}",
            "image_plane_transform": FROZEN.tolist(),
            "transform_applied_at": "ingestion",
            "normalized_formula": "asinh(x/scale_band) then (f-centre_band)/spread_band",
            "normalization_artifact": "normalization.json",
        },
        "view_contract_version": CC.VIEW_CONTRACT_VERSION,
        "view_contract": CC.view_contract(),
        "split_membership_sha256": split.membership_sha256,
        "split_seed": split.seed,
        "split_source": str(args.split),
        "partitions": {p: list(split.partitions[p]) for p in split.partitions},
        "n_galaxies_expected": n_expected,
        "n_galaxies_complete": len(complete),
        "complete_by_partition": counts,
        "normalization_version": CC.PREPROCESSING_VERSION if normalization else None,
        "camera_contract": {"operational_camera_frozen": True, "geometry_verified": False,
                            "projection_losses_enabled": False,
                            "note": "the x-mirror is a 2D image operation, never a 3D basis"},
        "created_by": "scripts/data/build_canonical_tensors.py",
        "n_failures": len(failures),
    }
    (root / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2) + "\n")
    (ev / "dataset_manifest.json").write_text(json.dumps(dataset_manifest, indent=2) + "\n")
    (ev / "tensor_build_manifest.jsonl").write_text(
        "".join(json.dumps(done[sid]) + "\n" for sid in sorted(done)))
    (ev / "tensor_build_failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    print(json.dumps({"complete": len(complete), "expected": n_expected,
                      "by_partition": counts, "failures": len(failures)}, indent=1))
    return 0 if len(complete) == n_expected and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
