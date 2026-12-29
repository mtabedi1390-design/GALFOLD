#!/usr/bin/env python3
"""Fail-closed verifier for the private canonical Cohort-128 tensor dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

EXPECTED_SPLIT = "cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe"
EXPECTED_COUNTS = {"train": 89, "val": 21, "test": 18}
ALLOWED_VIEW_VERSIONS = {
    "cohort128-views/published-los-v1",
    "cohort128-views/effective-operator-v2",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize_dataset_root(root: Path, work_dir: Path | None = None) -> Path:
    """Restore a Kaggle directory ZIP into a writable canonical dataset tree."""
    root = root.resolve()
    if (root / "galaxies").is_dir():
        return root
    archive = root / "galaxies.zip"
    if not archive.is_file():
        raise RuntimeError(f"canonical galaxies folder and galaxies.zip are both missing in {root}")
    staging = (work_dir or (Path(tempfile.gettempdir()) / "galfold-r2-canonical-dataset")).resolve()
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    for name in ("dataset_manifest.json", "normalization.json", "galaxies.jsonl"):
        source = root / name
        if not source.is_file():
            raise RuntimeError(f"canonical dataset sidecar missing: {source}")
        shutil.copy2(source, staging / name)
    with zipfile.ZipFile(archive, "r") as bundle:
        members = bundle.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError(f"unsafe path in galaxies.zip: {member.filename!r}")
        has_prefix = any(PurePosixPath(m.filename).parts[:1] == ("galaxies",) for m in members if m.filename)
        extraction_root = staging if has_prefix else (staging / "galaxies")
        extraction_root.mkdir(parents=True, exist_ok=True)
        bundle.extractall(extraction_root)
    galaxy_dir = staging / "galaxies"
    if not galaxy_dir.is_dir() or len(list(galaxy_dir.glob("*.npz"))) != 128:
        raise RuntimeError("galaxies.zip did not materialize exactly 128 canonical NPZ tensors")
    return staging

def verify_dataset(root: Path) -> dict[str, Any]:
    import numpy as np
    import sys

    repository = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repository / "src"))
    from galfold import cohort_contract as CC

    source_root = root.resolve()
    materialized_root = Path(tempfile.gettempdir()) / "galfold-r2-canonical-dataset"
    root = materialize_dataset_root(source_root, materialized_root)
    manifest_path = root / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"dataset_manifest.json missing in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != CC.TENSOR_SCHEMA_VERSION:
        raise RuntimeError(f"tensor schema mismatch: {manifest.get('schema')!r}")
    if manifest.get("data_contract_version") != CC.DATA_CONTRACT_VERSION:
        raise RuntimeError("data contract version does not match the repository")
    if manifest.get("split_membership_sha256") != EXPECTED_SPLIT:
        raise RuntimeError("dataset split checksum does not match the frozen Cohort-128 split")
    if manifest.get("target_contract", {}).get("version") != CC.TARGET_CONTRACT.version:
        raise RuntimeError("target contract version mismatch")
    if manifest.get("target_contract", {}).get("extent_kpc") != 80.0:
        raise RuntimeError("target field of view must be the fixed 80 kpc cube")
    if manifest.get("target_contract", {}).get("n_vox") != 64:
        raise RuntimeError("target grid must be 64^3")
    view_version = manifest.get("view_contract_version")
    if view_version not in ALLOWED_VIEW_VERSIONS:
        raise RuntimeError(f"unsupported source view contract: {view_version!r}")

    input_contract = manifest.get("input_contract") or {}
    expected_transform = [[-1, 0], [0, 1]]
    if input_contract.get("image_plane_transform") != expected_transform:
        raise RuntimeError("the canonical image-plane transform is not the frozen x-mirror")
    if input_contract.get("transform_applied_at") != "ingestion":
        raise RuntimeError("the frozen image-plane transform must be recorded as ingestion-time")
    if input_contract.get("unit") != "MJy/sr":
        raise RuntimeError("input intensity unit must remain MJy/sr")
    if input_contract.get("bands") != ["u", "g", "r", "i", "z"]:
        raise RuntimeError("input band order mismatch")
    if input_contract.get("views") != ["O1", "O2", "O3", "O4", "O5"]:
        raise RuntimeError("source view inventory mismatch")
    if manifest.get("n_galaxies_expected") != 128 or manifest.get("n_galaxies_complete") != 128:
        raise RuntimeError("dataset must contain 128 of 128 complete galaxies")
    if manifest.get("complete_by_partition") != EXPECTED_COUNTS:
        raise RuntimeError("dataset partition counts do not match 89/21/18")
    if manifest.get("camera_contract", {}).get("geometry_verified") is not False:
        raise RuntimeError("geometry_verified must remain false until independently closed")

    # CanonicalDataset verifies target domain, split checksum, shapes and the
    # train-only normalization. It reads the committed split from this checkout.
    dataset = CC.CanonicalDataset(root)
    counts = {name: len(ids) for name, ids in dataset.split.partitions.items()}
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"partition counts mismatch: {counts}")
    normalization = dataset.normalization
    if normalization is None or normalization.fit_partitions != ("train",):
        raise RuntimeError("normalization is not fitted on train only")
    if normalization.source_split_sha256 != EXPECTED_SPLIT:
        raise RuntimeError("normalization belongs to a different split")

    records_path = root / "galaxies.jsonl"
    if not records_path.is_file():
        raise RuntimeError("galaxies.jsonl missing")
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # galaxies.jsonl is append-only and may retain historical records. The
    # final row for each ID is the materialized tensor record.
    record_by_id = {int(row["galaxy_id"]): row for row in records}
    expected_ids = set().union(*(set(ids) for ids in dataset.split.partitions.values()))
    if set(record_by_id) != expected_ids or len(record_by_id) != 128:
        raise RuntimeError("galaxies.jsonl unique membership differs from the frozen split")

    verified = {"train": 0, "val": 0}
    total_tensor_bytes = 0
    for partition in ("train", "val"):
        for galaxy_id in dataset.split.partitions[partition]:
            record = record_by_id[int(galaxy_id)]
            path = root / "galaxies" / f"{int(galaxy_id)}.npz"
            if not path.is_file():
                raise RuntimeError(f"missing tensor file for {galaxy_id}")
            if path.stat().st_size != int(record["npz_bytes"]):
                raise RuntimeError(f"tensor byte-count mismatch for {galaxy_id}")
            if record.get("partition") != partition or record.get("ok") is not True:
                raise RuntimeError(f"manifest partition/status mismatch for {galaxy_id}")
            sample = dataset.load(int(galaxy_id), partition=partition)
            if sample.metadata.get("tensor_sha256") != record.get("tensor_sha256"):
                raise RuntimeError(f"tensor-content SHA-256 mismatch for {galaxy_id}")
            if set(sample.input_images) != set(CC.VIEWS):
                raise RuntimeError(f"view inventory mismatch for {galaxy_id}")
            for view in CC.VIEWS:
                image = np.asarray(sample.input_images[view])
                if image.shape != (5, 100, 100) or not np.isfinite(image).all():
                    raise RuntimeError(f"invalid image tensor {galaxy_id}/{view}")
            target = np.asarray(sample.target_mass)
            if target.shape != (64, 64, 64) or not np.isfinite(target).all():
                raise RuntimeError(f"invalid 64^3 target for {galaxy_id}")
            if float(target.sum()) <= 0 or np.any(target < 0):
                raise RuntimeError(f"non-positive or negative target mass for {galaxy_id}")
            if sample.metadata.get("partition") != partition:
                raise RuntimeError(f"NPZ metadata partition mismatch for {galaxy_id}")
            populations = sample.metadata.get("populations") or {}
            if populations.get("genuine_mass_msun") is None:
                raise RuntimeError(f"genuine-star mass provenance missing for {galaxy_id}")
            verified[partition] += 1
            total_tensor_bytes += path.stat().st_size

    # Test membership is counted from the split record only. Test NPZ files are
    # not opened, hashed, passed to CanonicalDataset.load, or used in training.
    result = {
        "schema": "galfold.r2_dataset_verification/v1",
        "status": "passed",
        "dataset_root": str(root),
        "source_dataset_root": str(source_root),
        "dataset_materialized_from_zip": root != source_root,
        "data_contract_version": manifest.get("data_contract_version"),
        "source_view_contract_version": view_version,
        "split_membership_sha256": EXPECTED_SPLIT,
        "partition_counts": counts,
        "train_val_tensors_verified": verified,
        "test_partition_read": False,
        "test_membership_count_only": len(dataset.split.partitions["test"]),
        "test_tensor_files_opened": 0,
        "train_only_normalization": True,
        "image_transform_applied_at": "ingestion",
        "image_plane_transform": expected_transform,
        "geometry_verified": False,
        "train_val_tensor_bytes": total_tensor_bytes,
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "normalization_sha256": sha256_file(root / "normalization.json"),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = verify_dataset(args.dataset)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
