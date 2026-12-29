#!/usr/bin/env python3
"""Verify the exact-commit CUDA R2-OM3D real-cohort training artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

EXPECTED_SPLIT = "cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe"
EXPECTED_PARAMETERS = 6_011_522


def find_one(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one {name}, found {len(matches)}")
    return matches[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(output_dir: Path, expected_commit: str, min_updates: int = 50) -> dict[str, Any]:
    runtime_path = find_one(output_dir, "runtime_report.json")
    manifest_path = find_one(output_dir, "run_manifest.json")
    summary_path = find_one(output_dir, "r2_train_summary.json")
    smoke_path = find_one(output_dir, "r2_gpu_smoke.json")
    data_verification_path = find_one(output_dir, "r2_dataset_verification.json")
    metrics_path = find_one(output_dir, "r2_metrics.json")
    checkpoint_path = find_one(output_dir, "checkpoint.pt")

    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    data_verification = json.loads(data_verification_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    reasons = []
    if runtime.get("status") != "passed":
        reasons.append(f"runtime status={runtime.get('status')!r}")
    if runtime.get("mode") != "r2_train" or manifest.get("mode") != "r2_train":
        reasons.append("runtime or manifest mode is not r2_train")
    for key in ("requested_commit", "checked_out_commit"):
        if runtime.get(key) != expected_commit:
            reasons.append(f"{key} does not match expected commit")
    if manifest.get("commit") != expected_commit:
        reasons.append("run manifest commit does not match expected commit")
    if runtime.get("repository_checkout") != "verified":
        reasons.append("repository checkout was not verified")
    if runtime.get("source_compile") != "passed":
        reasons.append("source compilation did not pass")
    if runtime.get("cuda_available") is not True:
        reasons.append("CUDA was not available")
    if not isinstance(runtime.get("gpu_count"), int) or runtime.get("gpu_count", 0) < 1:
        reasons.append("no CUDA GPU was detected")
    if not runtime.get("gpus") or not runtime["gpus"][0].get("name"):
        reasons.append("GPU hardware identity is missing")
    if summary.get("status") != "passed":
        reasons.append(f"R2 training status={summary.get('status')!r}")
    if data_verification.get("status") != "passed":
        reasons.append("mounted private dataset did not pass the canonical data verifier")
    if data_verification.get("split_membership_sha256") != EXPECTED_SPLIT:
        reasons.append("mounted private dataset verifier split checksum mismatch")
    if data_verification.get("train_val_tensors_verified") != {"train": 89, "val": 21}:
        reasons.append("mounted private dataset verifier did not validate all train/validation tensors")
    if data_verification.get("test_partition_read") is not False:
        reasons.append("mounted private dataset verifier read the Test partition")
    if summary.get("parameter_count") != EXPECTED_PARAMETERS:
        reasons.append(f"parameter count is not {EXPECTED_PARAMETERS}")
    counters = summary.get("counters") or {}
    updates = int(counters.get("optimizer_steps", 0))
    if updates < min_updates:
        reasons.append(f"optimizer steps {updates} < required {min_updates}")
    if summary.get("split_membership_sha256") != EXPECTED_SPLIT:
        reasons.append("training split checksum mismatch")
    if summary.get("partition_counts") != {"train": 89, "val": 21, "test": 18}:
        reasons.append("training partition counts mismatch")
    if summary.get("test_partition_read") is not False:
        reasons.append("Test partition is not explicitly certified unread")
    if summary.get("dataset", {}).get("is_real_canonical_cohort") is not True:
        reasons.append("dataset is not certified as the real canonical cohort")
    if summary.get("dataset", {}).get("geometry_verified") is not False:
        reasons.append("geometry_verified changed from the required unresolved state")

    train_config = summary.get("train_config") or {}
    expected_config = {
        "batch_size": 1,
        "grad_accum": 2,
        "eval_every_updates": 10,
        "checkpoint_every_updates": 25,
        "seed": 2027,
        "device": "cuda",
        "dtype": "float32",
    }
    for key, value in expected_config.items():
        if train_config.get(key) != value:
            reasons.append(f"training configuration {key}={train_config.get(key)!r}, expected {value!r}")

    if smoke.get("passed") is not True:
        reasons.append("real-data CUDA optimizer smoke did not pass")
    if smoke.get("parameter_count") != EXPECTED_PARAMETERS:
        reasons.append("GPU smoke parameter count mismatch")
    if smoke.get("optimizer_steps") != 1 or smoke.get("weights_changed") is not True:
        reasons.append("GPU smoke did not complete one real optimizer update")
    if smoke.get("dataset_is_real_canonical_cohort") is not True:
        reasons.append("GPU smoke did not use real canonical cohort data")
    if smoke.get("test_partition_read") is not False:
        reasons.append("GPU smoke did not certify Test partition untouched")

    if metrics.get("partition") != "val" or metrics.get("test_partition_read") is not False:
        reasons.append("validation metrics have the wrong partition or read Test")
    if not (metrics.get("validation_controls") or {}).get("matched"):
        reasons.append("matched validation metrics are missing")
    if not (summary.get("final_validation") or {}).get("n") == 21:
        reasons.append("final validation does not cover all 21 validation galaxies")

    actual_checkpoint_sha = sha256_file(checkpoint_path)
    if summary.get("checkpoint_sha256") != actual_checkpoint_sha:
        reasons.append("checkpoint SHA-256 does not match the training summary")
    if int(summary.get("checkpoint_bytes", 0)) != checkpoint_path.stat().st_size:
        reasons.append("checkpoint byte count does not match the training summary")
    if runtime.get("torch_version") is None:
        reasons.append("PyTorch version is not recorded")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "expected_commit": expected_commit,
        "requested_commit": runtime.get("requested_commit"),
        "checked_out_commit": runtime.get("checked_out_commit"),
        "gpu": runtime.get("gpus", [None])[0],
        "parameter_count": summary.get("parameter_count"),
        "optimizer_steps": updates,
        "split_membership_sha256": summary.get("split_membership_sha256"),
        "mounted_dataset_verification": data_verification,
        "test_partition_read": summary.get("test_partition_read"),
        "checkpoint_sha256": actual_checkpoint_sha,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "final_validation": summary.get("final_validation"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--min-updates", type=int, default=50)
    args = parser.parse_args()
    result = verify(args.output_dir, args.expected_commit, args.min_updates)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
