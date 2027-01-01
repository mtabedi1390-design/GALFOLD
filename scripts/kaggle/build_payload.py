from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

ALLOWED_MODES = {"runtime_smoke", "compile", "project_import", "pytest", "gpu_smoke", "geolift_train"}
KERNEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9-]*$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a private Kaggle kernel payload.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument(
        "--mode", default=None,
        help="Override the runtime mode from the config file (audited per run)",
    )
    parser.add_argument(
        "--repository",
        default="https://github.com/mtabedi1390-design/GALFOLD.git",
    )
    parser.add_argument(
        "--dataset-source", action="append", default=[], metavar="OWNER/SLUG",
        help="Attach a Kaggle dataset to the kernel (repeatable; e.g. the private "
             "TNG cutout dataset published by the acquisition workflow).",
    )
    args = parser.parse_args(argv)

    config: dict[str, Any] = json.loads(args.config.read_text(encoding="utf-8"))
    kernel_id = os.getenv("KAGGLE_KERNEL_ID", "").strip()
    if not kernel_id or not KERNEL_ID_RE.fullmatch(kernel_id):
        raise SystemExit(
            "KAGGLE_KERNEL_ID must be set to the authoritative Kaggle handle "
            "(username/kernel-slug) as a GitHub Actions repository variable. "
            "It is the single source of the kernel identifier."
        )
    if not COMMIT_RE.fullmatch(args.commit):
        raise SystemExit("--commit must be a full 40-character Git commit SHA.")

    mode = args.mode or config.get("mode", "runtime_smoke")
    if mode not in ALLOWED_MODES:
        raise SystemExit(f"Unsupported mode {mode!r}; allowed: {sorted(ALLOWED_MODES)}")
    accelerator = config.get("accelerator", "NvidiaTeslaT4")
    if not isinstance(accelerator, str) or not accelerator.strip():
        raise SystemExit("accelerator must be a non-empty string")

    dataset_sources = list(config.get("dataset_sources", []))
    if not all(isinstance(item, str) and KERNEL_ID_RE.fullmatch(item) for item in dataset_sources):
        raise SystemExit("dataset_sources must be a list of Kaggle dataset handles (owner/slug)")
    for extra in args.dataset_source:
        if not KERNEL_ID_RE.fullmatch(extra):
            raise SystemExit(f"--dataset-source must be owner/slug, got {extra!r}")
        if extra not in dataset_sources:
            dataset_sources.append(extra)

    run_config = {
        "repository": args.repository,
        "commit": args.commit,
        "mode": mode,
        "accelerator": accelerator,
        "enable_gpu": bool(config.get("enable_gpu", True)),
    }
    # pass-through training controls for the geolift_train mode (scalars only)
    for key in ("time_budget_s", "n_galaxies", "epochs", "max_particles", "run_tests", "n_views",
                "half_extent_kpc", "batch_size", "lr", "width", "grid", "image_size",
                "expect_data_tier", "resume_from_attached", "direct_tng_acquisition",
                "cohort_size", "cohort_seed", "acquisition_workers",
                # direct-TNG acquisition controls and budget plumbing (scalars only)
                "request_interval_s", "storage_dtype", "min_free_gib", "cohort_location",
                "kernel_run_timeout_seconds", "kernel_reserve_s", "budget_from_throughput",
                "eval_max_galaxies", "eval_reserve_s", "cache_budget_gib",
                # multi-session acquisition (acquisition sessions stop at an exact quota)
                "acquire_max_new", "acquisition_part_index",
                # local CPU simulations only (never set for the Kaggle GPU profile)
                "device", "variant"):
        if key in config and isinstance(config[key], (int, float, bool, str)):
            run_config[key] = config[key]

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    template = args.template.read_text(encoding="utf-8")
    sentinel = "RUN_CONFIG: dict[str, Any] = {}"
    if template.count(sentinel) != 1:
        raise SystemExit("Runner template must contain exactly one RUN_CONFIG sentinel.")
    # JSON booleans/null are not Python literals; parse a quoted JSON string at runtime.
    encoded_config = repr(json.dumps(run_config, ensure_ascii=False))
    rendered = template.replace(
        sentinel,
        f"RUN_CONFIG: dict[str, Any] = json.loads({encoded_config})",
        1,
    )
    (args.output / "galfold_remote_runner.py").write_text(rendered, encoding="utf-8")

    metadata = {
        "id": kernel_id,
        "title": config.get("kernel_title", "GALFOLD Remote GPU Runner"),
        "code_file": "galfold_remote_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true" if config.get("enable_gpu", True) else "false",
        "enable_internet": "true" if config.get("enable_internet", True) else "false",
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (args.output / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "payload": str(args.output),
                "kernel_id": kernel_id,
                "mode": mode,
                "commit": args.commit,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
