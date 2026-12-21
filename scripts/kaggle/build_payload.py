from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

ALLOWED_MODES = {"runtime_smoke", "compile", "project_import", "pytest", "gpu_smoke", "job"}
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
        "--job-spec",
        default=None,
        type=Path,
        help="Bounded job spec JSON; required when --mode job",
    )
    parser.add_argument(
        "--repository",
        default="https://github.com/mtabedi1390-design/GALFOLD.git",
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

    dataset_sources = config.get("dataset_sources", [])
    if not isinstance(dataset_sources, list) or not all(
        isinstance(item, str) for item in dataset_sources
    ):
        raise SystemExit("dataset_sources must be a list of Kaggle dataset handles")

    job_spec = None
    if mode == "job":
        if args.job_spec is None:
            raise SystemExit("--mode job requires --job-spec")
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from galfold.job_runtime import JobSpec, JobSpecError

        try:
            job_spec = JobSpec.from_dict(
                json.loads(args.job_spec.read_text(encoding="utf-8"))
            )
        except (JobSpecError, json.JSONDecodeError) as exc:
            raise SystemExit(f"invalid job spec: {exc}")
        if job_spec.accelerator != accelerator:
            raise SystemExit(
                "job spec accelerator "
                f"{job_spec.accelerator!r} != config accelerator {accelerator!r}"
            )

    run_config = {
        "repository": args.repository,
        "commit": args.commit,
        "mode": mode,
        "accelerator": accelerator,
        "enable_gpu": bool(config.get("enable_gpu", True)),
    }
    if job_spec is not None:
        run_config["job_spec"] = job_spec.to_dict()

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
    code_file = "galfold_job_runner.py" if mode == "job" else "galfold_remote_runner.py"
    (args.output / code_file).write_text(rendered, encoding="utf-8")

    metadata = {
        "id": kernel_id,
        "title": config.get("kernel_title", "GALFOLD Remote GPU Runner"),
        "code_file": code_file,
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
