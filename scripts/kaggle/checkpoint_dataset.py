"""Publish and mount GALFOLD checkpoints as a private Kaggle Dataset version.

Why a dataset: a Kaggle kernel's `/kaggle/working` output is durable as a
*version output*, but a later kernel session cannot mount another kernel's
output directly - `kaggle kernels push` uploads only the code file, and
`dataset_sources` is the supported mounting mechanism. So a checkpoint is
published as a private dataset version and mounted read-only at
`/kaggle/input/<slug>` in the continuation session.

CLI behaviour relied on here (verified against the pinned CLI, v2.2.5):

* ``kaggle datasets create -p DIR`` sends ``is_private = not public`` with
  ``public`` defaulting to False, so a created dataset is private unless
  ``--public`` is passed. We never pass it.
* ``dataset-metadata.json`` must carry ``title``, ``id`` and exactly one
  ``license``.
* ``kaggle datasets version -p DIR -m MSG`` adds a version to an existing
  dataset; ``kaggle datasets download -d HANDLE -p PATH --unzip`` retrieves
  it again for verification.

Nothing here publishes on its own: ``publish`` defaults to a dry run, and
the workflow only publishes when explicitly confirmed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

METADATA_FILE = "dataset-metadata.json"
MANIFEST_FILE = "checkpoint_manifest.json"
MANIFEST_SCHEMA = 1

Runner = Callable[..., Any]


class PublishError(RuntimeError):
    """Raised when publication or verification cannot be completed safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    checkpoint: Path,
    *,
    source_run_id: str,
    source_commit: str,
    source_job_id: str,
    source_step: int,
    compat_fingerprint: str,
    dataset_handle: str,
    model_config: Optional[Dict[str, Any]] = None,
    dataset_config: Optional[Dict[str, Any]] = None,
    optimizer_config: Optional[Dict[str, Any]] = None,
    created_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Small, complete manifest describing exactly one checkpoint."""
    if not checkpoint.is_file():
        raise PublishError(f"checkpoint not found: {checkpoint}")
    if len(str(compat_fingerprint)) != 64:
        raise PublishError("compat_fingerprint must be a 64-hex SHA-256")
    return {
        "schema": MANIFEST_SCHEMA,
        "checkpoint_filename": checkpoint.name,
        "bytes": checkpoint.stat().st_size,
        "sha256": sha256_file(checkpoint),
        "compat_fingerprint": compat_fingerprint,
        "source": {
            "workflow_run_id": source_run_id,
            "commit": source_commit,
            "job_id": source_job_id,
            "step": int(source_step),
        },
        "training": {
            "model": model_config or {},
            "dataset": dataset_config or {},
            "optimizer": optimizer_config or {},
        },
        "dataset_handle": dataset_handle,
        "created_utc": created_utc
        or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "private": True,
    }


def prepare_dataset_dir(
    dataset_dir: Path,
    checkpoint: Path,
    manifest: Dict[str, Any],
    *,
    title: str,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Path]:
    """Stage a checkpoint + manifest + private dataset metadata.

    Everything is copied, never moved: the source run's output stays intact.
    The staged copy is re-hashed so a truncated copy cannot be published.
    """
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    staged = dataset_dir / manifest["checkpoint_filename"]
    shutil.copy2(checkpoint, staged)

    digest = sha256_file(staged)
    if digest != manifest["sha256"]:
        raise PublishError(
            f"staged copy hash {digest} != source hash {manifest['sha256']}"
        )
    if expected_sha256 and digest != expected_sha256:
        raise PublishError(
            f"checkpoint sha256 {digest} != expected {expected_sha256}"
        )

    manifest_path = dataset_dir / MANIFEST_FILE
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    metadata = {
        "title": title,
        "id": manifest["dataset_handle"],
        "licenses": [{"name": "CC0-1.0"}],
        "isPrivate": True,
        "description": (
            "Private GALFOLD checkpoint for cross-session continuation. "
            f"source run {manifest['source']['workflow_run_id']}, "
            f"step {manifest['source']['step']}."
        ),
    }
    metadata_path = dataset_dir / METADATA_FILE
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return {"checkpoint": staged, "manifest": manifest_path, "metadata": metadata_path}


def publish(
    dataset_dir: Path,
    *,
    message: str,
    initialise: bool = False,
    dry_run: bool = True,
    runner: Optional[Runner] = None,
    executable: str = "kaggle",
) -> Dict[str, Any]:
    """Create or version the dataset. Dry run by default.

    ``initialise`` selects ``datasets create`` (first publication) instead of
    ``datasets version`` (subsequent publications). Both are private: no
    ``--public`` flag is ever passed.
    """
    runner = runner or subprocess.run
    dataset_dir = Path(dataset_dir)
    if not (dataset_dir / METADATA_FILE).exists():
        raise PublishError(f"{METADATA_FILE} missing in {dataset_dir}")
    if not (dataset_dir / MANIFEST_FILE).exists():
        raise PublishError(f"{MANIFEST_FILE} missing in {dataset_dir}")

    command: List[str] = [executable, "datasets", "create" if initialise else "version", "-p", str(dataset_dir)]
    if not initialise:
        command += ["-m", message]
    if dry_run:
        return {"dry_run": True, "command": command, "published": False}

    completed = runner(command, capture_output=True, text=True)
    returncode = getattr(completed, "returncode", 0)
    stdout = getattr(completed, "stdout", "") or ""
    if returncode != 0:
        raise PublishError(
            f"kaggle dataset publication failed (rc={returncode}): {stdout.strip()[:800]}"
        )
    return {"dry_run": False, "command": command, "published": True, "stdout": stdout.strip()[:800]}


def verify_published(
    dataset_dir: Path,
    *,
    workdir: Path,
    runner: Optional[Runner] = None,
    executable: str = "kaggle",
    dry_run: bool = True,
) -> Dict[str, Any]:
    """Download the published version and re-hash it.

    Publication is not trusted until the bytes come back identical; this is
    the same rule the kernel applies when it decides to restore a checkpoint.
    """
    runner = runner or subprocess.run
    manifest = json.loads((Path(dataset_dir) / MANIFEST_FILE).read_text(encoding="utf-8"))
    handle = manifest["dataset_handle"]
    command = [executable, "datasets", "download", "-d", handle, "-p", str(workdir), "--unzip", "--force"]
    if dry_run:
        return {"dry_run": True, "command": command, "verified": False}

    completed = runner(command, capture_output=True, text=True)
    if getattr(completed, "returncode", 0) != 0:
        raise PublishError(
            "kaggle dataset download failed: "
            f"{(getattr(completed, 'stdout', '') or '').strip()[:800]}"
        )
    target = Path(workdir) / manifest["checkpoint_filename"]
    if not target.exists():
        raise PublishError(f"downloaded archive did not contain {target.name}")
    digest = sha256_file(target)
    if digest != manifest["sha256"]:
        raise PublishError(
            f"published checkpoint hash {digest} != manifest {manifest['sha256']}"
        )
    return {
        "dry_run": False,
        "verified": True,
        "sha256": digest,
        "bytes": target.stat().st_size,
        "dataset_handle": handle,
    }


def check_report(
    report: Dict[str, Any],
    *,
    expected_sha256: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
    expected_step: Optional[int] = None,
) -> Dict[str, Any]:
    """Confirm a source run's report agrees with the identity we will publish.

    A report without the identity block cannot disprove a claim, so it is
    reported as unproven rather than silently trusted.
    """
    identities = report.get("identities") or {}
    fingerprint = identities.get("compatibility_fingerprint")
    provenance = identities.get("provenance") or {}
    step = (report.get("optimization") or {}).get("final_step")
    if step is None:
        step = report.get("steps_completed")
    problems: List[str] = []
    if expected_fingerprint:
        if not fingerprint:
            problems.append("report carries no compatibility fingerprint")
        elif fingerprint != expected_fingerprint:
            problems.append(
                f"report fingerprint {fingerprint} != requested {expected_fingerprint}"
            )
    if expected_step is not None and step is not None and int(step) != int(expected_step):
        problems.append(f"report step {step} != requested {expected_step}")
    if problems:
        raise PublishError("; ".join(problems))
    return {
        "fingerprint_agrees": bool(fingerprint),
        "step": step,
        "source_commit": provenance.get("commit") or report.get("commit"),
        "fingerprint": fingerprint,
    }


def _cmd_check_report(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    result = check_report(
        report,
        expected_sha256=args.expected_sha256,
        expected_fingerprint=args.fingerprint,
        expected_step=args.source_step,
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    checkpoint = Path(args.checkpoint)
    manifest = build_manifest(
        checkpoint,
        source_run_id=args.source_run_id,
        source_commit=args.source_commit,
        source_job_id=args.source_job_id,
        source_step=args.source_step,
        compat_fingerprint=args.fingerprint,
        dataset_handle=args.handle,
        model_config=_load_json(args.model_config),
        dataset_config=_load_json(args.dataset_config),
        optimizer_config=_load_json(args.optimizer_config),
    )
    paths = prepare_dataset_dir(
        Path(args.dataset_dir),
        checkpoint,
        manifest,
        title=args.title,
        expected_sha256=args.expected_sha256,
    )
    print(
        json.dumps(
            {
                "manifest": str(paths["manifest"]),
                "checkpoint_sha256": manifest["sha256"],
                "bytes": manifest["bytes"],
                "dataset_handle": args.handle,
                "private": True,
            },
            indent=2,
        )
    )
    return 0


def _cmd_publish(args: argparse.Namespace) -> int:
    result = publish(
        Path(args.dir),
        message=args.message,
        initialise=args.initialise,
        dry_run=not args.confirm,
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    result = verify_published(
        Path(args.dir), workdir=Path(args.workdir), dry_run=not args.confirm
    )
    print(json.dumps(result, indent=2))
    return 0


def _load_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prepare = sub.add_parser("prepare", help="stage a private dataset directory")
    p_prepare.add_argument("--dataset-dir", required=True)
    p_prepare.add_argument("--checkpoint", required=True)
    p_prepare.add_argument("--handle", required=True, help="owner/dataset-slug")
    p_prepare.add_argument("--title", default="GALFOLD private checkpoints")
    p_prepare.add_argument("--source-run-id", required=True)
    p_prepare.add_argument("--source-commit", required=True)
    p_prepare.add_argument("--source-job-id", required=True)
    p_prepare.add_argument("--source-step", required=True, type=int)
    p_prepare.add_argument("--fingerprint", required=True)
    p_prepare.add_argument("--expected-sha256", default=None)
    p_prepare.add_argument("--model-config", default=None)
    p_prepare.add_argument("--dataset-config", default=None)
    p_prepare.add_argument("--optimizer-config", default=None)
    p_prepare.set_defaults(func=_cmd_prepare)

    p_check = sub.add_parser("check-report", help="cross-check a source run report")
    p_check.add_argument("--report", required=True)
    p_check.add_argument("--expected-sha256", default=None)
    p_check.add_argument("--fingerprint", default=None)
    p_check.add_argument("--source-step", type=int, default=None)
    p_check.set_defaults(func=_cmd_check_report)

    p_publish = sub.add_parser("publish", help="create or version the dataset")
    p_publish.add_argument("--dir", required=True)
    p_publish.add_argument("--message", default="GALFOLD checkpoint version")
    p_publish.add_argument("--initialise", action="store_true",
                           help="use datasets create (first publication)")
    p_publish.add_argument("--confirm", action="store_true",
                           help="actually publish; without it this is a dry run")
    p_publish.set_defaults(func=_cmd_publish)

    p_verify = sub.add_parser("verify", help="download and re-hash the published version")
    p_verify.add_argument("--dir", required=True)
    p_verify.add_argument("--workdir", required=True)
    p_verify.add_argument("--confirm", action="store_true")
    p_verify.set_defaults(func=_cmd_verify)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except PublishError as exc:
        print(f"publication error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
