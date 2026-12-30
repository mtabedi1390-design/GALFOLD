"""Annotation channel of the Kaggle control-plane helpers.

The Actions job log requires sign-in, so the helpers the deployed workflows run
also surface evidence as GitHub annotations on stderr: the verifier emits the
measured facts of a verified remote run, and the pre-push summariser reports the
kernel version the push is about to replace (status, log tail, failure.txt).
stdout stays each tool's machine-readable JSON contract.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def _write_backup(root: Path) -> Path:
    backup = root / "backup"
    backup.mkdir()
    (backup / "kernel-metadata.json").write_text(json.dumps({
        "id": "someone/kernel-x", "title": "My kernel", "kernel_type": "script", "language": "python",
        "is_private": True, "code_file": "kernel.py", "dataset_sources": []}), encoding="utf-8")
    (backup / "kernel.py").write_text("SECRET_LINE = 1\n", encoding="utf-8")
    return backup


def test_verify_emits_evidence_annotations_on_stderr_only(tmp_path, capsys):
    from scripts.kaggle.verify_runtime_report import main
    report = tmp_path / "runtime_report.json"
    report.write_text(json.dumps({
        "status": "passed", "requested_commit": "c" * 40, "checked_out_commit": "c" * 40,
        "repository_checkout": "verified", "cuda_available": True, "gpu_count": 1,
        "gpus": [{"name": "Tesla T4", "total_memory_gib": 14.56}], "torch_version": "2.x",
        "ram_gib": 31.35, "cpu_count": 4,
        "geolift_train": {"data_tier": "tng50_raw_cutout", "steps": 3, "grad_finite_steps": 3,
                          "grad_nonfinite_skipped": 0, "epochs_done": 2, "stopped": "epochs",
                          "budget_calibration": {"steps_per_epoch": 1, "step_wall_s_median": 2.5},
                          "splits": {"train": {"n": 6, "leak": {"overlap": 0}}},
                          "direct_tng_acquisition": {"requested": 8, "acquired": 8, "failed": 0,
                                                    "genuine_star_filter": "GFM_StellarFormationTime>0"},
                          "checkpoint_verification": {"best": {"loads_strictly": True, "step": 3}}}}), encoding="utf-8")
    assert main(["--report", str(report), "--require-gpu", "--expected-commit", "c" * 40]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["passed"] is True  # stdout is still pure JSON
    assert "::notice title=Remote verification::" in err
    assert "::notice title=Real-data acquisition::" in err and '"acquired": 8' in err
    assert "::notice title=Training facts::" in err and '"steps_per_epoch": 1' in err
    assert "::notice title=Checkpoints::" in err and '"loads_strictly": true' in err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
    assert main(["--report", str(bad), "--require-gpu"]) == 1
    assert "::notice title=Remote verification::FAILED:" in capsys.readouterr().err


def _fake_kaggle(tmp_path: Path) -> Path:
    """Stand-in CLI: a status line, a log, and an output download writing two files."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "kaggle").write_text(
        "#!/usr/bin/env python3\n"
        "import sys, pathlib\n"
        "a = sys.argv[1:]\n"
        "if a[1] == 'status':\n"
        "    print('someone/kernel has status \"KernelWorkerStatus.ERROR\"')\n"
        "elif a[1] == 'logs':\n"
        "    print('line1\\nGALFOLD_KAGGLE_FAILED=RuntimeError: boom')\n"
        "elif a[1] == 'output':\n"
        "    p = pathlib.Path(a[a.index('--path') + 1]); p.mkdir(parents=True, exist_ok=True)\n"
        "    (p / 'failure.txt').write_text('RuntimeError: boom\\ntraceback')\n"
        "    (p / 'runtime_report.json').write_text('{\"status\": \"failed\", \"failure\": \"RuntimeError: boom\"}')\n",
        encoding="utf-8")
    (bin_dir / "kaggle").chmod(0o755)
    return bin_dir


def test_summarize_reports_the_replaced_run_as_annotations(tmp_path, monkeypatch, capsys):
    from scripts.kaggle.summarize_kernel_backup import main
    backup = _write_backup(tmp_path)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-token")
    monkeypatch.setenv("PATH", str(_fake_kaggle(tmp_path)) + ":" + os.environ["PATH"])
    out = tmp_path / "summary.json"
    assert main(["--dir", str(backup), "--out", str(out)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["kernel_id"] == "someone/kernel-x"  # stdout: structural JSON only
    assert "::notice title=Replaced kernel: status::" in captured.err
    assert "::notice title=Replaced kernel: log tail::" in captured.err and "GALFOLD_KAGGLE_FAILED=RuntimeError: boom" in captured.err
    assert "::notice title=Replaced kernel: failure.txt::RuntimeError: boom" in captured.err
    assert "::notice title=Replaced kernel: report::" in captured.err and '"status": "failed"' in captured.err
    assert "fake-token" not in captured.err and "SECRET_LINE" not in captured.err
    monkeypatch.delenv("KAGGLE_API_TOKEN")  # off the control plane nothing is queried
    capsys.readouterr()
    assert main(["--dir", str(backup)]) == 0
    assert "Replaced kernel" not in capsys.readouterr().err
