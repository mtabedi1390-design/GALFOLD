"""Unit tests for the Kaggle runner control tools (mocked CLI behavior).

These cover the workflow's failure-handling logic without contacting
Kaggle: status normalization across observed CLI spellings, non-zero CLI
exit handling, and the runtime-report verification that decides whether a
GitHub Actions run may be green.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "kaggle"))

from parse_kernel_status import (  # noqa: E402
    normalize_status_token,
    parse_status_output,
)
from verify_runtime_report import verify  # noqa: E402

FULL_SHA = "a" * 40
OTHER_SHA = "b" * 40


# --------------------------------------------------------------------------
# status parsing
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "token,expected",
    [
        ("KernelWorkerStatus.COMPLETE", "complete"),
        ("complete", "complete"),
        ("COMPLETE", "complete"),
        ("completed", "complete"),
        ("KernelWorkerStatus.QUEUED", "queued"),
        ("queued", "queued"),
        ("KernelWorkerStatus.RUNNING", "running"),
        ("running", "running"),
        ("KernelWorkerStatus.ERROR", "error"),
        ("error", "error"),
        ("failed", "error"),
        ("KernelWorkerStatus.CANCEL_ACKNOWLEDGED", "cancelled"),
        ("cancelled", "cancelled"),
        ("something_else", "unknown"),
    ],
)
def test_normalize_status_token(token, expected):
    assert normalize_status_token(token) == expected


def test_parse_classic_complete_line():
    out = 'someuser/kernel-x has status "KernelWorkerStatus.COMPLETE"'
    state, detail = parse_status_output(out, 0)
    assert state == "complete"
    assert detail == ""


def test_parse_lowercase_complete_variant():
    state, _ = parse_status_output('owner/kernel has status "complete"', 0)
    assert state == "complete"


def test_parse_error_line_with_failure_message():
    out = (
        'owner/kernel has status "KernelWorkerStatus.ERROR"\n'
        'Failure message: "RuntimeError: CUDA unavailable"'
    )
    state, detail = parse_status_output(out, 1)
    assert state == "error"
    assert "CUDA unavailable" in detail


def test_parse_queued_and_running():
    assert parse_status_output('k has status "KernelWorkerStatus.QUEUED"', 0)[0] \
        == "queued"
    assert parse_status_output('k has status "KernelWorkerStatus.RUNNING"', 0)[0] \
        == "running"


def test_nonzero_exit_without_recognizable_status_is_error():
    state, detail = parse_status_output("some cli noise", 1)
    assert state == "error"
    assert "exit code 1" in detail


def test_unknown_output_is_not_terminal_success():
    state, detail = parse_status_output("", 0)
    assert state == "unknown"
    assert "unrecognized" in detail


def test_keyword_fallback_without_quoted_form():
    assert parse_status_output("status: running", 0)[0] == "running"
    assert parse_status_output("status: queued, please wait", 0)[0] == "queued"


def test_cli_as_a_tool_prints_state(monkeypatch, capsys):
    import parse_kernel_status as tool

    rc = tool.main([
        "--cli-output",
        'owner/kernel has status "KernelWorkerStatus.COMPLETE"',
    ])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "complete"


# --------------------------------------------------------------------------
# runtime report verification
# --------------------------------------------------------------------------
def _good_report(**overrides):
    report = {
        "status": "passed",
        "requested_commit": FULL_SHA,
        "checked_out_commit": FULL_SHA,
        "repository_checkout": "verified",
        "source_compile": "passed",
        "cuda_available": True,
        "gpu_count": 1,
        "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_gib": 15.0}],
        "torch_version": "2.16.0",
        "torch_cuda_build": "12.8",
        "python": "3.11.9",
        "cpu_count": 4,
        "ram_gib": 30.0,
    }
    report.update(overrides)
    return report


def _write(tmp_path, name, payload):
    path = tmp_path / name
    if isinstance(payload, (dict, list)):
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        path.write_text(str(payload), encoding="utf-8")
    return path


def test_verify_happy_path(tmp_path):
    report = _write(tmp_path, "runtime_report.json", _good_report())
    manifest = _write(tmp_path, "run_manifest.json",
                      {"commit": FULL_SHA, "mode": "runtime_smoke"})
    result = verify(report, manifest_path=manifest,
                    failure_path=tmp_path / "failure.txt",
                    expected_commit=FULL_SHA,
                    require_gpu=True, require_compile=True)
    assert result["passed"], result["reasons"]


def test_verify_missing_report(tmp_path):
    result = verify(tmp_path / "absent.json")
    assert not result["passed"]
    assert any("missing runtime report" in r for r in result["reasons"])


def test_verify_fails_when_status_not_passed(tmp_path):
    report = _write(tmp_path, "runtime_report.json", _good_report(status="failed"))
    result = verify(report, require_gpu=False, require_compile=False)
    assert not result["passed"]
    assert any("status" in r for r in result["reasons"])


def test_verify_fails_on_commit_mismatch(tmp_path):
    report = _write(tmp_path, "runtime_report.json",
                    _good_report(checked_out_commit=OTHER_SHA))
    result = verify(report, expected_commit=FULL_SHA,
                    require_gpu=False, require_compile=False)
    assert not result["passed"]
    assert any("checkout mismatch" in r for r in result["reasons"])
    assert any("expected" in r for r in result["reasons"])


def test_verify_fails_when_failure_txt_present(tmp_path):
    report = _write(tmp_path, "runtime_report.json", _good_report())
    _write(tmp_path, "failure.txt", "RuntimeError: boom")
    result = verify(report, failure_path=tmp_path / "failure.txt",
                    require_gpu=False, require_compile=False)
    assert not result["passed"]
    assert any("failure.txt present" in r for r in result["reasons"])


def test_verify_fails_without_cuda_when_gpu_required(tmp_path):
    report = _write(tmp_path, "runtime_report.json",
                    _good_report(cuda_available=False, gpu_count=0, gpus=[]))
    result = verify(report, require_gpu=True, require_compile=False)
    assert not result["passed"]
    assert any("cuda_available" in r for r in result["reasons"])


def test_verify_fails_when_manifest_commit_differs(tmp_path):
    report = _write(tmp_path, "runtime_report.json", _good_report())
    manifest = _write(tmp_path, "run_manifest.json", {"commit": OTHER_SHA})
    result = verify(report, manifest_path=manifest,
                    require_gpu=False, require_compile=False)
    assert not result["passed"]
    assert any("manifest commit" in r for r in result["reasons"])


def test_verify_fails_when_compile_not_passed(tmp_path):
    report = _write(tmp_path, "runtime_report.json",
                    _good_report(source_compile="not_requested"))
    result = verify(report, require_gpu=False, require_compile=True)
    assert not result["passed"]
    assert any("source_compile" in r for r in result["reasons"])


def test_verify_fails_when_torch_version_missing(tmp_path):
    report = _write(tmp_path, "runtime_report.json", _good_report(torch_version=None))
    result = verify(report, require_gpu=False, require_compile=False)
    assert not result["passed"]
    assert any("torch_version" in r for r in result["reasons"])


def test_verify_cli_exit_codes(tmp_path, capsys):
    import verify_runtime_report as tool

    good = _write(tmp_path, "runtime_report.json", _good_report())
    assert tool.main(["--report", str(good)]) == 0
    bad = _write(tmp_path, "bad_report.json", _good_report(status="failed"))
    assert tool.main(["--report", str(bad)]) == 1


# ---------------------------------------------------------------------------
# summarize_kernel_backup: structural summary without content exposure
# ---------------------------------------------------------------------------

def _write_backup(root: Path, *, ipynb: bool = False) -> Path:
    backup = root / "backup"
    backup.mkdir()
    (backup / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": "someone/kernel-x",
                "title": "My kernel",
                "kernel_type": "notebook",
                "language": "python",
                "is_private": True,
                "code_file": "kernel.ipynb" if ipynb else "kernel.py",
                "dataset_sources": [],
            }
        ),
        encoding="utf-8",
    )
    if ipynb:
        (backup / "kernel.ipynb").write_text(
            json.dumps(
                {
                    "cells": [
                        {"cell_type": "code", "source": ["SECRET_ONE = 1"]},
                        {"cell_type": "markdown", "source": ["SECRET_NOTE"]},
                        {"cell_type": "code", "source": ["SECRET_TWO = 2"]},
                    ]
                }
            ),
            encoding="utf-8",
        )
    else:
        (backup / "kernel.py").write_text(
            "SECRET_LINE = 1\nSECRET_LINE2 = 2\n", encoding="utf-8"
        )
    return backup


def test_summarize_script_kernel(tmp_path, capsys):
    from scripts.kaggle.summarize_kernel_backup import main

    backup = _write_backup(tmp_path, ipynb=False)
    out = tmp_path / "summary.json"
    rc = main(["--dir", str(backup), "--out", str(out)])
    assert rc == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["kernel_type"] == "notebook"
    assert summary["is_private"] is True
    assert summary["structure"]["code_file"] == "kernel.py"
    assert summary["structure"]["code_lines"] == 2
    # Structural only: source content must never appear in summary or stdout.
    printed = capsys.readouterr().out
    assert "SECRET_LINE" not in printed
    assert "SECRET_LINE" not in json.dumps(summary)
    hashes = {f["sha256"] for f in summary["backup_directory_files"]}
    assert len(hashes) == 2  # metadata + code file, each hashed


def test_summarize_script_notebook_cells(tmp_path):
    from scripts.kaggle.summarize_kernel_backup import main

    backup = _write_backup(tmp_path, ipynb=True)
    out = tmp_path / "summary.json"
    assert main(["--dir", str(backup), "--out", str(out)]) == 0
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["structure"]["notebook_cells"] == 3
    assert summary["structure"]["notebook_code_cells"] == 2
    assert "SECRET_ONE" not in json.dumps(summary)


def test_summarize_script_empty_dir_fails(tmp_path):
    from scripts.kaggle.summarize_kernel_backup import main

    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--dir", str(empty)]) == 1


def test_build_payload_mode_override(tmp_path, monkeypatch):
    import pytest

    from scripts.kaggle.build_payload import main

    monkeypatch.setenv("KAGGLE_KERNEL_ID", "someone/galfold-kernel")
    template = tmp_path / "template.py"
    template.write_text(
        "import json\nfrom typing import Any\n"
        "RUN_CONFIG: dict[str, Any] = {}\n"
        f"# commit {'a' * 40}\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"mode": "runtime_smoke"}), encoding="utf-8"
    )
    out = tmp_path / "out"
    rc = main(["--config", str(config), "--template", str(template),
               "--output", str(out), "--commit", "a" * 40,
               "--mode", "gpu_smoke"])
    assert rc == 0
    rendered = (out / "galfold_remote_runner.py").read_text(encoding="utf-8")
    assert "gpu_smoke" in rendered  # mode override baked into RUN_CONFIG
    metadata = json.loads((out / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == "someone/galfold-kernel"
    # invalid override rejected (SystemExit)
    with pytest.raises(SystemExit):
        main(["--config", str(config), "--template", str(template),
              "--output", str(out), "--commit", "a" * 40,
              "--mode", "not-a-mode"])
