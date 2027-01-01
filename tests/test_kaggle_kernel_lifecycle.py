"""Kaggle kernel lifecycle: upload without running, then collect a manual editor run.

The notebook secret is only served to sessions started from the authenticated Kaggle
editor, so the control plane must never execute the kernel. These tests pin that
the payload is built for one exact commit and verified before upload, that the
upload is a Quick Save (``--no-run``) with no status/output/log call, that the
submission is recorded, and that status and collection refuse the outputs of any
run that predates the submission or checked out another commit.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from scripts.kaggle import kernel_lifecycle as lifecycle

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = str(REPO / "infra" / "kaggle" / "remote_runner.py")
KERNEL = "someone/galfold-geolift-hvae-pr-v2"
COMMIT = "5" * 40
OTHER_COMMIT = "7" * 40
SUBMITTED = "2027-01-02T10:00:00Z"


def _at(seconds: int) -> str:
    from datetime import datetime, timedelta, timezone
    base = datetime(2027, 1, 2, 10, 0, 0, tzinfo=timezone.utc)
    return (base + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


class FakeKaggle:
    """Stand-in for `kaggle` and `gh`: records every command and materialises scripted outputs."""

    def __init__(self, status="running", files=None, logs="log line\n", push="Kernel version 12 successfully "
                 "saved without running.  See https://www.kaggle.com/code/someone/galfold-geolift-hvae-pr-v2\n",
                 push_rc=0, artifacts=None):
        self.status = status
        self.files = {name: (data if isinstance(data, bytes) else json.dumps(data).encode()) for name, data in (files or {}).items()}
        self.logs = logs
        self.push_text, self.push_rc = push, push_rc
        self.artifacts = artifacts
        self.calls: list[list[str]] = []

    def __call__(self, cmd, timeout):
        self.calls.append(list(cmd))
        if cmd[0] == "gh" and cmd[1] == "api":
            # what `gh api --jq` prints: the filtered list, newest first
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.artifacts or []), "")
        if cmd[0] == "gh" and cmd[1] == "run":
            target = Path(cmd[cmd.index("-D") + 1])
            target.mkdir(parents=True, exist_ok=True)
            (target / "submission.json").write_text(json.dumps({"commit": COMMIT, "submitted_utc": SUBMITTED,
                                                                 "submitted_version": 12}))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        assert cmd[0] == "kaggle", cmd
        sub = cmd[2] if cmd[1] == "kernels" else None
        if sub == "push":
            return subprocess.CompletedProcess(cmd, self.push_rc, self.push_text, "")
        if sub == "status":
            return subprocess.CompletedProcess(cmd, 0, f'{KERNEL} has status "KernelWorkerStatus.{self.status.upper()}"\n', "")
        if sub == "logs":
            return subprocess.CompletedProcess(cmd, 0, self.logs, "")
        if sub == "output":
            out = Path(cmd[cmd.index("--path") + 1])
            pattern = cmd[cmd.index("--file-pattern") + 1]
            for name, blob in self.files.items():  # scenarios may swap a file for a dict after construction
                if re.search(pattern, name):
                    (out / name).write_bytes(blob if isinstance(blob, bytes) else json.dumps(blob).encode())
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(cmd)


def _report(status="passed", started=600, commit=COMMIT, **extra) -> dict:
    report = {"status": status, "timestamp_utc": _at(started), "requested_commit": commit,
              "checked_out_commit": commit, "repository_checkout": "verified", "source_compile": "not_requested",
              "cuda_available": True, "gpu_count": 1, "gpus": [{"index": 0, "name": "Tesla T4", "total_memory_gib": 14.56}],
              "torch_version": "2.6.0+cu124", "kaggle_kernel_run_type": "Batch",
              "kaggle_notebook_secret_TNG_API_KEY": "present"}
    report.update(extra)
    return report


def _training_evidence(n: int = 8) -> dict:
    """The real-data evidence of a complete run (the shape verify_real_data_evidence accepts)."""
    n_train, n_val = round(0.8 * n), round(0.1 * n)
    splits = {"train": n_train, "validation": n_val, "test": n - n_train - n_val}
    return {
        "data_tier": "tng50_raw_cutout", "steps": 6, "grad_finite_steps": 6, "grad_nonfinite_skipped": 0,
        "epochs_requested": 2, "epochs_done": 2, "params": 3329721, "params_per_module": {"encoder": 2588784},
        "gpu": "Tesla T4", "loss_curves": {"final_train_loss": 12.5, "final_val_tv": 0.7},
        "budget_calibration": {"steps_per_epoch": 6, "epochs_effective": 2},
        "checkpoint_verification": {"best": {"loads_strictly": True, "step": 6}},
        "eval_n_galaxies": splits["test"],
        "splits": {k: {"n": v, "leak": {"overlap": 0}} for k, v in splits.items()},
        "direct_tng_acquisition": {"requested": n, "acquired": n, "failed": 0, "validation_passed": True,
                                   "genuine_star_filter": "GFM_StellarFormationTime>0",
                                   "content_declaration": {"content_class": "intrinsic_stellar_particle_catalogs"}},
        "pretrain_validation": {"cohort_manifest_validation": {"sha256_verified": n, "dataset_validation_passed": True}},
    }


def _config(tmp_path: Path, **extra) -> Path:
    cfg = tmp_path / "train.json"
    cfg.write_text(json.dumps({"mode": "geolift_train", "direct_tng_acquisition": True, "cohort_size": 8,
                               "expect_data_tier": "tng50_raw_cutout", "acquire_max_new": 3,
                               "acquisition_part_index": 2, **extra}))
    return cfg


def _prepare(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    monkeypatch.setenv("KAGGLE_KERNEL_ID", KERNEL)
    payload, manifest = tmp_path / "payload", tmp_path / "payload_manifest.json"
    rc = lifecycle.main(["prepare", "--config", str(_config(tmp_path)), "--template", TEMPLATE,
                         "--output", str(payload), "--record", str(manifest), "--commit", COMMIT])
    assert rc == 0
    return payload, manifest


# ---- payload ---------------------------------------------------------------------------
def test_prepare_builds_the_payload_for_the_exact_commit_and_records_every_hash(tmp_path, monkeypatch, capsys):
    payload, manifest = _prepare(tmp_path, monkeypatch)
    recorded = json.loads(manifest.read_text())
    assert recorded["commit"] == COMMIT and recorded["kernel"] == KERNEL
    assert set(recorded["payload_sha256"]) == {"galfold_remote_runner.py", "kernel-metadata.json"}
    for name, digest in recorded["payload_sha256"].items():
        assert hashlib.sha256((payload / name).read_bytes()).hexdigest() == digest
    run_config = lifecycle.rendered_run_config(payload)
    assert run_config["commit"] == COMMIT and run_config["mode"] == "geolift_train"
    # the multi-session controls documented for the runner reach the kernel
    assert run_config["acquire_max_new"] == 3 and run_config["acquisition_part_index"] == 2
    assert json.loads((payload / "kernel-metadata.json").read_text())["id"] == KERNEL
    out = json.loads(capsys.readouterr().out)
    assert out["commit"] == COMMIT and out["files"] == recorded["payload_sha256"]


def test_payload_verification_rejects_any_change_after_preparation(tmp_path, monkeypatch):
    payload, manifest = _prepare(tmp_path, monkeypatch)
    assert lifecycle.verify_payload(payload, manifest, COMMIT, KERNEL)["passed"]
    runner = payload / "galfold_remote_runner.py"
    runner.write_text(runner.read_text().replace("TNG_API_KEY", "TNG_API_KEY "), encoding="utf-8")
    tampered = lifecycle.verify_payload(payload, manifest, COMMIT, KERNEL)
    assert not tampered["passed"] and any("differ from the manifest" in p for p in tampered["problems"])
    assert not lifecycle.verify_payload(payload, manifest, OTHER_COMMIT, KERNEL)["passed"]


def test_prepare_requires_a_full_commit_and_the_kernel_handle(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_ID", KERNEL)
    monkeypatch.chdir(tmp_path)
    rc = lifecycle.main(["prepare", "--config", str(_config(tmp_path)), "--template", TEMPLATE,
                         "--output", str(tmp_path / "p"), "--record", str(tmp_path / "m.json"), "--commit", "abc123"])
    assert rc == 4 and not (tmp_path / "p").exists()


# ---- submission ------------------------------------------------------------------------
def test_submit_is_a_quick_save_and_never_executes_or_polls(tmp_path, monkeypatch, capsys):
    payload, manifest = _prepare(tmp_path, monkeypatch)
    fake = FakeKaggle()
    monkeypatch.setattr(lifecycle, "_run", fake)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-token-never-logged")
    record = tmp_path / "submission.json"
    rc = lifecycle.main(["submit", "--payload", str(payload), "--manifest", str(manifest), "--record", str(record),
                         "--kernel", KERNEL, "--accelerator", "NvidiaTeslaT4", "--timeout", "3600"])
    assert rc == 0
    assert fake.calls == [["kaggle", "kernels", "push", "--path", str(payload), "--accelerator", "NvidiaTeslaT4",
                           "--timeout", "3600", "--no-run"]]
    for forbidden in ("status", "output", "logs"):
        assert forbidden not in fake.calls[0]
    saved = json.loads(record.read_text())
    assert saved["submitted_version"] == 12 and saved["commit"] == COMMIT and saved["submitted_utc"]
    assert saved["url"].startswith("https://www.kaggle.com/code/") and saved["payload_sha256"]
    printed = capsys.readouterr()
    assert "fake-token-never-logged" not in printed.out + printed.err
    assert "::notice title=Kernel version saved without running::version=12" in printed.err


def test_submit_refuses_a_payload_that_changed_after_preparation(tmp_path, monkeypatch):
    payload, manifest = _prepare(tmp_path, monkeypatch)
    (payload / "kernel-metadata.json").write_text("{}", encoding="utf-8")
    fake = FakeKaggle()
    monkeypatch.setattr(lifecycle, "_run", fake)
    rc = lifecycle.main(["submit", "--payload", str(payload), "--manifest", str(manifest),
                         "--record", str(tmp_path / "s.json"), "--kernel", KERNEL])
    assert rc == 4 and fake.calls == []


@pytest.mark.parametrize("push_text,rc,fragment", [
    ("Kernel version 13 successfully pushed.  Please check progress at https://www.kaggle.com/x\n", 0, "may have been executed"),
    ("Kernel push error: bad metadata\n", 1, "exit 1"),
    ("something unexpected\n", 0, "did not report a saved version"),
])
def test_submit_fails_closed_unless_the_cli_confirms_a_quick_save(tmp_path, monkeypatch, push_text, rc, fragment):
    payload, manifest = _prepare(tmp_path, monkeypatch)
    fake = FakeKaggle(push=push_text, push_rc=rc)
    monkeypatch.setattr(lifecycle, "_run", fake)
    assert lifecycle.main(["submit", "--payload", str(payload), "--manifest", str(manifest),
                           "--record", str(tmp_path / "s.json"), "--kernel", KERNEL]) == 4
    saved = json.loads((tmp_path / "s.json").read_text())
    assert saved["push_returncode"] == rc  # the failed attempt is recorded too


# ---- stale-run detection ---------------------------------------------------------------
def test_freshness_requires_the_submitted_commit_and_a_start_after_the_submission():
    fresh = lifecycle.run_freshness(_report(started=600), COMMIT, SUBMITTED)
    assert fresh["fresh"] and fresh["started_after_submission"] is True
    stale = lifecycle.run_freshness(_report(started=-600), COMMIT, SUBMITTED)
    assert not stale["fresh"] and any("stale outputs" in r for r in stale["reasons"])
    other = lifecycle.run_freshness(_report(started=600, commit=OTHER_COMMIT), COMMIT, SUBMITTED)
    assert not other["fresh"] and any("pinned" in r for r in other["reasons"])
    # within the clock-skew tolerance a run still counts as newer than the upload
    assert lifecycle.run_freshness(_report(started=-60), COMMIT, SUBMITTED)["fresh"]
    # without a submission time nothing can be accepted
    assert not lifecycle.run_freshness(_report(started=600), COMMIT, None)["fresh"]


def test_status_waits_for_a_run_newer_than_the_submission(monkeypatch, capsys):
    fake = FakeKaggle(status="error", files={"runtime_report.json": _report(status="failed", started=-3600)})
    monkeypatch.setattr(lifecycle, "_run", fake)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda s: None)
    missing_record = "/nonexistent/submission.json"  # no record: the explicit pin is used
    rc = lifecycle.main(["status", "--kernel", KERNEL, "--record", missing_record,
                         "--expected-commit", COMMIT, "--submitted-after", SUBMITTED])
    assert rc == 3  # the old failed run is stale: no manual execution yet
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["manual_run_detected"] is False and verdict["state"] == "error"
    # the manual run completes: detected on the first poll
    fake.status, fake.files["runtime_report.json"] = "complete", _report(started=600)
    rc = lifecycle.main(["status", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED])
    assert rc == 0 and json.loads(capsys.readouterr().out)["manual_run_detected"] is True
    # a fresh run that failed is reported as such, not as "not run"
    fake.status, fake.files["runtime_report.json"] = "error", _report(status="failed", started=600)
    assert lifecycle.main(["status", "--kernel", KERNEL, "--expected-commit", COMMIT,
                           "--submitted-after", SUBMITTED]) == 1
    assert [c[2] for c in fake.calls] == ["status", "output"] * 3  # one status + one light download per look


def test_status_can_wait_across_polls(monkeypatch, capsys):
    fake = FakeKaggle(status="running", files={})
    monkeypatch.setattr(lifecycle, "_run", fake)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda s: None)
    rc = lifecycle.main(["status", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
                         "--wait", "--poll-max", "3", "--interval", "0"])
    assert rc == 3 and len([c for c in fake.calls if c[2] == "status"]) == 3
    assert "manual_run_detected=False" in capsys.readouterr().out


# ---- collection ------------------------------------------------------------------------
def test_collect_reports_nothing_to_collect_before_the_manual_run(tmp_path, monkeypatch, capsys):
    fake = FakeKaggle(status="error", files={"runtime_report.json": _report(status="failed", started=-3600),
                                             "failure.txt": "RuntimeError: Required Kaggle Notebook Secret 'TNG_API_KEY' is unavailable"})
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    rc = lifecycle.main(["collect", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
                         "--out", str(out), "--cohort-size", "8"])
    assert rc == 3
    verdict = json.loads((out / "collection.json").read_text())
    assert verdict["verdict"] == "not_run" and verdict["state"] == "error"
    assert any("stale outputs" in r for r in verdict["freshness"]["reasons"])
    assert (out / "previous_run.log").read_text() == "log line\n"
    assert not (out / "runtime_report.json").exists()  # stale outputs are never collected as evidence
    assert "::error::No execution since the submission" in capsys.readouterr().err


def test_collect_explains_a_failed_manual_run_with_its_own_diagnostics(tmp_path, monkeypatch, capsys):
    files = {"runtime_report.json": _report(status="failed", started=600, failure="RuntimeError: acquisition failed (exit 2)"),
             "run_manifest.json": {"commit": COMMIT, "mode": "geolift_train"},
             "failure.txt": "RuntimeError: Direct TNG acquisition failed with exit code 2"}
    fake = FakeKaggle(status="error", files=files, logs="stderr: HTTP 401\n")
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    rc = lifecycle.main(["collect", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
                         "--out", str(out)])
    assert rc == 1
    verdict = json.loads((out / "collection.json").read_text())
    assert verdict["verdict"] == "failed" and "exit code 2" in verdict["failure"]
    assert verdict["notebook_secret"] == "present"  # presence only; the value never exists on this side
    assert (out / "kernel_logs.txt").read_text() == "stderr: HTTP 401\n"
    assert json.loads((out / "runtime_report.json").read_text())["status"] == "failed"
    assert "::error::The manual run ended in state error" in capsys.readouterr().err


def test_collect_verifies_a_complete_manual_run(tmp_path, monkeypatch, capsys):
    report = _report(started=600, geolift_train=_training_evidence(8))
    fake = FakeKaggle(status="complete", files={"runtime_report.json": report,
                                                "run_manifest.json": {"commit": COMMIT, "mode": "geolift_train"},
                                                "geolift_summary.json": {"steps": 6},
                                                "12345.hdf5": b"stars", "geolift_checkpoint_last.pt": b"weights"})
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    rc = lifecycle.main(["collect", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
                         "--out", str(out), "--cohort-size", "8"])
    assert rc == 0
    verdict = json.loads((out / "collection.json").read_text())
    assert verdict["verdict"] == "verified" and verdict["problems"] == []
    assert "runtime_report.json" in verdict["files"] and "geolift_summary.json" in verdict["files"]
    assert "geolift_checkpoint_last.pt" not in verdict["files"] and "12345.hdf5" not in verdict["files"]  # light by default
    assert not (out / "geolift_checkpoint_last.pt").exists()
    printed = capsys.readouterr()
    assert "::notice title=Manual run verified::" in printed.err
    assert "::notice title=Real-data acquisition::" in printed.err  # the evidence annotations of the run


def test_collect_rejects_a_complete_run_with_insufficient_evidence(tmp_path, monkeypatch, capsys):
    evidence = _training_evidence(8)
    evidence["steps"] = 2  # fewer than one full epoch of 6 steps
    report = _report(started=600, geolift_train=evidence)
    fake = FakeKaggle(status="complete", files={"runtime_report.json": report,
                                                "run_manifest.json": {"commit": COMMIT, "mode": "geolift_train"}})
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    rc = lifecycle.main(["collect", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
                         "--out", str(out), "--cohort-size", "8"])
    assert rc == 2
    verdict = json.loads((out / "collection.json").read_text())
    assert verdict["verdict"] == "rejected" and any("full epoch" in p for p in verdict["problems"])
    assert "::error::Evidence rejected" in capsys.readouterr().err


def test_collect_checks_checkpoint_integrity_when_heavy_files_are_requested(tmp_path, monkeypatch):
    blob = b"weights-and-optimizer-state"
    report = _report(started=600, geolift_train={**_training_evidence(8), "checkpoint_last_sha256": "0" * 64})
    fake = FakeKaggle(status="complete", files={"runtime_report.json": report,
                                                "run_manifest.json": {"commit": COMMIT, "mode": "geolift_train"},
                                                "geolift_checkpoint_last.pt": blob})
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    args = ["collect", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
            "--out", str(out), "--cohort-size", "8", "--heavy"]
    rc = lifecycle.main(args)
    verdict = json.loads((out / "collection.json").read_text())
    assert rc == 2 and (out / "geolift_checkpoint_last.pt").read_bytes() == blob
    assert any("SHA-256" in p for p in verdict["problems"])
    report["geolift_train"]["checkpoint_last_sha256"] = hashlib.sha256(blob).hexdigest()
    fake.files["runtime_report.json"] = report
    assert lifecycle.main(args) == 0


def test_collect_refuses_outputs_of_another_commit_even_when_they_are_new(tmp_path, monkeypatch):
    report = _report(started=600, commit=OTHER_COMMIT, geolift_train=_training_evidence(8))
    fake = FakeKaggle(status="complete", files={"runtime_report.json": report,
                                                "run_manifest.json": {"commit": OTHER_COMMIT, "mode": "geolift_train"}})
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    rc = lifecycle.main(["collect", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
                         "--out", str(out), "--cohort-size", "8"])
    assert rc == 3  # not the submitted payload: nothing was run for this submission


# ---- submission record across workflow runs -------------------------------------------
def test_fetch_submission_downloads_the_newest_unexpired_record(tmp_path, monkeypatch):
    artifacts = [{"id": 11, "run_id": 900, "expired": True, "head_sha": OTHER_COMMIT},
                 {"id": 12, "run_id": 901, "expired": False, "head_sha": COMMIT}]
    fake = FakeKaggle(artifacts=artifacts)
    monkeypatch.setattr(lifecycle, "_run", fake)
    assert lifecycle.main(["fetch-submission", "--out", str(tmp_path), "--repository", "someone/GALFOLD"]) == 0
    listing, download = fake.calls
    assert "actions/artifacts?name=galfold-kernel-submission" in listing[2]
    assert download[:5] == ["gh", "run", "download", "901", "-n"] and download[5] == "galfold-kernel-submission"
    pin = lifecycle.load_pin(tmp_path / "12" / "submission.json", None, None)
    assert pin["commit"] == COMMIT and pin["submitted_utc"] == SUBMITTED and pin["submitted_version"] == 12
    # explicit arguments win over the record; a missing record leaves the pin empty
    assert lifecycle.load_pin(tmp_path / "12" / "submission.json", OTHER_COMMIT, None)["commit"] == OTHER_COMMIT
    empty = lifecycle.load_pin(Path("/nonexistent/submission.json"), None, None)
    assert empty["commit"] is None and empty["submitted_utc"] is None


def test_fetch_submission_reports_a_missing_record(tmp_path, monkeypatch):
    fake = FakeKaggle(artifacts=[])
    monkeypatch.setattr(lifecycle, "_run", fake)
    assert lifecycle.main(["fetch-submission", "--out", str(tmp_path), "--repository", "someone/GALFOLD"]) == 4
    assert lifecycle.main(["fetch-submission", "--out", str(tmp_path)]) == 4  # no repository given


def test_unknown_operation_is_a_usage_error(capsys):
    assert lifecycle.main(["launch"]) == 4 and "usage:" in capsys.readouterr().err


# ---- operations requested by a push ---------------------------------------------------
CARRIER = "infra/tng/requests/cohort-200.json"


def _event(**changes) -> dict:
    """A push event payload: `added`, `modified` and `removed` file lists of its commits."""
    return {"commits": [{kind: list(paths) for kind, paths in changes.items()}]}


def _command(tmp_path: Path, name: str, **options) -> str:
    for folder in ("lifecycle", "requests"):
        (tmp_path / "infra" / "tng" / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / CARRIER).write_text("{}", encoding="utf-8")
    (tmp_path / "infra" / "tng" / "lifecycle" / f"{name}.json").write_text(json.dumps(options), encoding="utf-8")
    return f"infra/tng/lifecycle/{name}.json"


def test_a_pushed_request_is_uploaded_and_a_command_file_names_the_operation(tmp_path):
    plan = lifecycle.push_plan(_event(modified=[CARRIER]), tmp_path)
    assert (plan["operation"], plan["upload"], plan["command_file"]) == ("submit", True, None)
    assert plan["request_file"] == CARRIER and plan["options"] == {} and plan["problems"] == []
    command = _command(tmp_path, "collect", seq=3, wait=True, heavy=False, min_epochs=2)
    plan = lifecycle.push_plan(_event(added=[command]), tmp_path)
    assert (plan["operation"], plan["upload"], plan["command_file"]) == ("collect", False, command)
    assert plan["options"] == {"wait": True, "heavy": False, "min_epochs": 2}
    # a request and one command in the same push: the upload first, then the command
    plan = lifecycle.push_plan(_event(added=[command], modified=[CARRIER]), tmp_path)
    assert plan["upload"] and plan["operation"] == "collect" and plan["request_file"] == CARRIER
    # submit.json uploads the request it names
    command = _command(tmp_path, "submit", seq=2, request_file=CARRIER)
    plan = lifecycle.push_plan(_event(modified=[command]), tmp_path)
    assert (plan["operation"], plan["upload"], plan["request_file"]) == ("submit", True, CARRIER)


def test_push_plan_fails_closed_on_anything_ambiguous(tmp_path):
    command = _command(tmp_path, "submit", request_file=CARRIER)
    plan = lifecycle.push_plan(_event(added=[command], modified=[CARRIER]), tmp_path)
    assert plan["upload"] and any("not both" in p for p in plan["problems"])
    _command(tmp_path, "status", seq=1)
    plan = lifecycle.push_plan(_event(added=[command, "infra/tng/lifecycle/status.json"]), tmp_path)
    assert any("one command per push" in p for p in plan["problems"])
    plan = lifecycle.push_plan(_event(added=["infra/tng/lifecycle/run.json"]), tmp_path)
    assert plan["operation"] == "none" and any("not a lifecycle command" in p for p in plan["problems"])
    command = _command(tmp_path, "collect", wiat=True)
    plan = lifecycle.push_plan(_event(modified=[command]), tmp_path)
    assert plan["operation"] == "collect" and any("unknown command keys" in p for p in plan["problems"])
    for bad in ({"wait": "yes"}, {"min_epochs": 0}, {"expected_commit": "abc123"}, {"submitted_after": "yesterday"},
                {"request_file": "infra/kaggle/geolift_train_probe.json"}, {"request_file": "infra/tng/requests/none.json"}):
        _command(tmp_path, "collect", **bad)
        plan = lifecycle.push_plan(_event(modified=[command]), tmp_path)
        assert len(plan["problems"]) == 1, (bad, plan["problems"])


def test_push_plan_ignores_deletions_and_non_json_files(tmp_path):
    (tmp_path / "infra" / "tng" / "lifecycle").mkdir(parents=True)
    event = _event(removed=["infra/tng/requests/cohort-200.json", "infra/tng/lifecycle/collect.json"],
                   added=["infra/tng/lifecycle/README.md"])
    plan = lifecycle.push_plan(event, tmp_path)
    assert (plan["operation"], plan["upload"], plan["problems"]) == ("none", False, [])
    assert plan["ignored"] == ["infra/tng/lifecycle/README.md"]


def test_push_plan_cli_writes_the_run_variables(tmp_path, monkeypatch, capsys):
    command = _command(tmp_path, "collect", seq=2, wait=True, request_file=CARRIER)
    event = tmp_path / "event.json"
    event.write_text(json.dumps(_event(modified=[command])), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert lifecycle.main(["push-plan", "--event", str(event)]) == 0
    printed = capsys.readouterr()
    env = dict(line.split("=", 1) for line in printed.out.splitlines())
    assert env["OPERATION"] == "collect" and env["UPLOAD"] == "false" and env["WAIT_FLAG"] == "--wait"
    assert env["REQUEST_FILE"] == CARRIER and env["COMMAND_FILE"] == command
    assert env["COLLECT_HEAVY"] == "" and env["EXPECTED_COMMIT"] == "" and env["MIN_EPOCHS_INPUT"] == ""
    assert json.loads(printed.err)["operation"] == "collect"  # the plan itself goes to the log
    (tmp_path / command).write_text("[]", encoding="utf-8")
    assert lifecycle.main(["push-plan", "--event", str(event)]) == 4
    assert "must hold a JSON object" in capsys.readouterr().err


def test_submit_keeps_the_request_context_for_later_runs(tmp_path, monkeypatch):
    payload, manifest = _prepare(tmp_path, monkeypatch)
    fake = FakeKaggle()
    monkeypatch.setattr(lifecycle, "_run", fake)
    record = tmp_path / "submission.json"
    base = ["submit", "--payload", str(payload), "--manifest", str(manifest), "--record", str(record), "--kernel", KERNEL]
    assert lifecycle.main(base + ["--request-file", CARRIER, "--cohort-size", "8", "--min-epochs", "2"]) == 0
    saved = json.loads(record.read_text())
    assert (saved["request_file"], saved["cohort_size"], saved["min_epochs"]) == (CARRIER, 8, 2)
    assert lifecycle.main(base + ["--cohort-size", "0"]) == 4  # nothing is uploaded with a bad context
    assert lifecycle.main(base + ["--min-epochs", "0"]) == 4
    assert len(fake.calls) == 1


def test_collect_verifies_against_the_uploaded_request_not_the_current_one(tmp_path, monkeypatch):
    record = tmp_path / "submission.json"

    def uploaded(**context) -> None:
        record.write_text(json.dumps({"commit": COMMIT, "submitted_utc": SUBMITTED, "submitted_version": 12,
                                      "request_file": CARRIER, "cohort_size": 8, **context}), encoding="utf-8")

    fake = FakeKaggle(status="complete", files={"runtime_report.json": _report(started=600, geolift_train=_training_evidence(8)),
                                                "run_manifest.json": {"commit": COMMIT, "mode": "geolift_train"}})
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    args = ["collect", "--kernel", KERNEL, "--record", str(record), "--out", str(out)]
    uploaded(min_epochs=1)
    assert lifecycle.main(args) == 0  # no cohort size or epoch floor given: the record supplies both
    verdict = json.loads((out / "collection.json").read_text())
    assert (verdict["cohort_size"], verdict["min_epochs"]) == (8, 1)
    uploaded(min_epochs=2)  # the run shows one full epoch of 6 steps; the uploaded request demands two
    assert lifecycle.main(args) == 2
    assert any("2 full epoch" in p for p in json.loads((out / "collection.json").read_text())["problems"])
    assert lifecycle.main(args + ["--min-epochs", "1"]) == 0  # an explicit argument is the only override


def test_collect_never_skips_the_evidence_gate_for_want_of_a_cohort_size(tmp_path, monkeypatch):
    record = tmp_path / "submission.json"  # a record without the request's context
    record.write_text(json.dumps({"commit": COMMIT, "submitted_utc": SUBMITTED}), encoding="utf-8")
    fake = FakeKaggle(status="complete", files={"runtime_report.json": _report(started=600, geolift_train=_training_evidence(8)),
                                                "run_manifest.json": {"commit": COMMIT, "mode": "geolift_train"}})
    monkeypatch.setattr(lifecycle, "_run", fake)
    out = tmp_path / "out"
    args = ["collect", "--kernel", KERNEL, "--record", str(record), "--out", str(out)]
    assert lifecycle.main(args) == 2
    verdict = json.loads((out / "collection.json").read_text())
    assert verdict["cohort_size"] is None and any("evidence gate was not applied" in p for p in verdict["problems"])
    assert lifecycle.main(args + ["--cohort-size", "8"]) == 0


def test_collect_can_wait_for_the_manual_run(tmp_path, monkeypatch):
    fake = FakeKaggle(status="running", files={})
    monkeypatch.setattr(lifecycle, "_run", fake)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda s: None)
    out = tmp_path / "out"
    assert lifecycle.main(["collect", "--kernel", KERNEL, "--expected-commit", COMMIT, "--submitted-after", SUBMITTED,
                           "--out", str(out), "--cohort-size", "8", "--wait", "--poll-max", "3", "--interval", "0"]) == 3
    assert len([c for c in fake.calls if c[2] == "status"]) == 3
    assert json.loads((out / "collection.json").read_text())["verdict"] == "not_run"
