"""Tests for job lifecycle control (CLI), artifact verification, no-idle invariants."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "kaggle"))

from job_lifecycle import (  # noqa: E402
    build_plan,
    cmd_record,
    cmd_report,
    cmd_resume_plan,
    cmd_validate,
    load_spec,
)
from verify_job_artifacts import verify  # noqa: E402

JOB_SPECS = sorted((ROOT / "infra" / "kaggle" / "jobs").glob("*.json"))


def write_spec(tmp_path: Path, **overrides) -> Path:
    data = {
        "job_id": "cli-job",
        "max_wall_seconds": 120,
        "checkpoint_every_seconds": 30,
        "finalize_reserve_seconds": 60,
        "seed": 0,
    }
    data.update(overrides)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class TestSpecFiles:
    @pytest.mark.parametrize("spec_path", JOB_SPECS, ids=lambda p: p.name)
    def test_repository_job_specs_validate(self, spec_path):
        spec = load_spec(spec_path)
        plan = build_plan(spec)
        assert plan["hard_cap_seconds"] <= plan["kaggle_session_limit_seconds"]
        assert plan["idle_gpu_minutes"] == 0
        assert plan["max_work_at_risk_seconds"] <= spec.max_wall_seconds

    def test_validate_reports_failure_for_bad_spec(self, tmp_path, capsys):
        bad = write_spec(tmp_path, max_wall_seconds=1)
        rc = cmd_validate(Args(spec=bad))
        assert rc == 1
        out = json.loads(capsys.readouterr().out)
        assert out["valid"] is False


class TestRegistry:
    def _report(self, tmp_path: Path, status: str, verified: bool = True) -> Path:
        path = tmp_path / f"job_report_{status}.json"
        path.write_text(
            json.dumps(
                {
                    "job_id": "cli-job",
                    "status": status,
                    "wall_seconds": 42.0,
                    "gpu_seconds": 41.0,
                    "steps_completed": 7,
                    "persistence": {"verified": verified},
                    "final_checkpoint": {"path": "checkpoint-00000007.pt", "sha256": "abc"},
                    "finished_utc": "2026-01-01T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_record_and_report_round_trip(self, tmp_path, capsys):
        registry = tmp_path / "registry.json"
        report = self._report(tmp_path, "completed")
        cmd_record(
            Args(
                job_report=report,
                registry=str(registry),
                kernel_ref="owner/slug",
                run_id="123",
                commit="c" * 40,
            )
        )
        capsys.readouterr()
        assert cmd_report(Args(registry=str(registry))) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["jobs"] == 1
        assert summary["total_gpu_hours"] == pytest.approx(41.0 / 3600, rel=1e-3)
        assert summary["idle_gpu_seconds_between_jobs"] == 0

    def test_resume_plan_uses_verified_partial_checkpoint(self, tmp_path, capsys):
        registry = tmp_path / "registry.json"
        cmd_record(
            Args(
                job_report=self._report(tmp_path, "timeout"),
                registry=str(registry),
                kernel_ref="owner/slug",
                run_id="1",
                commit="c" * 40,
            )
        )
        capsys.readouterr()
        cmd_resume_plan(Args(job_id="cli-job", registry=str(registry)))
        plan = json.loads(capsys.readouterr().out)
        assert plan["resume"] is True
        assert plan["attempt"] == 2
        assert plan["checkpoint"]["sha256"] == "abc"

    def test_resume_plan_refuses_unverified_checkpoint(self, tmp_path, capsys):
        registry = tmp_path / "registry.json"
        cmd_record(
            Args(
                job_report=self._report(tmp_path, "timeout", verified=False),
                registry=str(registry),
                kernel_ref="owner/slug",
                run_id="1",
                commit="c" * 40,
            )
        )
        capsys.readouterr()
        cmd_resume_plan(Args(job_id="cli-job", registry=str(registry)))
        plan = json.loads(capsys.readouterr().out)
        assert plan["resume"] is False
        assert plan["checkpoint"] is None

    def test_no_registry_means_nothing_to_resume(self, tmp_path, capsys):
        cmd_resume_plan(Args(job_id="never-run", registry=str(tmp_path / "none.json")))
        plan = json.loads(capsys.readouterr().out)
        assert plan["resume"] is False
        assert plan["attempt"] == 1


class TestArtifactVerification:
    def _make_outputs(self, tmp_path: Path, *, status="completed", corrupt=False) -> Path:
        out = tmp_path / "outputs"
        ckpt_dir = out / "galfold-job" / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        ckpt = ckpt_dir / "checkpoint-00000005.pt"
        ckpt.write_bytes(b"model-bytes")
        import hashlib

        digest = hashlib.sha256(b"model-bytes").hexdigest()
        entry = {
            "path": ckpt.name,
            "step": 5,
            "bytes": len(b"model-bytes"),
            "sha256": digest,
        }
        report = {
            "job_id": "cli-job",
            "status": status,
            "commit": "c" * 40,
            "wall_seconds": 10.0,
            "gpu_seconds": 9.0,
            "steps_completed": 5,
            "checkpoints": [entry],
            "final_checkpoint": entry,
            "checkpoint_verification": {"all_readable": True, "broken": []},
            "persistence": {"verified": True, "final_checkpoint_sha256": digest},
        }
        (out / "galfold-job" / "job_report.json").write_text(json.dumps(report))
        if status == "failed":
            (out / "galfold-job" / "failure.txt").write_text("boom")
        if corrupt:
            ckpt.write_bytes(b"tampered")
        return out

    def test_passing_outputs_verify(self, tmp_path):
        out = self._make_outputs(tmp_path)
        result = verify(out, expected_commit="c" * 40)
        assert result["passed"] is True, result["reasons"]
        assert result["checkpoints_checked"] == 1
        assert result["persistence_verified"] is True

    def test_tampered_checkpoint_fails(self, tmp_path):
        out = self._make_outputs(tmp_path, corrupt=True)
        result = verify(out)
        assert result["passed"] is False
        assert any("sha256 mismatch" in r or "size mismatch" in r for r in result["reasons"])

    def test_missing_report_fails(self, tmp_path):
        (tmp_path / "empty").mkdir()
        result = verify(tmp_path / "empty")
        assert result["passed"] is False
        assert "job_report.json not found" in result["reasons"][0]

    def test_failed_status_without_failure_txt_fails(self, tmp_path):
        out = self._make_outputs(tmp_path, status="failed")
        (out / "galfold-job" / "failure.txt").unlink()
        result = verify(out)
        assert result["passed"] is False
        assert any("failure.txt is missing" in r for r in result["reasons"])

    def test_completed_with_failure_txt_fails(self, tmp_path):
        out = self._make_outputs(tmp_path)
        (out / "galfold-job" / "failure.txt").write_text("stale")
        result = verify(out)
        assert result["passed"] is False

    def test_commit_mismatch_fails(self, tmp_path):
        out = self._make_outputs(tmp_path)
        result = verify(out, expected_commit="d" * 40)
        assert result["passed"] is False
        assert any("!=" in r for r in result["reasons"])

    def test_status_allowlist(self, tmp_path):
        out = self._make_outputs(tmp_path, status="timeout")
        assert verify(out, allow_statuses=["completed"])["passed"] is False
        assert verify(out, allow_statuses=["timeout"])["passed"] is True


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load(
        (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text()
    )


class TestNoIdleInvariants:
    """Static guarantees that the platform cannot hold an idle GPU."""


    def test_no_schedule_trigger(self, workflow):
        triggers = workflow.get(True, workflow.get("on"))
        assert "schedule" not in triggers, "a cron would keep firing GPU sessions"

    def test_dispatch_only(self, workflow):
        triggers = workflow.get(True, workflow.get("on"))
        assert set(triggers) == {"workflow_dispatch"}

    def test_job_operation_available(self, workflow):
        inputs = (workflow.get(True, workflow.get("on")))["workflow_dispatch"]["inputs"]
        assert "job" in inputs["operation"]["options"]
        assert "job_spec" in inputs

    def test_polling_is_bounded(self, workflow):
        env = workflow["jobs"]["kaggle"]["env"]
        assert int(env["POLL_MAX_ATTEMPTS"]) <= 1000
        assert int(env["POLL_INTERVAL_SECONDS"]) >= 20

    def test_kernel_cap_is_derived_from_spec(self, workflow):
        steps = {s.get("name"): s for s in workflow["jobs"]["kaggle"]["steps"]}
        plan = steps["Plan the bounded job (deadline, cap, checkpoint cadence)"]["run"]
        assert "KERNEL_RUN_TIMEOUT_SECONDS=" in plan
        assert "hard_cap_seconds" in plan
        assert "POLL_MAX_ATTEMPTS=" in plan

    def test_job_verification_gate_exists(self, workflow):
        names = [s.get("name") for s in workflow["jobs"]["kaggle"]["steps"]]
        assert "Verify job persistence and record lifecycle evidence" in names

    def test_runtime_runner_never_waits(self):
        source = (ROOT / "infra" / "kaggle" / "job_runner.py").read_text()
        for forbidden in ("time.sleep(", "input(", "while True", "serve_forever"):
            assert forbidden not in source, f"job runner must not {forbidden}"

    def test_runner_has_single_entrypoint_exit(self):
        source = (ROOT / "infra" / "kaggle" / "job_runner.py").read_text()
        assert "exiting now; the session and its GPU are released on exit" in source

class TestLogExtraction:
    """The annotation evidence channel: kernel logs back to plain lines."""

    def test_decodes_iopub_event_stream(self):
        from extract_log_lines import extract

        raw = (
            '[{"stream_name":"stdout","time":1.0,"data":"[galfold-job] step 1 total=1.5\\n"},'
            ' {"stream_name":"stdout","time":2.0,"data":"noise line\\n"},'
            ' {"stream_name":"stdout","time":3.0,"data":"[galfold-job] step 2 total=1.2\\n"}]'
        )
        text = extract(raw, pattern="[galfold-job]")
        assert "step 1 total=1.5" in text
        assert "step 2 total=1.2" in text
        assert "noise line" not in text

    def test_plain_text_log_is_supported(self):
        from extract_log_lines import extract

        assert "keep me" in extract("drop\nkeep me\ndrop", pattern="keep")

    def test_output_is_single_line_and_bounded(self):
        from extract_log_lines import extract

        raw = "\n".join(f"[galfold-job] step {i}" for i in range(500))
        text = extract(raw, pattern="[galfold-job]", max_chars=200)
        assert "\n" not in text
        assert len(text) <= 201

    def test_cli_returns_2_for_missing_file(self, tmp_path):
        from extract_log_lines import main

        assert main(["--path", str(tmp_path / "nope.txt")]) == 2


def test_append_history_is_bounded():
    from galfold.job_runtime import append_history

    history = []
    for step in range(1, 8):
        history = append_history(history, {"step": step, "total": 1.0}, cap=3)
    assert [h["step"] for h in history] == [5, 6, 7]


def test_job_runner_records_optimization_evidence():
    """The report must carry per-step losses, not merely a step count."""
    source = (ROOT / "infra" / "kaggle" / "job_runner.py").read_text()
    assert 'report["optimization"]' in source
    assert '"losses"' in source
    assert "final_components" in source

class TestWorkflowDependencies:
    """The runner must be able to import the code it executes."""

    def test_workflow_installs_project_before_scripts(self, workflow):
        steps = workflow["jobs"]["kaggle"]["steps"]
        install_run = next(
            s["run"] for s in steps if s.get("name", "").startswith("Install project")
        )
        assert "pip install" in install_run and "-e ." in install_run

        names = [s.get("name", "") for s in steps]
        install_idx = next(i for i, n in enumerate(names) if n.startswith("Install project"))
        plan_idx = next(i for i, n in enumerate(names) if n.startswith("Plan the bounded job"))
        assert install_idx < plan_idx, "project must be installed before it is imported"

    def test_plan_step_failures_are_annotated(self, workflow):
        step = next(
            s for s in workflow["jobs"]["kaggle"]["steps"]
            if s.get("name", "").startswith("Plan the bounded job")
        )
        run = step["run"]
        # A failed plan must surface its stderr, not just an exit code.
        assert "::error::job spec validation failed" in run
        assert "::error::plan generation failed" in run

    def test_publish_operation_is_confirmation_gated(self, workflow):
        steps = workflow["jobs"]["kaggle"]["steps"]
        publish = next(
            s for s in steps
            if s.get("name", "").startswith("Publish the private checkpoint")
        )
        run = publish["run"]
        # Publishing is a dry run unless the operator types yes.
        assert 'CONFIRM_PUBLISH:-}" = "yes"' in run
        assert "--public" not in run
        assert "datasets create" not in run, "dataset creation is the module's decision"
        assert "checkpoint_dataset.py publish" in run

    def test_publish_operation_never_touches_the_kernel(self, workflow):
        steps = workflow["jobs"]["kaggle"]["steps"]
        submit = next(s for s in steps if s.get("name", "").startswith("Submit source"))
        assert "publish-checkpoint" not in submit["if"], (
            "publication must not push a kernel or allocate a GPU"
        )
        fetch = next(
            s for s in steps if s.get("name", "").startswith("Fetch the source run")
        )
        assert "publish-checkpoint" in fetch["if"]

    def test_resume_requires_explicit_identity_inputs(self, workflow):
        steps = workflow["jobs"]["kaggle"]["steps"]
        auth = next(
            s for s in steps
            if s.get("name", "").startswith("Authorise the explicit resume request")
        )
        run = auth["run"]
        for flag in (
            "SOURCE_STEP_INPUT",
            "CHECKPOINT_SHA256",
            "COMPAT_FINGERPRINT",
            "SOURCE_RUN_ID",
            "SOURCE_STATUS",
        ):
            assert flag in run, f"resume must refuse without {flag}"
        assert "no identity is ever inferred" in run

    def test_resume_config_reaches_the_payload(self, workflow):
        steps = workflow["jobs"]["kaggle"]["steps"]
        submit = next(s for s in steps if s.get("name", "").startswith("Submit source"))
        run = submit["run"]
        assert "--resume-config" in run
        assert "--extra-dataset-source" in run
        assert "RESUME_CONFIG_PATH" in run

    def test_plan_operation_is_read_only(self, workflow):
        steps = workflow["jobs"]["kaggle"]["steps"]
        plan_step = next(s for s in steps if s.get("name", "").startswith("Plan the bounded job"))
        assert "env.RUN_OPERATION == 'plan'" in plan_step["if"]
        # The plan operation must not be able to push a kernel.
        submit = next(s for s in steps if s.get("name", "").startswith("Submit source"))
        assert "'plan'" not in submit["if"]
