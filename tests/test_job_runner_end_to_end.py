"""End-to-end continuation on CPU: two real sessions, one checkpoint.

This executes ``infra/kaggle/job_runner.py`` itself, twice, in separate
processes - the closest thing to two Kaggle sessions that can be checked
without a GPU. Only the git clone is stubbed (the code is already checked
out); dataset, model construction, the optimization loop, checkpoint
writing, strict selection and the report all run for real.

The second session mounts the first session's checkpoint the way Kaggle
mounts a private dataset under ``/kaggle/input`` (``GALFOLD_JOB_INPUT_ROOT``).

Skipped when torch is absent (CI installs ``.[test]``, not ``.[torch]``).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="torch not installed (extra: torch)")

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "infra" / "kaggle" / "job_runner.py"
SOURCE_COMMIT = "84e7331653d519f0ffab7bb34adafaec31c97331"
JOB_ID = "bounded-probe"

DRIVER = """\
import json, pathlib, shutil, sys
repo = pathlib.Path(sys.argv[1])
cfg = json.loads(pathlib.Path(sys.argv[2]).read_text())
sys.path.insert(0, str(repo / "infra" / "kaggle"))
import job_runner as jr

def fake_clone(repository, commit, destination):
    destination = pathlib.Path(destination)
    if destination.is_symlink() or destination.is_file():
        destination.unlink()
    elif destination.exists():
        shutil.rmtree(destination)
    destination.symlink_to(repo)

jr.clone_source = fake_clone
jr.RUN_CONFIG.update(cfg)
sys.exit(jr.main())
"""


def spec(steps: int) -> dict:
    return {
        "job_id": JOB_ID,
        "mode": "probe",
        "max_wall_seconds": 300,
        "checkpoint_every_seconds": 30,
        "seed": 0,
        "steps": steps,
        "accelerator": "NvidiaTeslaT4",
        "resume": True,
        "finalize_reserve_seconds": 30,
        "config": {
            "lr": 0.001,
            "dataset": {"n_systems": 6, "D": 16, "seed": 0, "noise_frac": 0.05},
        },
    }


def run_session(tmp_path: Path, name: str, config: dict, input_root: Path) -> dict:
    workdir = tmp_path / name
    workdir.mkdir(parents=True, exist_ok=True)
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER, encoding="utf-8")
    config_path = tmp_path / f"{name}-config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    env = dict(os.environ)
    env.update(
        {
            "GALFOLD_JOB_WORKDIR": str(workdir),
            "GALFOLD_JOB_SOURCE": str(tmp_path / f"{name}-src"),
            "GALFOLD_JOB_INPUT_ROOT": str(input_root),
        }
    )
    completed = subprocess.run(
        [sys.executable, str(driver), str(ROOT), str(config_path)],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
    )
    report_path = workdir / "job_report.json"
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "workdir": workdir,
        "report": json.loads(report_path.read_text()) if report_path.exists() else None,
        "failure": (workdir / "failure.txt").read_text()
        if (workdir / "failure.txt").exists()
        else None,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def source_session(tmp_path_factory):
    """First session: a completed 4-step run that leaves a checkpoint."""
    tmp = tmp_path_factory.mktemp("session1")
    inputs = tmp / "inputs"
    inputs.mkdir()
    result = run_session(
        tmp,
        "run1",
        {
            "commit": SOURCE_COMMIT,
            "repository": "local",
            "job_spec": spec(4),
        },
        inputs,
    )
    assert result["returncode"] == 0, result["stderr"][-2000:]
    report = result["report"]
    checkpoint = result["workdir"] / "checkpoints" / "checkpoint-00000004.pt"
    return {
        "tmp": tmp,
        "result": result,
        "report": report,
        "checkpoint": checkpoint,
        "sha256": sha256(checkpoint),
        "fingerprint": report["identities"]["compatibility_fingerprint"],
    }


def resume_config(source: dict, **overrides) -> dict:
    config = {
        "mode": "continuation",
        "policy": "required",
        "source_status": "completed",
        "continue_from_completed": True,
        "source_sha256": source["sha256"],
        "source_fingerprint": source["fingerprint"],
        "source_job_id": JOB_ID,
        "source_step": 4,
        "source_run_id": "50895461445",
        "dataset_handle": "owner/galfold-checkpoints",
        "checkpoint_filename": "checkpoint-00000004.pt",
    }
    config.update(overrides)
    return config


def mount(source: dict, into: Path) -> Path:
    """A private dataset mounted read-only, as Kaggle presents it."""
    mounted = into / "galfold-checkpoints"
    mounted.mkdir(parents=True, exist_ok=True)
    (mounted / "checkpoint-00000004.pt").write_bytes(source["checkpoint"].read_bytes())
    return mounted.parent


class TestFirstSession:
    def test_completes_four_steps_and_writes_a_verified_checkpoint(self, source_session):
        report = source_session["report"]
        assert report["status"] == "completed"
        assert report["optimization"]["final_step"] == 4
        assert report["final_checkpoint"]["step"] == 4
        assert report["final_checkpoint"]["sha256"] == source_session["sha256"]
        assert report["persistence"]["verified"] is True
        assert report["resume"] == {"requested": False}
        assert len(report["identities"]["compatibility_fingerprint"]) == 64

    def test_timing_phases_are_disjoint_and_sum_to_wall(self, source_session):
        timing = source_session["report"]["timing"]
        assert timing["consistent"] is True
        assert timing["work_seconds"] < timing["wall_seconds"]
        assert abs(
            timing["setup_seconds"]
            + timing["work_seconds"]
            + timing["finalize_seconds"]
            - timing["wall_seconds"]
        ) < 0.05


@pytest.fixture(scope="module")
def continued(source_session, tmp_path_factory):
    """Second session: a fresh process mounting the first session's checkpoint."""
    tmp = tmp_path_factory.mktemp("session2")
    inputs = tmp / "inputs"
    inputs.mkdir()
    mount(source_session, inputs)
    config = {
        "commit": SOURCE_COMMIT,
        "repository": "local",
        "job_spec": spec(6),
        "resume": resume_config(source_session),
    }
    return run_session(tmp, "run2", config, inputs)


@pytest.fixture(scope="module")
def mounted_inputs(source_session, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("refusals")
    inputs = tmp / "inputs"
    inputs.mkdir()
    mount(source_session, inputs)
    return tmp, inputs


class TestSecondSessionContinuation:
    def test_completes_and_continues_from_step_four(self, continued):
        report = continued["report"]
        assert continued["returncode"] == 0, continued["stderr"][-2000:]
        assert report["status"] == "completed"
        assert report["resume"]["restored"]["step"] == 4
        assert report["resume"]["restored"]["mode"] == "continuation"
        assert report["resume"]["decision"]["accepted"] is True
        assert report["optimization"]["final_step"] == 6
        assert report["continuation_evidence"]["step_advance"] == {"from": 4, "to": 5}

    def test_optimizer_state_was_restored_not_recreated(self, continued):
        evidence = continued["report"]["continuation_evidence"]
        assert evidence["restored_optimizer_steps"], "no optimizer state restored"
        assert set(evidence["restored_optimizer_steps"].values()) == {4}
        assert evidence["optimizer_steps_after_first_update"]["0"] == 5
        assert continued["report"]["resume"]["restored"]["optimizer_state_loaded"] is True

    def test_first_resumed_update_changed_parameters(self, continued):
        evidence = continued["report"]["continuation_evidence"]
        assert evidence["measured"] is True
        assert evidence["parameter_delta_l2"] > 0
        assert evidence["parameter_delta_max_abs"] > 0
        assert evidence["changed_tensors"] > 0
        assert evidence["finite"] is True

    def test_new_checkpoint_contains_advanced_state(self, continued):
        report = continued["report"]
        assert report["final_checkpoint"]["step"] == 6
        new_checkpoint = (
            continued["workdir"] / "checkpoints" / "checkpoint-00000006.pt"
        )
        assert new_checkpoint.exists()
        import torch

        state = torch.load(new_checkpoint, map_location="cpu", weights_only=False)
        assert state["step"] == 6
        assert {int(v["step"]) for v in state["optimizer"]["state"].values()} == {6}
        assert state["compat_fingerprint"] == report["identities"]["compatibility_fingerprint"]


class TestRefusals:
    """An unverifiable checkpoint must fail the job, never restart training."""

    @pytest.mark.parametrize(
        "overrides,expectation",
        [
            ({"source_sha256": "e" * 64}, "sha256"),
            ({"source_fingerprint": "f" * 64}, "compatibility fingerprint"),
            ({"source_job_id": "some-other-job"}, "provenance"),
        ],
    )
    def test_refuses_and_does_not_train(
        self, source_session, mounted_inputs, overrides, expectation
    ):
        tmp, inputs = mounted_inputs
        name = "refuse-" + next(iter(overrides))
        config = {
            "commit": SOURCE_COMMIT,
            "repository": "local",
            "job_spec": spec(6),
            "resume": resume_config(source_session, **overrides),
        }
        result = run_session(tmp, name, config, inputs)
        assert result["returncode"] == 1
        report = result["report"]
        assert report["status"] == "failed"
        assert report["refused"] is True
        assert report["steps_completed"] == 0
        assert report["final_checkpoint"] is None
        assert "refused" in (result["failure"] or "")
        assert not (result["workdir"] / "checkpoints").exists() or not any(
            (result["workdir"] / "checkpoints").glob("*.pt")
        ), "a refusal must not write a checkpoint"
        assert expectation in json.dumps(report["resume"]["decision"])

    def test_missing_checkpoint_refuses_rather_than_restarting(
        self, source_session, tmp_path
    ):
        inputs = tmp_path / "empty-inputs"
        inputs.mkdir()
        config = {
            "commit": SOURCE_COMMIT,
            "repository": "local",
            "job_spec": spec(6),
            "resume": resume_config(source_session),
        }
        result = run_session(tmp_path, "no-mount", config, inputs)
        assert result["returncode"] == 1
        assert result["report"]["refused"] is True
        assert result["report"]["steps_completed"] == 0

    def test_recovery_on_a_completed_source_is_refused(
        self, source_session, mounted_inputs
    ):
        tmp, inputs = mounted_inputs
        config = {
            "commit": SOURCE_COMMIT,
            "repository": "local",
            "job_spec": spec(6),
            "resume": resume_config(
                source_session, mode="recovery", continue_from_completed=False
            ),
        }
        result = run_session(tmp, "recovery-on-completed", config, inputs)
        # Refused before any GPU work: the mode and the source status disagree.
        assert result["returncode"] == 2, "an unauthorised plan is a config error"
        assert result["report"]["refused"] is True
        assert result["report"]["steps_completed"] == 0
        assert "continuation" in result["failure"]

    def test_continuation_at_the_completed_target_is_refused(
        self, source_session, mounted_inputs
    ):
        tmp, inputs = mounted_inputs
        config = {
            "commit": SOURCE_COMMIT,
            "repository": "local",
            "job_spec": spec(4),
            "resume": resume_config(source_session),
        }
        result = run_session(tmp, "same-target", config, inputs)
        assert result["returncode"] == 2
        assert result["report"]["refused"] is True
        assert result["report"]["steps_completed"] == 0
        assert "must exceed" in result["failure"]
