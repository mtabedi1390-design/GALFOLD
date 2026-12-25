"""Tests for the on-demand job lifecycle layer (no GPU required).

These tests pin the contract that matters: a job is bounded, it always
checkpoints before it terminates, checkpoints are verified on disk, the
process exits at a terminal state, and nothing waits around afterwards.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from galfold.job_runtime import (  # noqa: E402
    ALLOWED_TRANSITIONS,
    ResumePolicyError,
    ResumeRequest,
    choose_resume_checkpoint,
    compatibility_fingerprint,
    execution_fingerprint,
    plan_resume,
    KAGGLE_SESSION_LIMIT_SECONDS,
    CheckpointError,
    CheckpointStore,
    Deadline,
    JobRuntime,
    JobSpec,
    JobSpecError,
    format_duration,
    job_fingerprint,
    summarize_registry,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_spec(**overrides) -> JobSpec:
    data = {
        "job_id": "test-job",
        "max_wall_seconds": 120,
        "checkpoint_every_seconds": 30,
        "finalize_reserve_seconds": 30,
        "seed": 0,
    }
    data.update(overrides)
    return JobSpec.from_dict(data)


# ---------------------------------------------------------------- spec


class TestSpec:
    def test_valid_spec_round_trips(self):
        spec = make_spec()
        assert spec.to_dict()["job_id"] == "test-job"
        assert spec.is_resumable is True

    def test_rejects_unknown_keys(self):
        with pytest.raises(JobSpecError, match="unknown job spec keys"):
            JobSpec.from_dict({"job_id": "x", "max_wall_seconds": 60, "bogus": 1})

    @pytest.mark.parametrize(
        "job_id", ["", "Bad-Id", "-leading", "a" * 100, "has space"]
    )
    def test_rejects_bad_job_ids(self, job_id):
        with pytest.raises(JobSpecError, match="job_id"):
            make_spec(job_id=job_id)

    def test_rejects_too_short_budget(self):
        with pytest.raises(JobSpecError, match="below the minimum"):
            make_spec(max_wall_seconds=5, checkpoint_every_seconds=1)

    def test_rejects_budget_that_cannot_finalize_inside_session(self):
        with pytest.raises(JobSpecError, match="exceeds the Kaggle session limit"):
            make_spec(
                max_wall_seconds=KAGGLE_SESSION_LIMIT_SECONDS,
                checkpoint_every_seconds=60,
                finalize_reserve_seconds=120,
            )

    def test_rejects_reserve_below_the_finalization_floor(self):
        """Too small a reserve can be consumed before anything is written."""
        with pytest.raises(JobSpecError, match="at least 30s"):
            make_spec(max_wall_seconds=600, checkpoint_every_seconds=60, finalize_reserve_seconds=5)

    def test_rejects_reserve_that_swallows_the_budget(self):
        """A reserve >= budget leaves no time to work: caught before dispatch."""
        with pytest.raises(JobSpecError, match="must be smaller than max_wall_seconds"):
            make_spec(max_wall_seconds=90, checkpoint_every_seconds=30, finalize_reserve_seconds=120)

    def test_rejects_checkpoint_cadence_larger_than_half_budget(self):
        with pytest.raises(JobSpecError, match="at most half"):
            make_spec(max_wall_seconds=100, checkpoint_every_seconds=80)


# ------------------------------------------------------------ deadline


class TestDeadline:
    def test_reserve_is_never_consumed_by_work(self):
        clock = FakeClock()
        deadline = Deadline(100, reserve_seconds=10, clock=clock)
        clock.advance(85)
        assert deadline.exhausted() is False
        clock.advance(5)
        assert deadline.exhausted() is True

    def test_remaining_never_negative(self):
        clock = FakeClock()
        deadline = Deadline(10, reserve_seconds=1, clock=clock)
        clock.advance(999)
        assert deadline.remaining == 0.0

    def test_checkpoint_due_uses_elapsed_since_last(self):
        clock = FakeClock()
        deadline = Deadline(300, reserve_seconds=10, clock=clock)
        clock.advance(31)
        assert deadline.checkpoint_due(0.0, 30) is True
        assert deadline.checkpoint_due(31.0, 30) is False


# ----------------------------------------------------------- checkpoints


class TestCheckpointStore:
    def test_save_is_atomic_and_verified(self, tmp_path):
        store = CheckpointStore(tmp_path / "ckpt")
        entry = store.save({"progress": {"step": 3}}, 3)
        assert entry["step"] == 3
        assert entry["bytes"] > 0
        stored = tmp_path / "ckpt" / entry["path"]
        assert stored.exists()
        assert store.verify_all()[0]["readable"] is True

    def test_failed_write_leaves_previous_checkpoint_intact(self, tmp_path):
        store = CheckpointStore(tmp_path / "ckpt")
        first = store.save({"progress": {"step": 1}}, 1)

        def exploding_writer(path: Path) -> None:
            path.write_bytes(b"partial")
            raise RuntimeError("disk full")

        with pytest.raises(RuntimeError):
            store.save_with_writer(2, exploding_writer, suffix=".pt")

        latest = store.latest()
        assert latest is not None
        payload, entry = latest
        assert entry["sha256"] == first["sha256"]
        assert payload["progress"]["step"] == 1
        # No temporary file is left behind to confuse a later resume.
        assert not list((tmp_path / "ckpt").glob(".tmp-*"))

    def test_binary_writer_round_trip(self, tmp_path):
        store = CheckpointStore(tmp_path / "ckpt")
        entry = store.save_with_writer(7, lambda p: p.write_bytes(b"\x00\x01\x02"), suffix=".pt")
        assert entry["path"].endswith(".pt")
        payload, latest = store.latest()
        assert payload is None  # binary checkpoints are not JSON-decoded
        assert latest["step"] == 7

    def test_pruning_keeps_newest(self, tmp_path):
        store = CheckpointStore(tmp_path / "ckpt", keep=2)
        for step in (1, 2, 3, 4):
            store.save({"progress": {"step": step}}, step)
        remaining = sorted(p.name for p in (tmp_path / "ckpt").glob("checkpoint-*"))
        assert len(remaining) == 2
        assert any("00000004" in name for name in remaining)

    def test_corrupt_checkpoint_is_rejected_on_read(self, tmp_path):
        store = CheckpointStore(tmp_path / "ckpt")
        store.save({"progress": {"step": 1}}, 1)
        target = next((tmp_path / "ckpt").glob("checkpoint-00000001.json"))
        target.write_text("{not json", encoding="utf-8")
        assert store.verify_all()[0]["readable"] is False
        assert store.latest() is None

    def test_hash_mismatch_raises(self, tmp_path):
        store = CheckpointStore(tmp_path / "ckpt")
        entry = store.save({"progress": {"step": 1}}, 1)
        bad = dict(entry, sha256="0" * 64)
        with pytest.raises(CheckpointError, match="hash mismatch"):
            store._verify_entry(bad)


# ------------------------------------------------------------- runtime


class TestJobRuntime:
    def _runtime(self, tmp_path, clock, **spec_kwargs):
        return JobRuntime(
            make_spec(**spec_kwargs),
            tmp_path / "work",
            clock=clock,
            install_signal_handlers=False,
        )

    def test_completes_and_persists_report(self, tmp_path):
        clock = FakeClock()
        runtime = self._runtime(tmp_path, clock)

        def step(state):
            return {"step": state["step"] + 1, "done": True}

        report = runtime.run(step)
        assert report["status"] == "completed"
        assert report["terminal"] is True
        assert report["state_transitions"] == ["running", "completed"]
        assert report["persistence"]["verified"] is True
        report_path = tmp_path / "work" / "job_report.json"
        assert report_path.exists()
        on_disk = json.loads(report_path.read_text())
        assert on_disk["status"] == "completed"

    def test_timeout_stops_before_budget_and_still_checkpoints(self, tmp_path):
        clock = FakeClock()
        runtime = self._runtime(
            tmp_path, clock, max_wall_seconds=100, checkpoint_every_seconds=20
        )
        steps = []

        def step(state):
            clock.advance(25)
            steps.append(state["step"] + 1)
            return {"step": state["step"] + 1}

        report = runtime.run(step)
        assert report["status"] == "timeout"
        # Budget 100s minus 10s reserve => work stops after ~90s of steps.
        assert clock.now - 1000.0 <= 100
        assert report["steps_completed"] == len(steps)
        assert report["final_checkpoint"]["sha256"]
        assert (tmp_path / "work" / "checkpoints" / report["final_checkpoint"]["path"]).exists()

    def test_report_implies_verified_checkpoint(self, tmp_path):
        """Never terminate before outputs are persisted: report is written last."""
        clock = FakeClock()
        runtime = self._runtime(tmp_path, clock, max_wall_seconds=100, checkpoint_every_seconds=20)

        def step(state):
            clock.advance(30)
            return {"step": state["step"] + 1}

        report = runtime.run(step)
        final = tmp_path / "work" / "checkpoints" / report["final_checkpoint"]["path"]
        assert final.exists()
        assert report["persistence"]["verified"] is True
        assert report["checkpoint_verification"]["all_readable"] is True

    def test_periodic_checkpoints_respect_cadence(self, tmp_path):
        clock = FakeClock()
        runtime = self._runtime(
            tmp_path, clock, max_wall_seconds=200, checkpoint_every_seconds=20
        )

        def step(state):
            clock.advance(10)
            return {"step": state["step"] + 1}

        report = runtime.run(step)
        assert report["status"] == "timeout"
        assert len(report["checkpoints"]) >= 3

    def test_failure_records_failure_file_and_keeps_checkpoint(self, tmp_path):
        clock = FakeClock()
        runtime = self._runtime(tmp_path, clock)

        def step(state):
            raise ValueError("boom")

        report = runtime.run(step)
        assert report["status"] == "failed"
        assert report["failure_file"] == "failure.txt"
        assert (tmp_path / "work" / "failure.txt").exists()
        assert report["persistence"]["verified"] is True
        assert "boom" in (tmp_path / "work" / "failure.txt").read_text()

    def test_cooperative_stop_reports_cancelled(self, tmp_path):
        clock = FakeClock()
        runtime = self._runtime(tmp_path, clock)

        def step(state):
            runtime.request_stop("SIGTERM")
            clock.advance(1)
            return {"step": state["step"] + 1}

        report = runtime.run(step)
        assert report["status"] == "cancelled"
        assert report["persistence"]["verified"] is True

    def test_resume_continues_from_supplied_progress(self, tmp_path):
        """A resumed job starts at the checkpointed step, not at zero."""
        clock = FakeClock()
        runtime = JobRuntime(
            make_spec(max_wall_seconds=100, checkpoint_every_seconds=20, steps=6),
            tmp_path / "work",
            clock=clock,
            install_signal_handlers=False,
            initial_progress={"step": 4, "resume": {"step": 4, "mounted_from": "x"}},
        )
        seen = []

        def step(state):
            seen.append(state["step"])
            nxt = state["step"] + 1
            return {"step": nxt, "done": nxt >= 6}

        report = runtime.run(step)
        assert seen[0] == 4, "resume must not restart from step 0"
        assert seen == [4, 5]
        assert report["status"] == "completed"
        assert report["resume"]["step"] == 4

    def test_setup_time_is_spent_from_the_budget(self, tmp_path):
        """Anchoring at process start keeps setup inside the session cap.

        A 100 s budget with a 30 s reserve leaves 70 s of work. A process
        that already spent 60 s setting up must therefore get ~10 s, not
        another 100 s on top of its setup.
        """
        clock = FakeClock()
        runtime = JobRuntime(
            make_spec(max_wall_seconds=100, checkpoint_every_seconds=20),
            tmp_path / "work",
            clock=clock,
            install_signal_handlers=False,
            started_at=clock.now - 60.0,
        )
        steps = []

        def step(state):
            clock.advance(5)
            steps.append(state["step"] + 1)
            return {"step": state["step"] + 1}

        report = runtime.run(step)
        assert report["status"] == "timeout"
        assert report["timing"]["setup_seconds"] == 60.0
        assert len(steps) == 2, f"expected 10s of work, got {len(steps)} steps"
        assert report["timing"]["work_seconds"] <= 100
        assert report["persistence"]["verified"] is True

    def test_slow_setup_skips_work_but_still_persists(self, tmp_path):
        """If setup eats the whole budget, the job must not start work."""
        clock = FakeClock()
        runtime = JobRuntime(
            make_spec(max_wall_seconds=100, checkpoint_every_seconds=20),
            tmp_path / "work",
            clock=clock,
            install_signal_handlers=False,
            started_at=clock.now - 80.0,  # only 20 s left, inside the reserve
        )

        def step(state):  # pragma: no cover - must never run
            raise AssertionError("no work may start once the reserve is reached")

        report = runtime.run(step)
        assert report["status"] == "timeout"
        assert report["steps_completed"] == 0
        assert report["persistence"]["verified"] is True

    def test_report_records_zero_idle_and_resources(self, tmp_path):
        clock = FakeClock()
        runtime = JobRuntime(
            make_spec(),
            tmp_path / "work",
            clock=clock,
            install_signal_handlers=False,
            gpu_stats=lambda: {"device": "cpu", "gpu_seconds": 0.0, "peak_allocated_mib": 0},
        )
        report = runtime.run(lambda state: {"step": 1, "done": True})
        assert report["idle_session_seconds"] == 0.0
        assert report["resources"]["device"] == "cpu"
        assert "budget_seconds" in report

    def test_report_records_timing_accounting(self, tmp_path):
        clock = FakeClock()
        runtime = self._runtime(tmp_path, clock)

        def step(state):
            clock.advance(5)
            return {"step": state["step"] + 1, "done": True}

        report = runtime.run(step)
        timing = report["timing"]
        assert timing["setup_seconds"] == 0.0
        assert timing["work_seconds"] == 5.0
        assert timing["finalize_seconds"] >= 0.0
        assert timing["budget_overshoot_seconds"] == 0.0

    def test_no_idle_state_exists_in_machine(self):
        for status in ALLOWED_TRANSITIONS:
            assert "idle" not in status
            assert "waiting" not in status
        assert not set(ALLOWED_TRANSITIONS["completed"])


# ------------------------------------------------------ resume integrity

SHA_A = "a" * 64
SHA_B = "b" * 64
FP_A = "1" * 64
FP_B = "2" * 64


def resume_request(**overrides):
    data = {
        "mode": "recovery",
        "source_sha256": SHA_A,
        "source_fingerprint": FP_A,
        "source_job_id": "my-job",
        "source_step": 4,
        "policy": "required",
    }
    data.update(overrides)
    return ResumeRequest.from_dict(data)


def write_checkpoint(directory: Path, step: int, payload: bytes = b"weights") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"checkpoint-{step:08d}.pt"
    path.write_bytes(payload)
    return path


def meta_for(path: Path, *, fingerprint=FP_A, job_id="my-job", **overrides):
    meta = {
        "has_model_state": True,
        "has_optimizer_state": True,
        "step": 4,
        "compat_fingerprint": fingerprint,
        "job_id": job_id,
    }
    meta.update(overrides)
    return meta


class TestStrictResumeSelection:
    """Every acceptance requires sha256 + fingerprint + provenance + structure."""

    def test_valid_checkpoint_and_provenance_is_accepted(self, tmp_path):
        ckpt = write_checkpoint(tmp_path, 4, b"good")
        digest = hashlib.sha256(b"good").hexdigest()
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(source_sha256=digest),
            read_meta=lambda p: meta_for(p),
        )
        assert decision.accepted is True
        assert decision.path == ckpt
        assert decision.checks["sha256_match"] and decision.checks["fingerprint_match"]
        assert decision.checks["provenance_match"] and decision.checks["structure_ok"]

    def test_same_job_id_wrong_fingerprint_is_refused(self, tmp_path):
        write_checkpoint(tmp_path, 4, b"good")
        digest = hashlib.sha256(b"good").hexdigest()
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(source_sha256=digest),
            read_meta=lambda p: meta_for(p, fingerprint=FP_B),
        )
        assert decision.accepted is False
        assert "compatibility fingerprint" in decision.reason

    def test_correct_fingerprint_wrong_sha_is_refused(self, tmp_path):
        write_checkpoint(tmp_path, 4, b"actual")
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(source_sha256=SHA_B),  # not the file's hash
            read_meta=lambda p: meta_for(p),
        )
        assert decision.accepted is False
        assert "sha256 does not match" in decision.reason

    def test_correct_sha_incompatible_fingerprint_is_refused(self, tmp_path):
        payload = b"exact"
        write_checkpoint(tmp_path, 4, payload)
        digest = hashlib.sha256(payload).hexdigest()
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(source_sha256=digest, source_fingerprint=FP_B),
            read_meta=lambda p: meta_for(p, fingerprint=FP_A),
        )
        assert decision.accepted is False
        assert "!=" in decision.reason

    def test_corrupted_checkpoint_is_refused(self, tmp_path):
        write_checkpoint(tmp_path, 4, b"corrupt")
        digest = hashlib.sha256(b"corrupt").hexdigest()

        def read_meta(path):
            raise RuntimeError("pickle load failed")

        decision = choose_resume_checkpoint(
            tmp_path, request=resume_request(source_sha256=digest), read_meta=read_meta
        )
        assert decision.accepted is False
        assert "unreadable" in decision.reason

    def test_wrong_model_configuration_is_refused(self, tmp_path):
        """A checkpoint trained with a different model config is incompatible."""
        write_checkpoint(tmp_path, 4, b"model32")
        digest = hashlib.sha256(b"model32").hexdigest()
        other_model_fp = compatibility_fingerprint(
            model_config={"out_vox": 32, "latent": 8},
            objective_config={"w_spatial": 1.0},
            optimizer_config={"type": "Adam", "lr": 1e-3},
            dataset_config={"D": 16, "n_systems": 6},
            science_source="src-hash",
            environment={"torch_major_minor": "2.11"},
        )
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(source_sha256=digest, source_fingerprint=FP_A),
            read_meta=lambda p: meta_for(p, fingerprint=other_model_fp),
        )
        assert decision.accepted is False
        assert "compatibility fingerprint" in decision.reason

    def test_missing_optimizer_state_is_refused(self, tmp_path):
        write_checkpoint(tmp_path, 4, b"no-opt")
        digest = hashlib.sha256(b"no-opt").hexdigest()
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(source_sha256=digest),
            read_meta=lambda p: meta_for(p, has_optimizer_state=False),
        )
        assert decision.accepted is False
        assert "missing model/optimizer/step" in decision.reason

    def test_wrong_source_job_is_refused(self, tmp_path):
        write_checkpoint(tmp_path, 4, b"other-job")
        digest = hashlib.sha256(b"other-job").hexdigest()
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(source_sha256=digest),
            read_meta=lambda p: meta_for(p, job_id="another-job"),
        )
        assert decision.accepted is False
        assert "source job" in decision.reason

    def test_filename_pin_is_honoured(self, tmp_path):
        write_checkpoint(tmp_path, 9, b"nine")
        digest = hashlib.sha256(b"nine").hexdigest()
        decision = choose_resume_checkpoint(
            tmp_path,
            request=resume_request(
                source_sha256=digest, checkpoint_filename="checkpoint-00000004.pt"
            ),
            read_meta=lambda p: meta_for(p),
        )
        assert decision.accepted is False

    def test_empty_directory_is_refused(self, tmp_path):
        decision = choose_resume_checkpoint(
            tmp_path, request=resume_request(), read_meta=lambda p: meta_for(p)
        )
        assert decision.accepted is False
        assert "no checkpoint files" in decision.reason


class TestFingerprintSemantics:
    def _kwargs(self, **overrides):
        base = dict(
            model_config={"out_vox": 16, "latent": 8},
            objective_config={"w_spatial": 1.0, "beta_kl": 0.01},
            optimizer_config={"type": "Adam", "lr": 1e-3},
            dataset_config={"D": 16, "n_systems": 6, "seed": 0},
            science_source="src-sha",
            environment={"torch_major_minor": "2.11"},
        )
        base.update(overrides)
        return base

    def test_fingerprint_is_stable(self):
        assert compatibility_fingerprint(**self._kwargs()) == compatibility_fingerprint(
            **self._kwargs()
        )

    @pytest.mark.parametrize(
        "change",
        [
            {"model_config": {"out_vox": 32, "latent": 8}},
            {"objective_config": {"w_spatial": 2.0, "beta_kl": 0.01}},
            {"optimizer_config": {"type": "Adam", "lr": 2e-3}},
            {"dataset_config": {"D": 16, "n_systems": 6, "seed": 1}},
            {"science_source": "other-src"},
            {"environment": {"torch_major_minor": "2.12"}},
        ],
    )
    def test_compatibility_changes_on_scientific_inputs(self, change):
        assert compatibility_fingerprint(**self._kwargs()) != compatibility_fingerprint(
            **self._kwargs(**change)
        )

    def test_operational_limits_do_not_affect_compatibility(self):
        """A bigger budget or step target must not invalidate a checkpoint."""
        fp_small = compatibility_fingerprint(**self._kwargs())
        spec_a = make_spec(max_wall_seconds=100, checkpoint_every_seconds=20, steps=4)
        spec_b = make_spec(max_wall_seconds=900, checkpoint_every_seconds=60, steps=400)
        # execution identity differs...
        assert execution_fingerprint(spec_a) != execution_fingerprint(spec_b)
        # ...but compatibility identity is unchanged.
        assert compatibility_fingerprint(**self._kwargs()) == fp_small

    def test_missing_component_is_rejected(self):
        with pytest.raises(JobSpecError, match="missing required components"):
            compatibility_fingerprint(
                model_config={},
                objective_config={"w": 1.0},
                optimizer_config={"type": "Adam"},
                dataset_config={"D": 16},
                science_source="x",
                environment={"torch_major_minor": "2.11"},
            )


class TestResumePolicy:
    def test_recovery_accepts_incomplete_source(self):
        plan = plan_resume(
            resume_request(mode="recovery"), source_status="timeout", target_steps=100
        )
        assert plan["authorised"] and plan["mode"] == "recovery"

    def test_recovery_refuses_completed_source(self):
        with pytest.raises(ResumePolicyError, match="completed runs need mode=continuation"):
            plan_resume(
                resume_request(mode="recovery"), source_status="completed", target_steps=100
            )

    def test_continuation_requires_explicit_authorisation(self):
        with pytest.raises(ResumePolicyError, match="continue_from_completed"):
            ResumeRequest(
                mode="continuation",
                source_sha256=SHA_A,
                source_fingerprint=FP_A,
                source_job_id="my-job",
                source_step=4,
            ).validate()

    def test_continuation_accepts_completed_source(self):
        plan = plan_resume(
            resume_request(mode="continuation", continue_from_completed=True),
            source_status="completed",
            target_steps=104,
        )
        assert plan["authorised"] and plan["remaining_steps"] == 100

    def test_continuation_refuses_missing_target(self):
        with pytest.raises(ResumePolicyError, match="must exceed the checkpoint step"):
            plan_resume(
                resume_request(mode="continuation", continue_from_completed=True),
                source_status="completed",
                target_steps=4,
            )

    def test_continuation_refuses_incomplete_source(self):
        with pytest.raises(ResumePolicyError, match="requires a completed source"):
            plan_resume(
                resume_request(mode="continuation", continue_from_completed=True),
                source_status="failed",
                target_steps=100,
            )

    @pytest.mark.parametrize(
        "field,value,match",
        [
            ("source_sha256", "xyz", "source_sha256"),
            ("source_fingerprint", "short", "source_fingerprint"),
            ("source_job_id", "Bad Id", "source_job_id"),
            ("source_commit", "abc", "source_commit"),
            ("dataset_handle", "not-a-handle", "dataset_handle"),
            ("mode", "guess", "resume mode"),
        ],
    )
    def test_request_validation(self, field, value, match):
        with pytest.raises(ResumePolicyError, match=match):
            resume_request(**{field: value})


class TestTimingArithmetic:
    def test_fields_do_not_overlap_and_sum_to_wall(self, tmp_path):
        clock = FakeClock()
        runtime = JobRuntime(
            make_spec(max_wall_seconds=200, checkpoint_every_seconds=20),
            tmp_path / "work",
            clock=clock,
            install_signal_handlers=False,
            started_at=clock.now - 12.0,   # 12s of setup before the loop
        )

        def step(state):
            clock.advance(5)
            return {"step": state["step"] + 1, "done": True}

        report = runtime.run(step)
        timing = report["timing"]
        assert timing["setup_seconds"] == 12.0
        assert timing["work_seconds"] == 5.0        # only the loop
        assert timing["finalize_seconds"] >= 0.0
        assert timing["wall_seconds"] == pytest.approx(17.0, abs=0.05)
        assert timing["consistent"] is True
        assert timing["budget_overshoot_seconds"] == 0.0
        # top-level wall is the process lifetime, not the loop duration
        assert report["wall_seconds"] == pytest.approx(17.0, abs=0.05)

    def test_overshoot_uses_complete_elapsed_time(self, tmp_path):
        clock = FakeClock()
        runtime = JobRuntime(
            make_spec(max_wall_seconds=60, checkpoint_every_seconds=10),
            tmp_path / "work",
            clock=clock,
            install_signal_handlers=False,
            started_at=clock.now - 20.0,   # setup eats a third of a 60s budget
        )

        def step(state):
            clock.advance(5)
            return {"step": state["step"] + 1}

        report = runtime.run(step)
        timing = report["timing"]
        assert timing["setup_seconds"] == 20.0
        assert timing["budget_overshoot_seconds"] >= 0.0
        assert timing["wall_seconds"] <= 30.0 + 0.05
        assert timing["consistent"] is True

# ------------------------------------------------------- helpers/report


def test_format_duration():
    assert format_duration(0) == "0s"
    assert format_duration(65) == "1m05s"
    assert format_duration(3661) == "1h01m01s"


def test_fingerprint_is_stable_and_sensitive():
    spec = make_spec()
    assert job_fingerprint(spec, {"commit": "a"}) == job_fingerprint(spec, {"commit": "a"})
    assert job_fingerprint(spec, {"commit": "a"}) != job_fingerprint(spec, {"commit": "b"})


def test_summarize_registry_reports_gpu_time_only_for_real_jobs():
    records = [
        {"status": "completed", "gpu_seconds": 60.0, "wall_seconds": 61.0},
        {"status": "timeout", "gpu_seconds": 30.0, "wall_seconds": 31.0},
    ]
    summary = summarize_registry(records)
    assert summary["jobs"] == 2
    assert summary["total_gpu_seconds"] == 90.0
    assert summary["total_gpu_hours"] == pytest.approx(0.025)
    assert summary["idle_gpu_seconds_between_jobs"] == 0
    assert summary["by_status"] == {"completed": 1, "timeout": 1}
