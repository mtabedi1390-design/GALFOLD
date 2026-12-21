"""Tests for the on-demand job lifecycle layer (no GPU required).

These tests pin the contract that matters: a job is bounded, it always
checkpoints before it terminates, checkpoints are verified on disk, the
process exits at a terminal state, and nothing waits around afterwards.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from galfold.job_runtime import (  # noqa: E402
    ALLOWED_TRANSITIONS,
    choose_resume_checkpoint,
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


class TestResumeSelection:
    """A mounted dataset is untrusted: never resume from a foreign checkpoint."""

    def _ckpt(self, directory, step, payload=b"weights"):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"checkpoint-{step:08d}.pt"
        path.write_bytes(payload)
        return path

    def test_expected_sha256_selects_the_published_checkpoint(self, tmp_path):
        import hashlib

        good = self._ckpt(tmp_path, 10, b"good")
        self._ckpt(tmp_path, 20, b"impostor")
        digest = hashlib.sha256(b"good").hexdigest()
        chosen, reason = choose_resume_checkpoint(tmp_path, expected_sha256=digest)
        assert chosen == good
        assert "sha256 matched" in reason

    def test_expected_sha256_absent_means_no_resume(self, tmp_path):
        self._ckpt(tmp_path, 10, b"x")
        chosen, reason = choose_resume_checkpoint(tmp_path, expected_sha256="0" * 64)
        assert chosen is None
        assert "no checkpoint matched" in reason

    def test_foreign_job_id_is_refused(self, tmp_path):
        self._ckpt(tmp_path, 10)
        chosen, reason = choose_resume_checkpoint(
            tmp_path,
            job_id="other-job",
            read_meta=lambda p: {"job_id": "different-job", "fingerprint": "f"},
        )
        assert chosen is None
        assert "matching job_id" in reason

    def test_matching_job_id_and_fingerprint_is_accepted(self, tmp_path):
        self._ckpt(tmp_path, 5)
        chosen, reason = choose_resume_checkpoint(
            tmp_path,
            job_id="my-job",
            read_meta=lambda p: {"job_id": "my-job", "fingerprint": "abc"},
        )
        assert chosen is not None
        assert "fingerprint recorded" in reason

    def test_checkpoint_without_fingerprint_is_refused(self, tmp_path):
        self._ckpt(tmp_path, 5)
        chosen, _ = choose_resume_checkpoint(
            tmp_path, job_id="my-job", read_meta=lambda p: {"job_id": "my-job"}
        )
        assert chosen is None

    def test_unreadable_candidate_is_skipped(self, tmp_path):
        self._ckpt(tmp_path, 5, b"broken")
        self._ckpt(tmp_path, 9, b"fine")

        def read_meta(path):
            if path.name.endswith("00000009.pt"):
                return {"job_id": "my-job", "fingerprint": "abc"}
            raise RuntimeError("corrupt")

        chosen, _ = choose_resume_checkpoint(tmp_path, job_id="my-job", read_meta=read_meta)
        assert chosen is not None and chosen.name.endswith("00000009.pt")

    def test_empty_directory(self, tmp_path):
        chosen, reason = choose_resume_checkpoint(tmp_path)
        assert chosen is None
        assert "no checkpoint files" in reason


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
