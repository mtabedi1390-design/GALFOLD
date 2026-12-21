"""On-demand compute lifecycle primitives for GALFOLD remote jobs.

Design goal: a GPU exists only while a bounded job is executing. Nothing
in this module can represent an idle session — the state machine has no
"waiting", "sleeping" or "holding" state, and the runtime never sleeps
between steps. A job is either making progress or it has terminated.

The lifecycle is:

    created -> running -> {completed, timeout, cancelled, failed}  (terminal)

Termination ordering is the safety-critical part. ``JobRuntime.finalize``
writes and fsyncs the final checkpoint, re-reads it and verifies its
SHA-256, and only then writes ``job_report.json``. So the existence of a
job report proves the checkpoint was durably persisted before the process
exited — and process exit is what releases the GPU (a Kaggle batch
session ends when its script ends).

Nothing here imports torch at module import time: the remote runner
passes a step function and optional GPU stats callbacks, and the unit
tests drive the same code on CPU with an injected clock.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

# Kaggle: a CPU/GPU notebook session is cut off at 12 hours. A job must
# finish, checkpoint and write its report BEFORE that, so the hard cap is
# the session limit minus a reserve.
KAGGLE_SESSION_LIMIT_SECONDS = 12 * 60 * 60
MIN_WALL_SECONDS = 30
DEFAULT_FINALIZE_RESERVE_SECONDS = 120
# Minimum room for finalize: write + fsync + re-hash + report.
MIN_RESERVE_SECONDS = 30

JOB_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")

TERMINAL_STATUSES = ("completed", "timeout", "cancelled", "failed")
ALLOWED_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "created": ("running",),
    "running": TERMINAL_STATUSES,
    "completed": (),
    "timeout": (),
    "cancelled": (),
    "failed": (),
}


class JobSpecError(ValueError):
    """Raised when a job spec violates the lifecycle contract."""


class CheckpointError(RuntimeError):
    """Raised when checkpoint persistence cannot be verified."""


# --------------------------------------------------------------------------
# Spec
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class JobSpec:
    """Declarative job description. One spec == at most one GPU session."""

    job_id: str
    mode: str = "train"
    max_wall_seconds: int = 600
    checkpoint_every_seconds: int = 60
    seed: int = 0
    steps: Optional[int] = None
    accelerator: str = "NvidiaTeslaT4"
    resume: bool = True
    finalize_reserve_seconds: int = DEFAULT_FINALIZE_RESERVE_SECONDS
    config: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobSpec":
        if not isinstance(data, dict):
            raise JobSpecError("job spec must be a JSON object")
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = sorted(set(data) - known)
        if unknown:
            raise JobSpecError(f"unknown job spec keys: {unknown}")
        config = data.pop("config", None)
        spec = cls(config=dict(config or {}), **data)
        spec.validate()
        return spec

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    # -- contract -------------------------------------------------------
    def validate(self) -> None:
        if not JOB_ID_RE.match(self.job_id or ""):
            raise JobSpecError(
                "job_id must match ^[a-z0-9][a-z0-9_.-]{0,63}$ (got "
                f"{self.job_id!r})"
            )
        if not isinstance(self.max_wall_seconds, int) or isinstance(
            self.max_wall_seconds, bool
        ):
            raise JobSpecError("max_wall_seconds must be an int")
        if self.max_wall_seconds < MIN_WALL_SECONDS:
            raise JobSpecError(
                f"max_wall_seconds {self.max_wall_seconds} is below the "
                f"minimum {MIN_WALL_SECONDS}s; a shorter job does not need "
                "a GPU session"
            )
        if not isinstance(self.finalize_reserve_seconds, int) or isinstance(
            self.finalize_reserve_seconds, bool
        ):
            raise JobSpecError("finalize_reserve_seconds must be an int")
        if self.finalize_reserve_seconds <= 0:
            raise JobSpecError("finalize_reserve_seconds must be positive")
        if self.finalize_reserve_seconds < MIN_RESERVE_SECONDS:
            raise JobSpecError(
                f"finalize_reserve_seconds must be at least "
                f"{MIN_RESERVE_SECONDS}s: the reserve has to cover writing "
                "the final checkpoint, fsyncing it, re-hashing it and writing "
                "the report, or the session cap can cut the job off with "
                "nothing persisted"
            )
        if self.finalize_reserve_seconds >= self.max_wall_seconds:
            raise JobSpecError(
                f"finalize_reserve_seconds ({self.finalize_reserve_seconds}s) "
                f"must be smaller than max_wall_seconds "
                f"({self.max_wall_seconds}s); otherwise the deadline is "
                "exhausted before any work runs"
            )
        budget = self.max_wall_seconds + self.finalize_reserve_seconds
        if budget > KAGGLE_SESSION_LIMIT_SECONDS:
            raise JobSpecError(
                f"max_wall + reserve ({budget}s) exceeds the Kaggle session "
                f"limit ({KAGGLE_SESSION_LIMIT_SECONDS}s); the session would "
                "be killed before outputs are persisted"
            )
        if not isinstance(self.checkpoint_every_seconds, int) or isinstance(
            self.checkpoint_every_seconds, bool
        ):
            raise JobSpecError("checkpoint_every_seconds must be an int")
        if self.checkpoint_every_seconds <= 0:
            raise JobSpecError("checkpoint_every_seconds must be positive")
        if self.checkpoint_every_seconds > self.max_wall_seconds // 2:
            raise JobSpecError(
                "checkpoint_every_seconds must be at most half of "
                "max_wall_seconds so an interrupted job can resume with "
                "bounded lost work"
            )
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise JobSpecError("seed must be an int")
        if self.seed < 0:
            raise JobSpecError("seed must be >= 0")
        if self.steps is not None and (
            not isinstance(self.steps, int)
            or isinstance(self.steps, bool)
            or self.steps <= 0
        ):
            raise JobSpecError("steps must be a positive int when given")
        if not isinstance(self.accelerator, str) or not self.accelerator.strip():
            raise JobSpecError("accelerator must be a non-empty string")
        if not isinstance(self.resume, bool):
            raise JobSpecError("resume must be a bool")
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise JobSpecError("mode must be a non-empty string")

    @property
    def is_resumable(self) -> bool:
        return bool(self.resume)


# --------------------------------------------------------------------------
# Deadline
# --------------------------------------------------------------------------


class Deadline:
    """Monotonic deadline with a finalization reserve."""

    def __init__(
        self,
        budget_seconds: float,
        reserve_seconds: float,
        clock: Callable[[], float] = time.monotonic,
        start: Optional[float] = None,
    ):
        if budget_seconds <= 0:
            raise ValueError("budget_seconds must be positive")
        self._clock = clock
        # ``start`` lets the caller anchor the budget at process start so
        # setup (clone, imports, dataset build) is spent from the same
        # budget the Kaggle session cap is derived from. Anchoring at
        # construction instead would add setup time *on top* of the budget
        # and let the server-side cap kill the session before finalize.
        self._start = clock() if start is None else float(start)
        if self._start > clock():
            raise ValueError("start must not be in the future")
        self._budget = float(budget_seconds)
        self._reserve = float(reserve_seconds)

    @property
    def elapsed(self) -> float:
        return max(0.0, self._clock() - self._start)

    @property
    def remaining(self) -> float:
        return max(0.0, self._budget - self.elapsed)

    def exhausted(self) -> bool:
        """True when the next step would eat into the finalization reserve."""
        return self.remaining <= self._reserve

    def checkpoint_due(self, last_checkpoint_elapsed: float, every: float) -> bool:
        return (self.elapsed - last_checkpoint_elapsed) >= every


# --------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CheckpointStore:
    """Atomic, verified checkpoint storage inside a single directory.

    A checkpoint becomes visible only after it is completely written and
    fsynced: the bytes go to a temporary file which is then renamed. An
    interrupted write can therefore never corrupt the previous
    checkpoint, which is what makes cross-session resume safe.
    """

    def __init__(self, directory: Path, keep: int = 3):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep = max(1, int(keep))

    def _path_for(self, step: int) -> Path:
        return self.directory / f"checkpoint-{step:08d}.json"

    def save(self, payload: Dict[str, Any], step: int) -> Dict[str, Any]:
        return self.save_with_writer(
            step,
            lambda path: path.write_bytes(
                json.dumps(payload, sort_keys=True).encode("utf-8")
            ),
            suffix=".json",
        )

    def save_with_writer(
        self,
        step: int,
        writer: Callable[[Path], None],
        *,
        suffix: str = ".json",
    ) -> Dict[str, Any]:
        """Persist a checkpoint atomically, whatever bytes the writer emits.

        ``writer`` receives a temporary path and must fully populate it.
        The file is fsynced, renamed into place, the directory fsynced,
        and the result re-read and hash-verified before returning.
        """
        target = self.directory / f"checkpoint-{step:08d}{suffix}"
        tmp = self.directory / f".tmp-{uuid.uuid4().hex}{suffix}"
        try:
            writer(tmp)
            with open(tmp, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp, target)
            _fsync_dir(self.directory)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

        entry = {
            "path": target.name,
            "step": step,
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self._verify_entry(entry)
        self._prune(keep_step=step)
        return entry

    def _verify_entry(self, entry: Dict[str, Any]) -> None:
        path = self.directory / entry["path"]
        if not path.exists():
            raise CheckpointError(f"checkpoint vanished after write: {path}")
        if path.stat().st_size != entry["bytes"]:
            raise CheckpointError(f"checkpoint size mismatch: {path}")
        if sha256_file(path) != entry["sha256"]:
            raise CheckpointError(f"checkpoint hash mismatch: {path}")

    def _prune(self, keep_step: int) -> None:
        candidates: List[Tuple[int, Path]] = []
        for path in self.directory.glob("checkpoint-*"):
            try:
                candidates.append((int(path.stem.split("-")[1]), path))
            except (IndexError, ValueError):  # pragma: no cover
                continue
        candidates.sort()
        for step, path in candidates[: -self.keep]:
            if step == keep_step:  # never prune the newest
                continue
            path.unlink(missing_ok=True)

    def latest(self) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Return (payload, manifest entry) for the newest intact checkpoint."""
        entries: List[Tuple[int, Path]] = []
        for path in self.directory.glob("checkpoint-*"):
            try:
                entries.append((int(path.stem.split("-")[1]), path))
            except (IndexError, ValueError):  # pragma: no cover
                continue
        for step, path in sorted(entries, reverse=True):
            payload: Optional[Dict[str, Any]] = None
            if path.suffix == ".json":
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
            return payload, {
                "path": path.name,
                "step": step,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        return None

    def verify_all(self) -> List[Dict[str, Any]]:
        results = []
        for path in sorted(self.directory.glob("checkpoint-*")):
            entry = {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "readable": True,
            }
            if path.suffix == ".json":
                try:
                    json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    entry["readable"] = False
            results.append(entry)
        return results


# --------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------


class JobState:
    """Minimal state machine; there is deliberately no idle/waiting state."""

    def __init__(self) -> None:
        self._status = "created"
        self.transitions: List[Tuple[str, float]] = []

    @property
    def status(self) -> str:
        return self._status

    def transition(self, new_status: str) -> None:
        if new_status not in ALLOWED_TRANSITIONS:
            raise JobSpecError(f"unknown status {new_status!r}")
        if new_status not in ALLOWED_TRANSITIONS[self._status]:
            raise JobSpecError(
                f"illegal lifecycle transition {self._status!r} -> "
                f"{new_status!r}"
            )
        self._status = new_status
        self.transitions.append((new_status, time.time()))

    @property
    def terminal(self) -> bool:
        return self._status in TERMINAL_STATUSES


class JobRuntime:
    """Runs one bounded job to a terminal state and then gets out of the way.

    ``step_fn(state)`` performs one unit of work and returns a progress
    dict which is checkpointed periodically. It signals completion by
    returning ``{"done": True, ...}``. Exceptions are captured as a
    failure; the final checkpoint and report are still written.

    The runtime never sleeps between steps and never waits for input, so
    the process exits as soon as the job stops being useful — which is
    what releases the GPU.
    """

    def __init__(
        self,
        spec: JobSpec,
        workdir: Path,
        *,
        clock: Callable[[], float] = time.monotonic,
        gpu_stats: Optional[Callable[[], Dict[str, Any]]] = None,
        install_signal_handlers: bool = True,
        keep_checkpoints: int = 3,
        checkpoint_writer: Optional[Callable[[Dict[str, Any], int], Dict[str, Any]]] = None,
        initial_progress: Optional[Dict[str, Any]] = None,
        started_at: Optional[float] = None,
    ):
        self.spec = spec
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.checkpoints = CheckpointStore(
            self.workdir / "checkpoints", keep=keep_checkpoints
        )
        self.state = JobState()
        self.deadline = Deadline(
            spec.max_wall_seconds,
            spec.finalize_reserve_seconds,
            clock=clock,
            start=started_at,
        )
        self._clock = clock
        self._gpu_stats = gpu_stats
        self._stop_signal: Optional[str] = None
        self._checkpoint_writer = checkpoint_writer
        self._initial_progress = dict(initial_progress or {})
        self._previous_handlers: Dict[int, Any] = {}
        if install_signal_handlers:
            self._install_signal_handlers()

    # -- cooperative cancellation --------------------------------------
    def _install_signal_handlers(self) -> None:
        def handler(signum, _frame):
            name = signal.Signals(signum).name
            if self._stop_signal is None:
                self._stop_signal = name

        for signum in (signal.SIGTERM, signal.SIGINT):
            try:
                self._previous_handlers[signum] = signal.signal(signum, handler)
            except (ValueError, OSError):  # pragma: no cover - non-main thread
                pass

    def _restore_signal_handlers(self) -> None:
        for signum, previous in self._previous_handlers.items():
            try:
                signal.signal(signum, previous)
            except (ValueError, OSError, TypeError):  # pragma: no cover
                pass
        self._previous_handlers.clear()

    def request_stop(self, reason: str = "external") -> None:
        self._stop_signal = reason

    # -- main loop ------------------------------------------------------
    def run(self, step_fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> Dict[str, Any]:
        spec = self.spec
        self.state.transition("running")
        started = time.time()
        setup_seconds = round(self.deadline.elapsed, 3)
        progress: Dict[str, Any] = {**{"step": 0}, **self._initial_progress}
        checkpoints: List[Dict[str, Any]] = []
        last_checkpoint_elapsed = 0.0
        status = "completed"
        error_text: Optional[str] = None

        resume_info = self._initial_progress.get("resume")

        try:
            while True:
                if self._stop_signal is not None:
                    status = "cancelled"
                    break
                if self.deadline.exhausted():
                    status = "timeout"
                    break
                result = step_fn(progress) or {}
                progress = {**progress, **result}
                if result.get("done"):
                    status = "completed"
                    break
                if self.deadline.checkpoint_due(
                    last_checkpoint_elapsed, spec.checkpoint_every_seconds
                ):
                    checkpoints.append(
                        self._save_checkpoint(progress, int(progress.get("step", 0)))
                    )
                    last_checkpoint_elapsed = self.deadline.elapsed
        except BaseException as exc:  # noqa: BLE001 - must still finalize
            status = "failed"
            error_text = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
        finally:
            finalize_started = self.deadline.elapsed
            report = self._finalize(
                status=status,
                progress=progress,
                checkpoints=checkpoints,
                started=started,
                error_text=error_text,
                resume_info=resume_info,
                setup_seconds=setup_seconds,
                work_seconds=round(finalize_started, 3),
            )
            self._restore_signal_handlers()
        return report

    def _save_checkpoint(self, progress: Dict[str, Any], step: int) -> Dict[str, Any]:
        payload = {"progress": progress, "job_id": self.spec.job_id}
        if self._checkpoint_writer is not None:
            return self._checkpoint_writer(payload, step)
        return self.checkpoints.save(payload, step)

    # -- termination ----------------------------------------------------
    def _finalize(
        self,
        *,
        status: str,
        progress: Dict[str, Any],
        checkpoints: List[Dict[str, Any]],
        started: float,
        error_text: Optional[str],
        resume_info: Optional[Dict[str, Any]],
        setup_seconds: float = 0.0,
        work_seconds: float = 0.0,
    ) -> Dict[str, Any]:
        """Persist checkpoint, verify it, then write the report.

        The order is the guarantee: a report on disk implies a verified,
        durably fsynced checkpoint. Exceptions bubble up (and the job is
        recorded as failed) rather than exiting with unsaved progress.
        """
        self.state.transition(status)
        finalize_t0 = self.deadline.elapsed
        final_entry = self._save_checkpoint(
            {**progress, "final": True}, int(progress.get("step", 0))
        )
        checkpoints.append(final_entry)
        verification = self.checkpoints.verify_all()
        broken = [entry["path"] for entry in verification if not entry["readable"]]

        finished = time.time()
        report: Dict[str, Any] = {
            "job_id": self.spec.job_id,
            "spec": self.spec.to_dict(),
            "status": status,
            "terminal": True,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(finished)),
            "wall_seconds": round(finished - started, 3),
            "budget_seconds": self.spec.max_wall_seconds,
            "finalize_reserve_seconds": self.spec.finalize_reserve_seconds,
            "steps_completed": int(progress.get("step", 0)),
            "checkpoints": checkpoints,
            "final_checkpoint": final_entry,
            "checkpoint_verification": {
                "all_readable": not broken,
                "broken": broken,
                "count": len(verification),
            },
            "persistence": {
                "verified": not broken and bool(final_entry),
                "final_checkpoint_sha256": final_entry["sha256"],
                "final_checkpoint_bytes": final_entry["bytes"],
            },
            "resume": resume_info,
            "timing": {
                "setup_seconds": setup_seconds,
                "work_seconds": work_seconds,
                "finalize_seconds": round(self.deadline.elapsed - finalize_t0, 3),
                # Positive means a single step overran and ate into the
                # reserve: the audit signal that the budget was too tight or
                # the reserve too small for one step.
                "budget_overshoot_seconds": round(
                    max(0.0, work_seconds - self.spec.max_wall_seconds), 3
                ),
            },
            "state_transitions": [s for s, _ in self.state.transitions],
            "idle_session_seconds": 0.0,
        }
        if self._gpu_stats is not None:
            try:
                report["resources"] = self._gpu_stats()
            except Exception as exc:  # noqa: BLE001 - diagnostics only
                report["resources"] = {"error": f"{type(exc).__name__}: {exc}"}
        report["gpu_seconds"] = float(report.get("resources", {}).get("gpu_seconds", 0.0))

        if error_text is not None:
            failure_path = self.workdir / "failure.txt"
            failure_path.write_text(error_text, encoding="utf-8")
            with open(failure_path, "rb") as handle:
                os.fsync(handle.fileno())
            report["failure_file"] = failure_path.name

        report_path = self.workdir / "job_report.json"
        tmp = report_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, report_path)
        _fsync_dir(self.workdir)
        return report


def choose_resume_checkpoint(
    directory: Path,
    *,
    job_id: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    read_meta: Optional[Callable[[Path], Dict[str, Any]]] = None,
) -> Tuple[Optional[Path], str]:
    """Pick a checkpoint that provably belongs to this job.

    A mounted dataset is untrusted input: it may hold a checkpoint from a
    different job, a different configuration, or a truncated file. Selection
    is therefore explicit, newest-first, and refuses rather than guesses:

    * when ``expected_sha256`` is given (the CI side knows exactly which
      checkpoint it published) only a byte-identical file is accepted;
    * otherwise ``read_meta(path)`` must report a matching ``job_id``;
    * every candidate is size/hash-checked by the caller before use.

    Returns ``(path, reason)``; ``path`` is None when nothing qualifies.
    """
    directory = Path(directory)
    candidates = sorted(
        (p for p in directory.glob("checkpoint-*") if p.is_file()),
        key=lambda p: _step_from_name(p.name),
        reverse=True,
    )
    if not candidates:
        return None, "no checkpoint files present"

    for candidate in candidates:
        digest = sha256_file(candidate)
        if expected_sha256:
            if digest == expected_sha256:
                return candidate, "sha256 matched the published checkpoint"
            continue
        if read_meta is not None:
            try:
                meta = read_meta(candidate) or {}
            except Exception as exc:  # noqa: BLE001 - untrusted file
                continue
            if job_id is not None and meta.get("job_id") != job_id:
                continue
            if not meta.get("fingerprint"):
                continue
            return candidate, "job_id and fingerprint recorded in the checkpoint"
        return candidate, "no identity constraint supplied"
    if expected_sha256:
        return None, "no checkpoint matched the published sha256"
    return None, "no checkpoint carried a matching job_id/fingerprint"


def _step_from_name(name: str) -> int:
    try:
        return int(name.split("-")[1].split(".")[0])
    except (IndexError, ValueError):  # pragma: no cover - odd filename
        return -1


def job_fingerprint(spec: JobSpec, extra: Optional[Dict[str, Any]] = None) -> str:
    """Stable hash of the reproducibility-relevant inputs."""
    payload = {"spec": spec.to_dict(), "extra": extra or {}}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def append_history(history: List[Dict[str, Any]], entry: Dict[str, Any], cap: int = 50) -> List[Dict[str, Any]]:
    """Keep the most recent ``cap`` entries (bounded report size)."""
    history = list(history or [])
    history.append(entry)
    return history[-max(1, int(cap)):]


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def summarize_registry(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate job records for status reporting."""
    records = list(records)
    by_status: Dict[str, int] = {}
    gpu_seconds = 0.0
    wall_seconds = 0.0
    for record in records:
        status = record.get("status", "unknown")
        by_status[status] = by_status.get(status, 0) + 1
        gpu_seconds += float(record.get("gpu_seconds") or 0.0)
        wall_seconds += float(record.get("wall_seconds") or 0.0)
    return {
        "jobs": len(records),
        "by_status": by_status,
        "total_gpu_seconds": round(gpu_seconds, 3),
        "total_gpu_hours": round(gpu_seconds / 3600.0, 4),
        "total_wall_seconds": round(wall_seconds, 3),
        "idle_gpu_seconds_between_jobs": 0,
        "latest": records[-1] if records else None,
    }
