# Lifecycle Audit — deadline, persistence, failure handling, resume

Scope: `src/galfold/job_runtime.py`, `infra/kaggle/job_runner.py`,
`scripts/kaggle/{job_lifecycle,verify_job_artifacts,build_payload}.py`, and the
`operation=job` path in `.github/workflows/kaggle-runner.yml`.

Method: for each area, enumerate the ways the guarantee can break, check what
the code actually does, and fix what does not hold. Findings marked
**FIXED** were real defects found by this audit; each has a regression test.

Verdict: the four properties hold under local execution. Two properties are
only testable against Kaggle itself and remain **unverified remotely** (§5).

## 1. Deadline enforcement

| Failure mode | Status | Evidence / fix |
|---|---|---|
| Budget measured from the wrong instant, so setup time is added *on top* of the budget and Kaggle's session cap kills the run before finalize | **FIXED** | The budget is now anchored at process start (`PROCESS_START`, `JobRuntime(started_at=...)`). Previously the clock started when `JobRuntime` was constructed — i.e. *after* the clone, imports and dataset build. With `--timeout = budget + reserve`, 60 s of setup could push the session past its cap. Tests: `test_setup_time_is_spent_from_the_budget`, `test_slow_setup_skips_work_but_still_persists`. |
| A step overruns and eats the reserve, leaving nothing for the final write | **Partly inherent, now observable** | A single in-flight step cannot be interrupted safely. The report records `timing.budget_overshoot_seconds` so a tight budget shows up as data instead of a silent truncation. Rule for spec authors: one step must be shorter than the reserve. |
| Reserve too small to write + fsync + re-hash the checkpoint and report | **FIXED** | Validation now requires `finalize_reserve_seconds >= 30` (`MIN_RESERVE_SECONDS`), on top of the existing `reserve < budget` and `budget + reserve <= 12 h` rules. Test: `test_rejects_reserve_below_the_finalization_floor`. |
| Clock jumps (NTP, suspend) move the deadline | OK | `time.monotonic()` throughout. |
| The waiter dies, so nothing terminates the session | OK | Kaggle's own `--timeout` (derived from the spec's hard cap) bounds the session; the kernel also checks its deadline between steps. Two independent stoppers. |
| Poll budget shorter than the job, workflow gives up while the job runs | OK | The workflow computes `POLL_MAX_ATTEMPTS` from `hard_cap + 300 s`, and a timeout in the waiter is annotated as "kernel self-terminates" rather than treated as success. |

## 2. Atomic checkpoint persistence

| Failure mode | Status | Evidence / fix |
|---|---|---|
| A reader sees a half-written checkpoint | OK | Write to `.tmp-<uuid>` → `fsync` → `os.replace` → `fsync` directory. Test: `test_save_is_atomic_and_verified`. |
| A crash mid-write destroys the previous good checkpoint | OK | The temp file is separate; the rename is atomic; `test_failed_write_leaves_previous_checkpoint_intact` asserts the old checkpoint survives a writer that raises and leaves a partial file, and that no `.tmp-*` file is left behind. |
| Truncated/corrupt file is accepted later | OK | `save_with_writer` re-hashes immediately after the rename (`_verify_entry`); `verify_all` re-reads; corrupt JSON is treated as absent (`test_corrupt_checkpoint_is_rejected_on_read`). |
| Report written before the data it references | OK | `_finalize` order is checkpoint → verify → report. A report on disk therefore implies a verified checkpoint (`test_report_implies_verified_checkpoint`). |
| Report is itself truncated | OK | Written via temp file + `fsync` + rename + directory `fsync`. |
| Pruning deletes the checkpoint a resume needs | OK-ish | Keeps the newest 3 and never prunes the checkpoint just written (`test_pruning_keeps_newest`); latest-intact selection means a pruned file cannot be "half referenced". |
| Downloaded artifacts tampered with in transit | OK | `verify_job_artifacts.py` re-hashes every referenced checkpoint against the recorded bytes/SHA-256 outside the kernel (`test_tampered_checkpoint_fails`). |

## 3. Failure handling

| Failure mode | Status | Evidence / fix |
|---|---|---|
| An exception in the step loses all progress | OK | `run()` catches `BaseException`, records `status=failed`, still checkpoints and writes `failure.txt` + report (`test_failure_records_failure_file_and_keeps_checkpoint`). |
| A failure exits 0, hidden by Kaggle's "COMPLETE" | OK | `run_job()` returns 1 on `failed`, 0 on `completed/timeout/cancelled`; the verifier independently requires `failure.txt` iff status is `failed`, and pushes to the gate. |
| Failure inside finalize itself | OK | `main()` catches it, writes a minimal `job_report.json` with `persistence.verified = false`, which the workflow gate rejects. |
| Signals (SIGTERM/SIGINT) kill the job without outputs | OK | Cooperative handler sets a stop flag; the loop exits with `status=cancelled` and still finalizes (`test_cooperative_stop_reports_cancelled`). |
| A "successful" report from a stale run greens a new job | OK | The workflow pins `--expected-commit`, and the verifier compares it with the report's commit (`test_commit_mismatch_fails`). |

## 4. Resume integrity

This was the weakest area: a mounted dataset is untrusted input.

| Failure mode | Status | Evidence / fix |
|---|---|---|
| Resuming from a checkpoint belonging to a **different job** | **FIXED** | `choose_resume_checkpoint()` requires a matching `job_id` and a recorded `fingerprint`, or an exact `expected_sha256` supplied by the CI side. Refuses rather than guesses. Tests: `test_foreign_job_id_is_refused`, `test_checkpoint_without_fingerprint_is_refused`, `test_expected_sha256_absent_means_no_resume`. |
| Resuming from a checkpoint whose config/commit differs (silent behaviour change) | **FIXED** | The fingerprint (spec + commit + dataset config) is stored in each checkpoint and re-checked after load; a mismatch aborts the resume. |
| Resuming from a truncated file | OK | `torch.load` failure is caught and the resume is skipped with a logged reason; unreadable candidates are skipped in favour of older intact ones (`test_unreadable_candidate_is_skipped`). |
| Non-deterministic continuation on GPU | **FIXED** | CUDA RNG state (`torch.cuda.get_rng_state_all()`) is now saved with each checkpoint and restored on resume; CPU RNG and optimizer state were already covered. |
| Resuming past the target step | **FIXED** | If `checkpoint.step >= spec.steps` the resume is refused instead of running one spurious step. |
| Resume silently succeeding on a *partially* restored state | OK | `load_state_dict` raises on key/shape mismatch, which lands in the same caught-and-skipped path; the log states the reason. |

## 5. What is NOT verified here

- **No `operation=job` dispatch has run.** Everything above is local
  execution plus unit tests. Kaggle-specific behaviour (queue delays, session
  cap enforcement, real dataset mount paths, `/kaggle/working` persistence)
  is inspected from docs/CLI source and has not been observed under this
  layer.
- The **checkpoint dataset publish** step (CI side) is specified but not
  implemented as a workflow step, so a real cross-session resume via
  `/kaggle/input` has not been performed. In-kernel mount *selection* is
  tested; the mount itself is not.
- Setup duration on Kaggle (~tens of seconds) is unknown here; the budget
  anchoring fix makes it *accounted for*, not measured.

## 6. Residual risks accepted

1. A single step longer than the reserve can still be cut off by the session
   cap. Mitigated by reporting overshoot; not solved.
2. `--timeout` is set from the spec by the workflow; if someone pushes the
   kernel by hand without it, the session falls back to Kaggle's 12 h cap and
   the kernel's own deadline is the only stopper.
3. Resume correctness is only as good as the fingerprint: a changed but
   unfingerprinted input (e.g. a different dataset revision) is not detected.
