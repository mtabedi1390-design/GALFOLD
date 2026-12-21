# KAGGLE GPU Runner Audit (GALFOLD-KAGGLE-001)

**Date:** 2026-12-21
**Scope:** `.github/workflows/kaggle-runner.yml`, `infra/kaggle/*`,
`scripts/kaggle/*`, `src/galfold/smoke.py`, `tests/test_kaggle_runner_tools.py`,
`tests/test_gpu_smoke.py`.
**Rule applied:** every claim below is either EXECUTED (tool output observed
in this repository) or explicitly labelled as plan/estimate.

## 1. Executive summary

The Kaggle runner merged in PR #15 had never executed end-to-end. This
mission repaired its control plane so that **a green workflow run now means
the remote kernel verifiably ran the exact pushed commit on a GPU and passed
its own diagnostics** — not merely that a push was accepted. All control
logic is unit-tested against mocked CLI outputs (41 tests, observed green).
The first real Kaggle runs are dispatched in this mission's verification
phase; their outcomes are recorded in §6.

## 2. Findings from the pre-existing runner (EXECUTED review)

| # | Finding | Evidence | Fix |
|---|---------|----------|-----|
| F-1 | `submit.json` contained `kernel_slug` (auto-generated name, not the documented authoritative id) alongside `id`; `build_payload.py` referenced an **old sample username** in its error message | files at `a05ae36` | `kernel_slug` removed; kernel id has exactly one source (`KAGGLE_KERNEL_ID` variable); error message de-identified |
| F-2 | Status handling was a single `kaggle kernels status` call: exit 0 alone could green the job while the remote run was still queued/running or had failed | workflow at `a05ae36` | bounded poll loop + `parse_kernel_status.py` + fail-closed terminal rules (§3) |
| F-3 | No download or verification of remote diagnostics (`runtime_report.json`, `run_manifest.json`, `failure.txt`) — GPU success was never proven | workflow at `a05ae36` | `verify_runtime_report.py` gates the job (§4) |
| F-4 | No pre-push backup of the existing target kernel; a blind push could overwrite user content | workflow at `a05ae36` | `kaggle kernels pull` runs before every push; `inspect` operation added (§5) |
| F-5 | `kaggle kernels pull` of the target kernel had **never been performed** — web-created kernels reject `push` until "Save & Run All" once in the web UI (Kaggle CLI docs) | mission constraint B | `inspect` operation runs first; push fails with an actionable message if pull fails |

## 3. Gate A — status handling (EXECUTED: code + tests)

`scripts/kaggle/parse_kernel_status.py` normalizes CLI output to
`{complete, error, cancelled, queued, running, unknown}`:

- Takes the **last dot-token**, lowercased: `KernelWorkerStatus.COMPLETE` →
  `complete`; handles the lowercase CLI spelling (`has status "complete"`);
- Keyword fallback (queued/running/completed/error/cancel…);
- CLI exit ≠ 0 ⇒ `error` (fail-closed: a failed status *call* never reads
  as success); unparseable output ⇒ `unknown`.

Workflow loop (`Wait for terminal remote state`): 45 polls × 45 s =
**33.75 min bounded wait**, job timeout 60 min.

| State observed | Action |
|---|---|
| `complete` | proceed to diagnostics verification |
| `error`, `cancelled` | collect logs + diagnostics best-effort, **fail the job** |
| `queued`, `running` | keep polling |
| `unknown` ×6 consecutive | **fail closed** (CLI output broken) |
| attempts exhausted | **fail** (timeout ≠ success) |

**EXECUTED test evidence:** `tests/test_kaggle_runner_tools.py` — 12 status
normalization cases (enum spelling, lowercase, exit-1, garbage, keyword
fallback), `pytest -q` green (§6 counts).

## 4. Gate A — download + verification (EXECUTED: code + tests)

`scripts/kaggle/verify_runtime_report.py` fails the job unless **all** of
hold:

1. `runtime_report.status == "passed"` (missing file ⇒ fail);
2. no `failure.txt` artifact present;
3. `run_manifest.commit == requested commit == report.checked_out_commit`
   (40-hex) — this is also the **stale-run guard**: if a previous run's
   `COMPLETE` was read by mistake, its report carries a different commit and
   verification fails;
4. `repository_checkout == "verified"`;
5. `source_compile == "passed"` when required by mode
   (`runtime_smoke`, `compile`, `gpu_smoke`);
6. `cuda_available == true`, `gpu_count >= 1`, GPU name + memory reported;
7. `torch_version` present;
8. for `gpu_smoke` mode, downloaded `gpu_smoke.json` has `passed == true`
   (checked in the workflow step).

Exit codes: 0 verified, 1 verification failed, 2 usage error. Output is a
machine-readable JSON summary (never contains credentials).

## 5. Gate B — kernel backup before first push (EXECUTED: operation added; run dispatched in §6)

- Every `submit` first runs `kaggle kernels pull "$KAGGLE_KERNEL_ID" -p … -m`;
  a pull failure aborts before any push (web-created-kernel case, F-5).
- `workflow_dispatch` gains an **`inspect`** operation: pull + summarize only,
  no push.
- **Public-repository policy:** logs and artifacts of this public repo are
  visible to anyone, so only a *structural* summary of the pulled kernel is
  emitted (`scripts/kaggle/summarize_kernel_backup.py`): file names, sizes,
  SHA-256 hashes, kernel type/title/privacy, line/cell counts. **Notebook
  source is never printed or uploaded.** If inspection shows the target
  kernel holds meaningful content, pushing requires explicit user
  authorization — that decision is made before `submit` is dispatched.

## 6. EXECUTED test evidence (local, this mission)

| Command | Result |
|---|---|
| `pytest tests/test_kaggle_runner_tools.py tests/test_gpu_smoke.py -q` | **41 passed, 1 skipped** (CUDA-only case skipped on CPU sandbox) |
| `pytest -q` (full suite) | **211 passed, 3 skipped** |
| `python -m compileall -q src scripts infra/kaggle` | OK |
| YAML parse of `kaggle-runner.yml` | valid; 10 steps; inputs `operation`, `git_ref`, `run_mode` |
| `src/galfold/smoke.py` CPU path | executed by tests: real `training_objective` + one Adam step, `passed: true` written to JSON |

The skipped tests are the CUDA-only assertions (no GPU in this sandbox) —
they execute for the first time inside the Kaggle kernel.

## 7. Remote-run status (OBSERVED)

Kernel identity changed during the mission: the pre-existing placeholder
`notebookdebd2d8a4b` disappeared (404 `GetKernel`) and the pushed payload now
lives under the title-derived slug `galfold-remote-gpu-runner`. Confirmed by
matching the remote `code_sha256`
(`f01137d37230b706ca281459875201f1459ed9994ed5925a5cce827d508cf73d`) against a
locally rebuilt copy of the same commit's payload.

| Run | Operation | Outcome |
|---|---|---|
| `50861901016` | `inspect` | **success** — Gate B structural backup of the then-existing kernel |
| `50862156853` | `submit` (`runtime_smoke`) | push succeeded; polling hit the vanished slug, failed closed |
| `50863011091` | `submit` (`runtime_smoke`) | failed at pre-push pull (404) — refused to push |
| `50863556341` | `inspect` | probes only (by design) — established the slug relocation |
| `50864545294` | `inspect` | probes only; remote status `COMPLETE`, code hash matched |
| `50876527558` | `collect` | **success** — diagnostics downloaded and verified |
| `50876832254` | `collect` | **success** — same, plus diagnostic file contents as notices |

### 7.1 Verified remote evidence (run `50876832254`, expected commit pinned)

`verify_runtime_report.py` output (workflow re-emits it as a notice):

```json
{"passed":true,"reasons":[],
 "requested_commit":"79425fa76499b4c7e9a571e68539291a85da64e7",
 "checked_out_commit":"79425fa76499b4c7e9a571e68539291a85da64e7",
 "cuda_available":true,"gpu_count":2,
 "gpus":[{"index":0,"name":"Tesla T4","total_memory_gib":14.56,"multiprocessor_count":40},
         {"index":1,"name":"Tesla T4","total_memory_gib":14.56,"multiprocessor_count":40}],
 "repository_checkout":"verified","source_compile":"passed",
 "torch_version":"2.11.0+cu130","torch_cuda_build":"13.0",
 "python":"3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]",
 "cpu_count":4,"ram_gib":31.35,"status":"passed"}
```

`run_manifest.json`:

```json
{"repository":"https://github.com/mtabedi1390-design/GALFOLD.git",
 "commit":"79425fa76499b4c7e9a571e68539291a85da64e7","mode":"runtime_smoke",
 "accelerator":"NvidiaTeslaT4","enable_gpu":true}
```

Remote kernel log confirms the exact-SHA sequence:
`git fetch --depth 1 origin 79425fa…` → `git checkout --detach FETCH_HEAD`
(`HEAD is now at 79425fa`) → `python3 -m compileall -q src` (no output, exit 0);
report written at `2026-12-21T17:50:22Z`.

**Scope caveat (important):** `runtime_smoke` mode runs `compileall` only. It
proves GPU *allocation*, CUDA availability, exact-commit checkout and source
compilation — it does **not** execute the model path. The functional smoke
(`training_objective` + one Adam step on the GPU, producing `gpu_smoke.json`,
including `loss_components` and `step_wall_time_s`) is the separate `gpu_smoke`
mode and has **not** been run yet. No GPU tensor math has been observed.

## 8. What this audit does NOT claim

- §7 records observed runs. What remains unobserved is GPU *compute*: no
  `gpu_smoke` mode run has executed, so nothing here demonstrates the model
  path running on a T4.
- Local CPU tests are software verification, not scientific validation and
  not proof of GPU execution — GPU proof comes only from
  `verify_runtime_report.py` output inside a green workflow run.
- No credential was requested, printed, or stored locally; all Kaggle API
  interaction happens inside GitHub Actions using the existing
  `KAGGLE_API_TOKEN` secret.
