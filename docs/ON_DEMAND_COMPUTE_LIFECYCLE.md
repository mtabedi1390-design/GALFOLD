# On-Demand Compute Lifecycle (GALFOLD)

Status: implemented and locally verified. One remote GPU job has **not** been
executed under this layer yet — see §7 for the exact split between what is
executed evidence and what is planned.

Objective: the GPU exists only while a bounded job is running. This layer
removes idle sessions, idle notebooks, idle workers and long-lived polling
processes — it does **not** make computation quota-free. Every GPU minute a
job uses is a GPU minute spent against the account's weekly quota.

## 1. What Kaggle actually does (inspected, not assumed)

Checked against Kaggle's documentation, the Kaggle CLI source (v2.2.5, the
version this repo pins), and our own observed kernel runs.

| Question | Observed behaviour | Consequence for this design |
|---|---|---|
| Does a pushed kernel keep a GPU idle? | No. `kaggle kernels push` starts a **batch** session: it runs the script top to bottom and the session ends when the script ends. Batch sessions are not subject to the interactive idle timeout. | A batch push *is* the on-demand primitive. No session is kept open between jobs. |
| Does an interactive session hold the GPU? | Yes — an interactive session counts against quota while it is open, and stops only after an idle timeout (docs say 20 min; the GPU-tips page says 60). | GALFOLD never creates interactive sessions. Nothing in this repo opens a notebook editor session. |
| Is there a server-side time cap I can use? | Yes. `kernels push --timeout N` sets `session_timeout_seconds` on the save-kernel request (verified in the CLI source: `request.session_timeout_seconds = int(timeout)`). A CPU/GPU session is otherwise cut off at 12 h. | The workflow derives `--timeout` from the job spec's hard cap, so Kaggle itself terminates the session even if our waiter dies. |
| Where do outputs survive? | Only `/kaggle/working` (20 GB) is persisted with the version. Everything else is scratch and disappears with the session. | Checkpoints and reports are written only under `/kaggle/working`. |
| Can I push extra files (e.g. a checkpoint) with the kernel? | No. `push` reads only the code file and sends its text; other files in the folder are ignored (verified in the CLI source). | Resume cannot ride along with the push. It must use Kaggle data plumbing (§5). |
| How do I know the script ended? | Status can lag: the kernel status may read RUNNING for minutes after the script finished. The log shows `[NbConvertApp] Converting notebook … to html` / `Writing … __results__.html` when the script is done and Kaggle is saving. | The waiter treats the terminal status as authoritative but bounded, and the kernel enforces its own deadline from inside. |
| What are the ceilings? | 12 h per CPU/GPU session, 20 GB saved disk, ~30 h/week GPU quota (resets weekly; sometimes higher), 2× Tesla T4, possible queue at busy times. | The spec validation refuses any job whose budget cannot finalize inside 12 h (§3). |

The important correction to the premise: a Kaggle GPU session that has
finished is already released — the platform does not bill an idle finished
batch session. The idle consumption this layer removes is the one we could
create ourselves: interactive sessions, scheduled re-runs, keep-alive
polling, and retry loops that hold a session open while nothing progresses.

## 2. Lifecycle

```
        explicit dispatch (workflow_dispatch, operation=job)
                              │
                       validate spec ──► refuse if unbounded
                              │
                    build payload + push  ──► GPU allocated here
                              │
                    kernel runs bounded work
                              │  checkpoint every N s (atomic + fsync)
                              │  self-deadline: max_wall_seconds
                              ▼
        ┌──────────── terminal: completed │ timeout │ cancelled │ failed
        │             (final checkpoint → verify hash → write report)
        │                              │
        │                     process exits ⇒ session ends ⇒ GPU released
        ▼
   waiter downloads outputs, verifies persistence, records the job, exits
```

There is no state in which GALFOLD holds a GPU without work in flight.

## 3. Bounds (enforced, not advisory)

`src/galfold/job_runtime.py` — `JobSpec.validate()` refuses:

- `max_wall_seconds < 30` (a job that short does not justify a GPU session);
- `finalize_reserve_seconds < 30` (the reserve must cover checkpoint write +
  fsync + re-hash + report) or `>= max_wall_seconds` (no working time left);
- a budget anchored anywhere other than process start: the runtime takes
  `started_at`, so clone/import/dataset setup is spent from the same budget
  the Kaggle session cap is derived from;
- `max_wall + finalize_reserve > 12 h` (Kaggle would kill the session before
  outputs are persisted);
- `checkpoint_every_seconds > max_wall / 2` (bounded work-at-risk);
- unknown keys, malformed `job_id`, non-integer budgets, non-boolean resume.

`scripts/kaggle/job_lifecycle.py plan` emits the resolved bounds, and the
workflow sets `KERNEL_RUN_TIMEOUT_SECONDS` and the poll budget **from the
spec** rather than from a hardcoded constant, so the server-side cap and the
client-side wait can never disagree with the job's own deadline.

## 4. Persistence before termination

Termination order is the safety-critical part and is enforced in
`JobRuntime._finalize`:

1. write the final checkpoint (temp file → `fsync` → `rename` → `fsync` dir);
2. re-read it and compare size + SHA-256 (`CheckpointError` on mismatch);
3. only then write `job_report.json` (also fsync + rename);
4. the process returns and exits.

So a report on disk implies a verified checkpoint on disk. A failed write
leaves the previous checkpoint intact — an interrupted write can never
destroy the checkpoint you would have resumed from.

`scripts/kaggle/verify_job_artifacts.py` re-checks that promise from
outside the kernel: it requires the report, re-hashes every referenced
checkpoint against the recorded bytes/SHA-256, requires the report's own
`persistence.verified`, checks the commit, and requires `failure.txt` exactly
when the status is `failed`. A timeout or cancellation still counts as
persisted-but-incomplete; a missing or corrupt checkpoint does not.

## 5. Resume

A resumed job restores model weights, optimizer state, step counter and RNG
state, then continues from the checkpointed step instead of restarting.

Mechanism (Kaggle-native, no new framework): a checkpoint dataset. The
workflow downloads the previous run's `/kaggle/working` output, publishes the
checkpoint files as a Kaggle dataset version, and lists that dataset in
`dataset_sources`; inside the kernel the runner looks for `checkpoint-*`
under `/kaggle/input` (`find_mounted_checkpoints`) and restores the newest
one. `job_lifecycle.py resume-plan` decides whether a resume is allowed at
all: only a **verified** checkpoint from a `timeout`/`cancelled`/`failed`
attempt qualifies.

Selection is explicit because a mounted dataset is untrusted input:
`choose_resume_checkpoint()` accepts a checkpoint only if its SHA-256 matches
the one the CI side published, or its recorded `job_id` **and** fingerprint
(spec + commit + dataset config) match this job. CUDA RNG state is stored and
restored too, so a resumed job continues the same random stream on GPU.

**Status: implemented, not yet exercised against a real Kaggle dataset
version.** Locally, resume is covered by tests (restored step, no restart
from zero, foreign/mismatched checkpoints refused).
See `docs/LIFECYCLE_AUDIT.md` for the failure-mode review.

### 5.1 Resume identity (implemented, validated locally on CPU)

Two situations are kept distinct, because conflating them is how a
"resume" silently becomes a restart:

| | `recovery` | `continuation` |
|---|---|---|
| source attempt | `timeout` / `cancelled` / `failed` | `completed` |
| authorisation | implied by the lost work | explicit `continue_from_completed` |
| target | the interrupted target | a **new** target, strictly greater |

The request (`ResumeRequest`) is explicit and validated: `source_sha256`,
`source_fingerprint`, `source_job_id`, `source_step`, `source_status`,
optional `source_run_id` / `source_commit` / `dataset_handle` /
`checkpoint_filename`. Unknown keys are rejected; nothing is discovered
from the environment.

Three identities are separated so that an operational change does not
invalidate a checkpoint:

* **compatibility fingerprint** — model architecture+config, objective,
  optimizer type+hyperparameters, dataset config+seed, scientific source
  hash, compatibility-relevant environment. Changing target steps or the
  wall budget leaves it untouched; changing architecture, objective,
  optimizer, dataset or science code changes it and forces a refusal.
* **execution fingerprint** — this attempt's bounds (steps, wall, seed).
* **provenance** — repository, commit, workflow run id.

Selection verifies, in order: exact SHA-256, compatibility fingerprint,
provenance job id, readability, model+optimizer+step structure. A
non-empty fingerprint is not a match; only equality counts. With
`policy=required` any failure is terminal (exit 1, `failure.txt` and a
`job_report.json` marked `refused: true`, `steps_completed: 0`), and an
unauthorised plan (wrong mode for the source status, or a target at/below
the checkpoint step) is a configuration error (exit 2). Neither path
trains.

## 6. Reporting

`job_report.json` (from inside the kernel) and `job_lifecycle.py report`
(from the registry) provide:

- status (`completed` / `timeout` / `cancelled` / `failed`) and terminal flag;
- wall seconds, GPU seconds, steps completed, peak GPU memory if CUDA;
- every checkpoint with path, bytes, SHA-256 and creation time;
- the final checkpoint and whether persistence was verified;
- the commit, spec fingerprint, dataset/model config and library versions
  (reproducibility);
- `idle_session_seconds: 0` and `idle_gpu_seconds_between_jobs: 0` — both
  are structural zeros, not measured claims: nothing in the design can hold a
  session between jobs.

## 7. Executed vs planned

### 7.1 Executed and observed (local, CPU — no GPU, no Kaggle run)

The built payload was executed end-to-end against the audited commit: the
runner cloned the repository at that exact commit, ran the real model path,
wrote checkpoints and the report, and `verify_job_artifacts.py` verified the
artifacts. Each run below is one process: it starts, works, persists, and
exits.

| Scenario | Spec | Observed |
|---|---|---|
| Bounded completion | `steps=4`, 90 s budget, 30 s reserve | `status=completed`, 4 steps, `setup_seconds=3.124` (clone+imports, inside the budget), `work_seconds=3.172`, `finalize_seconds=0.009`, verifier `passed: true` |
| Self-deadline | no step limit, 60 s budget, 30 s reserve, 10 s cadence | work stopped at **30.009 s** = budget − reserve, `status=timeout`, **3 checkpoints** on cadence (2656 steps), whole process alive 31 s, `budget_overshoot_seconds=0.0`, final checkpoint verified |
| Resume (identity match) | previous checkpoints mounted read-only | `resume selection: job_id and fingerprint recorded`, resumed at step 2656 → completed 2900; `resume.sha256` recorded |
| Resume (foreign checkpoint) | same mount, different `job_id` | `resume selection: no checkpoint carried a matching job_id/fingerprint`, ran from step 0 instead of adopting it |

Registry reporting over those runs: statuses by type, `total_gpu_seconds`,
`idle_gpu_seconds_between_jobs: 0`; `resume-plan` returns the verified
checkpoint of the incomplete attempt.

Test suite: **278 passed, 3 skipped** locally, and the CI matrix
(Python 3.10 / 3.11 / 3.12) is green.

### 7.2 Defects found *by* executing it

Executing the payload rather than only unit-testing it caught three real
defects, all fixed: the runner imported project code before the pinned
checkout existed; a spec whose finalization reserve exceeded its budget
exhausted the deadline before the first step (now refused by validation); and
an empty model config defaulted to `out_vox=32` against a `D=16` dataset,
which blew up inside the spatial loss (now derived from the dataset and
mismatches refused).

The audit (`docs/LIFECYCLE_AUDIT.md`) then found three more by inspection:
the budget was anchored after setup instead of at process start; the
finalization reserve had no floor; and resume accepted any mounted
checkpoint regardless of which job it belonged to. All three are fixed and
covered by tests.

Also removed: the workflow's `push:` trigger on `infra/kaggle/requests/**`.
It could start a real GPU session as a side effect of committing a file —
precisely the accidental consumption this layer exists to prevent. The
workflow is now `workflow_dispatch`-only, asserted by a test.

### 7.2b Prepared but NOT launched: the `bounded_probe` dispatch

`infra/kaggle/jobs/bounded_probe.json` is the minimal remote validation:
4 steps (completes rather than timing out), 90 s budget, 30 s reserve, 30 s
checkpoint cadence, session cap 120 s, resume enabled. It is prepared and
validated — **it has not been dispatched.** The command, for when it is
authorized:

```
gh workflow run kaggle-runner.yml --ref <branch> \
  -f operation=job -f job_spec=infra/kaggle/jobs/bounded_probe.json
```

What a green run would prove, and what it would not:

- proves: the job path works on Kaggle (push → GPU allocate → real model
  steps on a T4 → checkpoint/report into `/kaggle/working` → session ends),
  the spec-derived `--timeout` is accepted, the persistence gate passes on
  real downloaded artifacts;
- does not prove: cross-session resume via a published checkpoint dataset
  (that needs a second dispatch), throughput, or any scientific result;
- costs: roughly 2 minutes of the weekly GPU quota.

### 7.2c FIRST REMOTE GPU JOB — executed and observed

Dispatch `operation=job`, workflow run `50895461445`, commit
`84e7331653d519f0ffab7bb34adafaec31c97331`, spec
`infra/kaggle/jobs/bounded_probe.json`. The workflow was green end-to-end:
plan → push → terminal poll → download → job-persistence gate.

Observed from remote evidence (kernel log, `job_report.json`,
`runtime_report.json`, verifier output):

| Aspect | Observed |
|---|---|
| Terminal status | `KernelWorkerStatus.COMPLETE` after 2 polls |
| Commit | kernel log `git fetch --depth 1 origin 84e7331…` → `HEAD is now at 84e7331`; report `commit=84e7331653d519f0ffab7bb34adafaec31c97331` |
| Device | `device: cuda`, `cuda_available: true`, `gpu_count: 2`, GPU name `Tesla T4` |
| Stack | torch `2.11.0+cu130`, CUDA build `13.0`, python `3.13.16`, run type `Batch` |
| Optimization | 4 steps, per-step totals 10.750416 / 10.895945 / 10.880222 / 10.822035 |
| Final components | `kl 0.009346`, `mass_huber 2.008773`, `projection_mse 0.984828`, `spatial_nll 8.320755`, `total 10.822035` |
| Peak GPU memory | allocated 18.77 MiB, reserved 24.0 MiB |
| Timing | setup 12.155 s, work 15.646 s, finalize 0.03 s, overshoot 0.0 (budget 90 s, reserve 30 s) |
| GPU seconds | 3.522 |
| Checkpoint | `checkpoint-00000004.pt`, 189 927 B, sha256 `09cec837…c82ecbca`, `persistence.verified: true` |
| Verifier | `passed: true` on the runner (job gate) and again on `collect` (gate re-run on the downloaded files) |
| Termination | log `exiting now; the session and its GPU are released on exit`; status COMPLETE |

Two things this run does **not** establish: per-GPU VRAM total (not recorded
in this report — the compile-only run's 14.56 GiB figure belongs to a
different evidence class), and that optimizer updates changed the weights
(the code path calls `backward()` + `optimizer.step()` every step and any
failure aborts, but no parameter delta was measured).

### 7.2d Checkpoint publication (implemented and tested with a mocked CLI)

`scripts/kaggle/checkpoint_dataset.py` stages a checkpoint + manifest +
private dataset metadata, publishes with `datasets create` (first time) or
`datasets version -m`, and verifies by **re-downloading the version and
re-hashing the bytes**. The CLI sends `is_private = not public` and
`public` defaults to False, so publication is private unless `--public` is
passed — this layer never passes it.

Manifest fields: schema, checkpoint filename, byte size, SHA-256,
compatibility fingerprint, source (workflow run id, commit, job id, step),
training metadata (model / dataset / optimizer config), dataset handle,
creation time, `private: true`.

Workflow: `operation=publish-checkpoint` downloads the source run's outputs,
refuses if the downloaded SHA does not match the requested one, cross-checks
`job_report.json` (fingerprint and step) when present, stages, publishes and
verifies. **Publishing requires `confirm_publish=yes`; anything else is a
dry run.** The dataset handle comes from the repository variable
`GALFOLD_CHECKPOINT_DATASET` (or the input), never a hardcoded slug.

Mounting: `operation=job` with `resume_mode` set builds the request through
`job_lifecycle.py continuation-plan`, appends the handle to
`dataset_sources` in the payload's kernel metadata, and passes the request
into `RUN_CONFIG.resume`. The kernel finds the checkpoint under
`/kaggle/input` and applies the strict checks above.

### 7.2e Evidence: two sessions on one checkpoint (local CPU, no GPU)

`tests/test_job_runner_end_to_end.py` executes `infra/kaggle/job_runner.py`
twice in separate processes, stubbing only the git clone:

| check | observed |
|---|---|
| session 1 | `completed`, 4 steps, `checkpoint-00000004.pt` written and hash-verified |
| session 2 selection | sha256 + fingerprint + provenance + readability + structure all verified |
| restored state | step 4, optimizer step counters `{4}` (restored, not recreated) |
| continuation | step 4 → 5 → 6; `step_advance {from: 4, to: 5}` |
| first resumed update | L2 delta > 0, max-abs > 0, 30 tensors changed, `finite: true` |
| new checkpoint | step 6, optimizer step counters `{6}`, fingerprint unchanged |
| timing | `setup + work + finalize = wall`, `consistent: true` |
| wrong SHA / wrong fingerprint / wrong job id | exit 1, `refused: true`, 0 steps, no checkpoint |
| missing mount, recovery-on-completed, target==source | exit 1/2, 0 steps |

This is CPU software verification. It does **not** demonstrate GPU
execution, and no dataset version has been published.

### 7.3 Not executed — planned only

- ~~A remote GPU job under this layer~~ — executed: see §7.2c.
- A real checkpoint **dataset version** and a real cross-session resume
  through `/kaggle/input`: implemented and locally verified (§7.2d/§7.2e),
  but **no version has been created and no second GPU session has run**.
- The workflow's job path on GitHub's runners (plan step, spec-derived
  `--timeout`, persistence gate).

Those remain software-verification claims. Nothing here demonstrates GPU
compute, training quality, or speed — the functional GPU model-path run
(`gpu_smoke`) is still the outstanding item, and a `job` dispatch would now
be the way to exercise both at once.
