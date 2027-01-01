# GALFOLD remote Kaggle runner

GitHub Actions is the control plane; a private Kaggle Kernel is the compute plane. The GitHub runner packages source and submits it. Training or other compute happens inside Kaggle.

## One-time account configuration

1. In Kaggle, generate an API token at <https://www.kaggle.com/settings/api>.
2. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret**. Add the token as `KAGGLE_API_TOKEN`. Do not commit it, put it in a notebook, or paste it into logs or chat.
3. Under **Variables**, add `KAGGLE_KERNEL_ID` with the value
   `your-kaggle-username/galfold-remote-gpu-runner` (any slug you own).
   This variable is the **single authoritative kernel identifier**: the
   workflow never embeds a slug, account name, or credential anywhere else.
4. Before the first push, run the `inspect` operation (next section): it
   pulls the target kernel through the official CLI so its content and type
   are known. A kernel created only in the web editor rejects `push` until
   you open it once and choose **Save & Run All**; the workflow aborts
   instead of overwriting blind if the pull fails.

Kaggle documents `KAGGLE_API_TOKEN` authentication and the `kernels push/status/logs/output` CLI commands:
- <https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md>
- <https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md>

## First run

After both GitHub Actions settings exist, open **Actions → GALFOLD Kaggle
GPU Runner → Run workflow** and choose `inspect` first: it pulls the target
kernel and prints a **structural summary only** (file names, sizes, SHA-256
hashes, kernel type, cell/line counts). This repository, its logs, and its
artifacts are public — notebook source is never printed or uploaded. If the
summary shows meaningful existing content, obtain explicit authorization
before overwriting it.

Then dispatch `submit`. The first run is a runtime smoke test, not model
training.

A run can also be requested by committing a harmless marker file under
`infra/kaggle/requests/`. The workflow then submits the exact Git commit
containing that marker. Request files must never contain credentials.

Operations:
- `inspect`: pull the existing kernel (backup check) and summarize it
  without pushing anything.
- `submit`: pull-then-package this source commit and push/run the private
  Kaggle kernel; bounded status polling; download and verify diagnostics.
- `status`: poll the latest kernel run to a terminal state (fails on
  error/cancelled/timeout).
- `collect`: download only runtime diagnostics and verify them.

Optional `run_mode` input overrides the runtime mode for one `submit`
(`runtime_smoke`, `compile`, `project_import`, `pytest`, `gpu_smoke`).

### What a green run means

A green `submit` run requires **all** of: remote status reached
`KernelWorkerStatus.COMPLETE` within the bounded poll budget (45 × 45 s);
`runtime_report.json` + `run_manifest.json` downloaded; and
`scripts/kaggle/verify_runtime_report.py` confirmed the exact pushed
commit (`requested == checked_out == manifest commit`), a verified
checkout, compilation (for smoke modes), `cuda_available=true`,
`gpu_count>=1`, and no `failure.txt`. Terminal failure, cancelled runs,
timeouts, and unparseable status output all fail the job. A successful
local push alone never greens the run.

## Runtime modes

`infra/kaggle/submit.json` defaults to `runtime_smoke`. The runner checks CUDA availability, GPU model and memory, CPU/RAM/disk, checks out the exact GALFOLD commit, then compiles `src/`.

Supported modes:
- `runtime_smoke`: hardware diagnostics and source compilation.
- `compile`: source compilation after hardware diagnostics.
- `project_import`: install the package and verify `import galfold`.
- `pytest`: install the package and run pytest.
- `gpu_smoke`: compile, then execute `python -m galfold.smoke` on CUDA —
  a real `training_objective` + one Adam step through
  `MultiviewCVAE3D` with machine-readable results (`gpu_smoke.json`)
  that the workflow verifies (`passed == true`).

This bootstrap does not invent a model-training command. A training entrypoint should be connected only after its data contract and invocation are verified.

## Data and security

- No TNG data, TNG API key, model checkpoint, or other private data is copied into GitHub.
- `dataset_sources` is empty by default.
- For authorized TNG API access from the Kaggle kernel, add `TNG_API_KEY` through Kaggle Notebook **Add-ons → Secrets** and retrieve it at runtime with `kaggle_secrets.UserSecretsClient`.
- Keep intrinsic PartType4 stellar mass, intrinsic mass projections, SKIRT radiative-transfer intensities, and telescope observations as distinct data products.
- Checkpoints and datasets must remain in Kaggle or move through a separately authenticated private storage route. The public GitHub Actions artifacts contain diagnostics only.

The default accelerator is `NvidiaTeslaT4` (Kaggle CLI documents this as the T4 ×2 pool). Actual allocation and quota remain controlled by Kaggle. A requested GPU run fails if PyTorch cannot see CUDA.

Diagnostics artifact: every run uploads `galfold-kaggle-diagnostics-<run id>`
(runtime report, manifest, failure diagnostics if any, kernel logs,
structural backup summary). It contains no credentials and no notebook
source. See `docs/KAGGLE_GPU_RUNNER_AUDIT.md` for the full control-plane
contract and test evidence.

## Direct TNG acquisition and real-data training (`tng-acquire.yml`)

The dedicated kernel `tahaabedi/galfold-geolift-hvae-pr-v2` acquires the TNG
cohort **itself** and trains in the same runtime; GitHub Actions never handles
the TNG key. Pushing a file under `infra/tng/requests/` (or
`infra/tng/lifecycle/submit.json`, or dispatching `operation=submit` with a
request file) **uploads** the profile for the exact
commit as a new kernel version **without running it**. The existing
`notebooktng` kernel is never touched, and the dedicated kernel is only ever
**updated in place** after the workflow proves, through the official CLI, that
the authenticated account owns it and that the pulled kernel is a private
python-script kernel with the expected handle (`CREATE_KERNEL=false`).

Prerequisite (one time, Kaggle web UI only): the notebook secret
`TNG_API_KEY` must be attached to the dedicated kernel (**Add-ons →
Secrets**). The kernel records only whether the secret is present.

A request (`cohort_size`, `seed`, `acquisition_workers`, optional overrides,
`expected_split`) is merged into `infra/kaggle/geolift_train_direct_tng.json`
by `scripts/kaggle/merge_request_config.py`; the base config carries the
profile. Key controls:

| key | meaning |
| --- | --- |
| `acquisition_workers`, `request_interval_s` | bounded parallel TNG requests and a process-wide lower bound between request starts |
| `storage_dtype` | on-disk dtype of the canonical float datasets (`float32` = raw TNG precision; readers upcast to float64) |
| `cohort_location` | `tmp` keeps the HDF5 cohort on the ephemeral disk (`/kaggle/tmp`, not part of the 20 GB saved output); every manifest, SHA-256 and validation result is saved as kernel output |
| `time_budget_s` | `null` derives the training budget from `kernel_run_timeout_seconds` minus the measured acquisition time and `kernel_reserve_s`; a number is an upper bound |
| `budget_from_throughput` | measure a few genuine optimiser steps and one validation pass, then size the epoch count, the curriculum and the one-cycle LR schedule so they complete inside the budget |
| `eval_max_galaxies` | `0` evaluates the entire test split |
| `cache_budget_gib` | RAM budget of the in-domain star cache (float32 in RAM, float64 for the Teacher); the run fails closed above it |
| `acquire_max_new` | acquisition session: stop after this many NEW galaxies (exact quota; exit 6 = resumable). With it the kernel only acquires and leaves its galaxies as a cohort part in the saved output (`cohort_location: working`) |
| `acquisition_part_index` | 1-based index of the part an acquisition session produces; the control plane publishes it as the private dataset `<owner>/galfold-tng50-cohort-pNN` |
| `publish_resume_dataset` | publish the recovery checkpoint of a run that stopped on its wall-clock budget as `<owner>/galfold-geolift-hvae-pr-v2-resume` (completed schedules publish nothing) |

#### Multi-session acquisition (cohort parts)

A 1,000-galaxy cohort does not fit one kernel session (measured from the sandbox:
≈95 s of TNG worker time per galaxy, so ≈27 worker-hours, against a job window of
240 minutes). The cohort is therefore built across sessions from immutable parts:

1. An **acquisition session** (`acquire_max_new: N`, `cohort_location: working`)
   attaches the earlier parts through `dataset_sources`, seeds its acquisition
   directory from them (every catalog re-verified by SHA-256 and the strict schema;
   nothing already acquired is requested again), downloads up to N new galaxies
   and leaves them plus `part.json` (per-galaxy records) in the saved kernel output.
   It performs no training and its kernel status is `complete`.
2. When the kernel completes, the status parser the deployed workflow polls with
   (`scripts/kaggle/parse_kernel_status.py`) downloads those files, verifies every
   galaxy against its recorded SHA-256 and publishes the part as a **private**
   dataset `<owner>/galfold-tng50-cohort-pNN` with the job's own Kaggle credential.
   The evidence gate of that job then fails by design (no optimizer step happened);
   the annotation `Cohort part published` carries the handle for the next request.
3. The **training session** attaches all parts (`dataset_sources`), the runner merges
   them (refusing parts from another cohort or conflicting records), re-validates the
   complete cohort with `acquire_tng_cohort.py --verify-only` (no key, no network)
   and trains. It never reads the TNG secret.
4. A training session that stops on its wall-clock budget has its recovery checkpoint
   published the same way (`publish_resume_dataset: true`) and the next session
   resumes it (`resume_from_attached`), continuing the plan sized by the first session.

Cohort rule: mass-stratified ranks over the public TNG50-SKIRT Atlas catalogue
(selection only; no SKIRT data). A primary that fails download or validation
is replaced by the nearest unused spare in mass rank (each spare at most
once); the manifest records every rejection with its cause and every
substitution with its outcome, and the run fails closed if the cohort cannot
be filled. Splits are exact (`800/100/100` for 1,000 galaxies), deterministic
and galaxy-identity based with zero overlap.

A green run additionally requires `scripts/kaggle/verify_real_data_evidence.py`
to accept the kernel's `runtime_report.json`: real-data tier, exactly N
acquired galaxies with zero unfilled slots, N SHA-256 verifications, exact
leak-free splits, at least one full epoch of finite-gradient optimiser steps,
a finite final training loss, the parameter count, a strictly reloading best
checkpoint and a held-out evaluation over the whole test split. Because the
Actions log requires sign-in, the workflow also publishes the kernel log tail,
`failure.txt` and compact evidence as workflow annotations.

#### Execution lifecycle: upload without running, run from the editor

Runs triggered through the push API did not receive the notebook secret
(`UserSecretsClient().get_secret("TNG_API_KEY")` answered HTTP 400 and the kernel
stopped before any acquisition), while sessions started from the authenticated
Kaggle editor do. The workflow therefore never executes the kernel
(`scripts/kaggle/kernel_lifecycle.py`):

| operation | what happens |
| --- | --- |
| `submit` (also on push of `infra/tng/requests/**`) | `prepare` builds the payload for the exact commit and records the SHA-256 of every payload file; `kaggle kernels push --no-run` (Quick Save) saves a new kernel version without executing a cell; the version number, the commit, the upload time and the request's cohort size and evidence floor are kept as the artifact `galfold-kernel-submission`, and `status`/`collect` verify against that record |
| manual, in the Kaggle editor | open the kernel and choose **Save Version → Save & Run All (Commit)**; the kernel reads the notebook secret, acquires the cohort, trains and writes its outputs |
| `status` | latest kernel state and whether a run started after the upload exists (`wait` polls, bounded); outputs of any earlier run are reported as stale |
| `collect` | downloads the run's diagnostics (`runtime_report.json`, manifests, logs, event log, summaries), verifies the checked-out commit, the GPU, the checkpoint hashes and — for a training request — the real-data evidence gate; `wait` polls for the manual run; `heavy` additionally downloads checkpoints and galaxy catalogs (large; this repository is public) |
| `inspect` | structural summary of the current kernel |

**Starting an operation.** GitHub offers **Run workflow** (`workflow_dispatch`) only for
a workflow whose file is on the default branch. Until this workflow reaches it, every
operation is started by a push (`kernel_lifecycle.py push-plan` reads the files the push
added or modified):

| push | effect |
| --- | --- |
| a file under `infra/tng/requests/` | `submit` of that request (if several changed, of `cohort-200.json`) |
| `infra/tng/lifecycle/submit.json` | `submit` of the request it names |
| `infra/tng/lifecycle/status.json`, `collect.json` or `inspect.json` | that operation, after the upload of the same push if there is one |
| a request file and one command file | upload, then run the command: `collect.json` with `"wait": true` waits for the manual run and verifies it |

A command file is a JSON object with the dispatch inputs of the same names
(`request_file`, `wait`, `heavy`, `min_epochs`, `expected_commit`, `submitted_after`,
`resume_dataset_id`). Change `seq` (a free-form number) to start the operation again:

```json
{"seq": 3, "request_file": "infra/tng/requests/cohort-200.json", "wait": true}
```

One command per push. Unknown keys, an unknown command name, or a request file pushed
together with `submit.json` fail the run instead of being guessed; deletions request
nothing.

A request may set `min_epochs_evidence` (the floor of full optimiser epochs a
collected training run must show; the `min_epochs` dispatch input overrides it)
and `resume_dataset_id` (a private dataset holding `geolift_checkpoint_last.pt`
and `geolift_events.jsonl`; it is attached to the uploaded kernel, which resumes
weights, optimizer, schedule, RNG, epoch and step from it and continues the plan
sized by the first session instead of re-calibrating; the `resume_dataset_id`
dispatch input overrides it).

`collect` exits non-zero on purpose when the manual run has not happened yet
(exit 3), when it failed (1; its `failure.txt`, runtime report and log are
uploaded) or when its evidence is rejected (2). A completed training run is also
rejected when no cohort size is known for its submission: the real-data evidence
gate is never skipped. Checkpoints and catalogs stay in
Kaggle by default: an acquisition session's galaxies are published by the
control plane as the private dataset `<owner>/galfold-tng50-cohort-pNN` after
every file is verified against its SHA-256, and a run that stopped on its
wall-clock budget has its recovery checkpoint published as
`<owner>/galfold-geolift-hvae-pr-v2-resume` (`publish_resume_dataset: true`).

A green `collect` for a training request requires
`scripts/kaggle/verify_real_data_evidence.py` to accept the kernel's
`runtime_report.json`: real-data tier, exactly N acquired galaxies with zero
unfilled slots, N SHA-256 verifications, exact leak-free splits, at least one
full epoch of finite-gradient optimiser steps, a finite final training loss, the
parameter count, a strictly reloading best checkpoint and a held-out evaluation
over the whole test split. Because the Actions log requires sign-in, the facts
are also published as workflow annotations.
