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

## On-demand job lifecycle (operation=job)

A job is one bounded GPU session. Dispatch it explicitly; nothing here keeps
a session, notebook, worker or poller alive between jobs.

```
gh workflow run kaggle-runner.yml --ref <branch> \
  -f operation=job -f job_spec=infra/kaggle/jobs/bounded_probe.json
```

Job specs live in `infra/kaggle/jobs/`. Contract enforced by
`src/galfold/job_runtime.py`:

- `max_wall_seconds` is a hard budget; the kernel stops itself with a
  finalization reserve before Kaggle's 12 h session cap;
- `checkpoint_every_seconds` must be at most half the budget;
- checkpoints are written atomically to `/kaggle/working` and hash-verified
  **before** `job_report.json` is written, so a report implies persisted
  outputs;
- the push carries the spec's hard cap as Kaggle's `--timeout`, so the
  session is terminated server-side even if the waiter dies;
- `job_lifecycle.py resume-plan` only resumes from a verified checkpoint of a
  `timeout`/`cancelled`/`failed` attempt.

Inspect with:

```
python scripts/kaggle/job_lifecycle.py validate --spec infra/kaggle/jobs/bounded_probe.json
python scripts/kaggle/job_lifecycle.py plan     --spec infra/kaggle/jobs/bounded_probe.json
python scripts/kaggle/job_lifecycle.py report   --registry .galfold/jobs/registry.json
```

Full rationale and the inspected Kaggle behaviour: `docs/ON_DEMAND_COMPUTE_LIFECYCLE.md`.
