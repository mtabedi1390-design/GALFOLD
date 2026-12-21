# GALFOLD remote Kaggle runner

GitHub Actions is the control plane; a private Kaggle Kernel is the compute plane. The GitHub runner packages source and submits it. Training or other compute happens inside Kaggle.

## One-time account configuration

1. In Kaggle, generate an API token at <https://www.kaggle.com/settings/api>.
2. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret**. Add the token as `KAGGLE_API_TOKEN`. Do not commit it, put it in a notebook, or paste it into logs or chat.
3. Under **Variables**, add `KAGGLE_KERNEL_ID` with the value `your-kaggle-username/galfold-remote-gpu-runner`.
4. The first submission creates that private kernel. Later submissions update it.

Kaggle documents `KAGGLE_API_TOKEN` authentication and the `kernels push/status/logs/output` CLI commands:
- <https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md>
- <https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md>

## First run

The initial integration commit deliberately does not trigger Kaggle. After both GitHub Actions settings exist, open **Actions → GALFOLD Kaggle GPU Runner → Run workflow** and choose `submit`. The first run is a runtime smoke test, not model training.

A later run can also be requested by committing a harmless marker file under `infra/kaggle/requests/`. The workflow then submits the exact Git commit containing that marker. Request files must never contain credentials.

Operations:
- `submit`: package this source commit and push/run the private Kaggle kernel.
- `status`: inspect the latest kernel run.
- `collect`: download only runtime diagnostics.

## Runtime modes

`infra/kaggle/submit.json` defaults to `runtime_smoke`. The runner checks CUDA availability, GPU model and memory, CPU/RAM/disk, checks out the exact GALFOLD commit, then compiles `src/`.

Supported modes:
- `runtime_smoke`: hardware diagnostics and source compilation.
- `compile`: source compilation after hardware diagnostics.
- `project_import`: install the package and verify `import galfold`.
- `pytest`: install the package and run pytest.

This bootstrap does not invent a model-training command. A training entrypoint should be connected only after its data contract and invocation are verified.

## Data and security

- No TNG data, TNG API key, model checkpoint, or other private data is copied into GitHub.
- `dataset_sources` is empty by default.
- For authorized TNG API access from the Kaggle kernel, add `TNG_API_KEY` through Kaggle Notebook **Add-ons → Secrets** and retrieve it at runtime with `kaggle_secrets.UserSecretsClient`.
- Keep intrinsic PartType4 stellar mass, intrinsic mass projections, SKIRT radiative-transfer intensities, and telescope observations as distinct data products.
- Checkpoints and datasets must remain in Kaggle or move through a separately authenticated private storage route. The public GitHub Actions artifacts contain diagnostics only.

The default accelerator is `NvidiaTeslaT4` (Kaggle CLI documents this as the T4 ×2 pool). Actual allocation and quota remain controlled by Kaggle. A requested GPU run fails if PyTorch cannot see CUDA.
