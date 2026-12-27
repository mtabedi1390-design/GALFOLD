# 04 — Model configuration, contract integration and measured hardware

## The versioned 128³ model config

`model_config_for(TARGET_128)` in `src/galfold/canonical_training.py` binds the unchanged V1
architecture to an approved grid. It refuses overrides that disagree with the contract:

```
GCBPUConfig(out_vox=128, image_size=100, image_channels=10, width=24, fusion_channels=32,
            decoder_blocks=2, radial_bins=8, uncertainty=True, uncertainty_outputs='total_mass',
            lambda_mass=1.0, lambda_proj=0.0)
```

| Property | 64³ | 128³ |
| --- | --- | --- |
| parameter count | 155 619 | **155 619** |
| initial parameter checksum | (mission 5) `ee8b0dea…35ef3` | `cb0439b8ae29c41f17e57a4058cb97443ba39f050881edc22d84fa9f6e7f925f` |
| output voxels | 64³ | 128³ |

The parameter count is identical because the GCBPU decoder *samples* its output coordinates: the
same weights produce a 64³ or a 128³ cube. Two consequences, both handled:

1. State-dict shapes cannot distinguish the grids. `load_checkpoint()` therefore enforces
   `CORE_CONTRACT_KEYS = {dataset, split_membership_sha256, dataset_fingerprint, target_contract,
   model_out_vox, data_contract, model_config}` **even when `strict_contract=False`**. The 64³
   checkpoint is refused by the 128³ model with
   `checkpoint does not describe the current scientific contract: model_config, target_contract`.
   This is exercised end-to-end in the smoke run and recorded as
   `refused_by_contract: true`, `shapes_identical_by_construction: true`.
2. The model config must follow the target, not the other way round. `model_config_for` raises
   `PipelineError` if an `out_vox` override disagrees with the target's `n_vox`.

## Contract selection

`scripts/train/canonical_pilot.py` selects the contract from `dataset_manifest.json`
(`--contract auto`, the default) and refuses to substitute when an explicit contract is named:
opening a 64³ directory as `full_dr2` fails, and vice versa. There is no implicit Cohort-128
selection anywhere in the path.

## Device plumbing (so a GPU run cannot silently be a CPU run)

`Trainer` now holds `self.device = torch.device(train_config.device)`, moves the model once at
construction, and moves every batch (`to_device`) in both `verify_batch` and `fit`. The smoke
report records `requested_device`, `resolved_device`, `gpu_used` and
`silent_cpu_fallback: false`.

## Measured hardware — this is a CPU runner, not a GPU one

```
platform            : Linux-7.0.0-1024-azure-x86_64-with-glibc2.43
cpu_count           : 4
torch_version       : 2.16.0+cu132
cuda_available      : False
cuda_device_count   : 0
cuda_device_name    : None
requested_device    : cpu
resolved_device     : cpu
gpu_used            : False
silent_cpu_fallback : False
```

**There is no GPU on the configured runner.** `actions/runner-images` `ubuntu-latest` is a CPU
machine; `socket.gethostname()`-level GPU hardware is only available on GPU-labelled runners,
which this repository's workflow does not use (and which the project's execution-safety rules
require the owner to authorise). Phase 4's acceptance criteria — a real 128³ forward+backward on
a GPU, GPU peak memory, GPU step time — therefore **cannot be met here** and are not claimed.

## What was measured on the CPU (real tensors, no synthetic data)

Forward + backward, one micro-batch, no optimiser step
(`smoke_report.json → measurement`):

| Property | Value |
| --- | --- |
| micro-batch | galaxy 1, `images [1,5,10,100,100]`, `target [1,1,128,128,128]` |
| forward + backward | **30.85 s** |
| gradient norm | 21 972.94 |
| parameter tensors with gradients | 48 (all of them) |
| losses finite | true |
| weights unchanged (no step taken) | true |
| peak RSS | **8 130 MB** |
| batch 2 measurement | skipped by the memory guard: peak RSS 8 130 MB is already above half of the configured 16 000 MB limit |

Full-run peak RSS during training, with a live optimiser state, was **8 284 MB** and 63.6 s per
optimiser update (two micro-batches plus periodic validation), see `05`.

The sandbox in which this mission's code was developed has 3 GB of RAM and no GPU; a 128³
forward was OOM-killed there (exit 137). Those numbers are environmental, not scientific, and
are recorded in `06` only to explain why every measurement in this package comes from the
dispatched runner instead.

## Extrapolation for the full cohort (explicitly a projection, not a measurement)

At 63.6 s per update on 4 CPU cores: 845 Train galaxies × 200 epochs = 169 000 updates ≈
2 990 CPU-hours. On CPU that is not feasible. On a single GPU the same parameter count and
micro-batch would be expected to run three orders of magnitude faster, but **no GPU measurement
exists to project from**, which is precisely why Phase 4 gates Phase 6.
