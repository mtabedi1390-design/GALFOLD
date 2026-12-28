# GALFOLD-NEXT Architecture Report

## 1. Starting point: the audited GALFOLD baseline

The repository audit (Phase 1, reproduced in this environment: 220 tests
passed, 2 skipped; the M1.6 synthetic experiment reproduced in 112 s with
prior-only test TV 0.404) established the latest baseline:

- **Model**: `MultiviewCVAE3D` (`galfold.models.multiview_cvae3d`),
  **394,650 trainable parameters** (0.39 M).
- **Design contracts** (from the M1.6 audit): interface separation
  (deployable prior vs training-only posterior), softmax voxel PDF with
  exact mass conservation, fixed-scale `log1p(I/i0)` inputs so total mass
  is inferable, SiLU activations, masked-mean multi-view fusion.
- **Known limitations** (their own audit): 8^3 coarse decoder ceiling,
  no learned view weighting, weak KL pressure, and a 16-dim latent.

## 2. GALFOLD-NEXT design decisions (each with rationale)

The successor keeps every audited contract above and adds:

| Component | Rationale | Cost |
|---|---|---|
| Residual 2D view encoder (shared weights across views) | deeper per-view features than 2 convs; weight sharing is correct (same physical system in every view) | ~0.4 M params, negligible FLOPs at 32x32 |
| Learned view-gated fusion (softmax over present views; zero-init gates = the baseline's masked mean) | lets the model down-weight uninformative views; absent views carry zero weight, preserving missing-view robustness | ~9 k params |
| Linear(z, phi) -> C*8^3 coarse volume | the parameter-efficient CPU-feasible way to ~10M+ parameters: a matmul with FLOPs ≈ params, unlike wide 3D convs | the bulk of the parameters |
| Residual 3D refinement at 8^3 + nearest-upsample x2 + conv refinement at 16^3 and 32^3 (channel halving) | multi-scale fusion: coarse latent structure refined at each scale; removes the baseline's fixed 8^3 nearest-block output | ~1 M params, bounded FLOPs |
| Latent 32-dim (was 16) + 2-layer prior/posterior MLPs (hidden 256) | richer probabilistic latent for the ambiguity of the 2D->3D inverse problem | ~0.25 M params |
| Mass head on (z, phi) with hidden (128, 64) | scale-aware mass estimation from image features + latent | ~0.03 M params |
| Uncertainty via prior draws (K samples) | empirical spread with calibration reporting; no analytic Gaussian assumption on voxel values | none |

**What was deliberately NOT added**: full self-attention over views
(only 3 views; the gate suffices), hierarchical latents (a single
conditioning path is already sufficient at this dataset size — a
documented simplification, listed in limitations), 64^3 outputs (4x the
decoder FLOPs; infeasible on the 2-core CPU budget here), and mixed
precision (CPU autocast gives no reliable speedup for these shapes; the
decision and its evidence are recorded in the checkpoints' environment
metadata).

## 3. Verified parameter counts (torch 2.16, counted via `sum(p.numel())`)

| Variant | base C | latent | Parameters | Model size |
|---|---|---|---|---|
| MultiviewCVAE3D (original baseline, retrained) | 8 | 16 | 394,650 | 1.6 MB |
| GNL-S | 32 | 16 | 2,511,443 | 10.0 MB |
| GNL-M | 64 | 24 | 6,342,835 | 25.4 MB |
| **GNL-L (flagship)** | **128** | **32** | **13,528,387** | **54.1 MB** |
| GNL-XL | 192 | 32 | 24,819,443 | 99.3 MB |

The flagship reaches the mission target band (10-30 M parameters). The
parameter bulk sits in `dec_in: Linear(latent+phi -> C*8^3)`, whose
compute cost is a single matmul per sample — the design that makes a
13.5M-parameter 3D model trainable on CPU in this environment.

## 4. Interface contracts preserved

- `prior` / `sample_prior` / `decode` accept images only; a regression
  test (`test_interface_separation`) fails if a target-summary parameter
  ever appears in a deployable signature.
- `posterior` / `posterior_sample` require the target-derived 2^3 block
  summary and are labelled TRAINING/DIAGNOSTIC ONLY; evaluation records
  carry `uses_target_summary`.
- Voxel mass = softmax PDF x exp(log_mass) => exact mass conservation
  (verified numerically in `test_forward_shapes_and_mass_conservation`).

## 5. Compute profile (measured on this 2-core Xeon sandbox)

- GNL-L forward+backward: **0.63 s/sample** (batch 4), ~2.5 s/step.
- Measured epoch times and per-variant totals are recorded in each run's
  `run_summary.json` and the scaling table of the final report.
