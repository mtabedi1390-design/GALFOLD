# 04 — Model and implementation audit (source, not proposals)

Schema: `galfold.training_readiness.model_audit/v1`
Sources read in full or in the cited ranges: `src/galfold/gcbpu.py`,
`src/galfold/models/multiview_cvae3d.py`, `src/galfold/models/cvae3d.py`,
`src/galfold/models/cvae3d_torch.py`, `src/galfold/models/iprr.py`,
`src/galfold/training.py`, `scripts/train/pilot_dr2.py`, `src/galfold/cohort_contract.py`,
`scripts/data/build_cohort_cache.py`, `src/galfold/dr2.py`, `src/galfold/canonical_adapter.py`
(new this mission).

**Method.** Every answer below is a statement about code that exists and was read or executed.
No answer is inferred from a proposal document. No architecture was changed; the only file added
to the model path is an adapter, and no optimizer step was taken anywhere.

## Q1. Which model is the Version 1 model?

**`GCBPUModel` in `src/galfold/gcbpu.py`** (GCBP-U, "geometry-conditioned back-projection with
summary-level uncertainty"), configured explicitly as
`GCBPUConfig(out_vox=64, image_size=100, image_channels=10)`.

Why it and not the alternatives:

| Candidate | Verdict |
| --- | --- |
| `GCBPUModel` | **Version 1.** Takes cameras; fuses by summing shared projections (permutation invariant); outputs non-negative unit-sum mass, a total-mass head and a summary uncertainty head |
| `MultiviewCVAE3D` (`models/multiview_cvae3d.py`) | Not V1: **no camera input at all**; masked-mean fusion; VAE latent. A legitimate ablation/prior baseline |
| `cvae3d.py` (NumPy) / `cvae3d_torch.py` (float64 mirror) | Reference implementations and equivalence anchors, not the production model |
| `iprr.py` (R1 refiner) | Separate research line (PR #17); not V1 |
| `pilot_dr2.py`'s in-script model | Legacy 32³/32px GCBP-U-shaped path over a *different* dataset (see Q11) |

`GCBPUModel` at this configuration has **155 949 trainable parameters**
(encoder 38 880, fusion 2 368, decoder 112 065, mass head 1 153, uncertainty head 1 483).

## Q2. Does it consume five bands × five views as such?

**Yes, by shape and by refusal.** `forward(images (B, K, C, H, W), cameras, available)`:
`K` must equal `len(cameras)` and each camera is authoritative for one view. `C` must equal
`config.image_channels`; the model raises rather than guessing which channel is which band.
Bands are never averaged into a grayscale image, so a missing band stays missing. The adapter
supplies `K = 5`, `C = 10` (five bands plus a per-band availability plane, matching the legacy
convention that a constant plane is an explicit statement of presence, not a derived quantity).

## Q3. How are the views fused?

`MultiViewFusion` applies one shared 1×1×1 projection per view and then **sums over views**, so
the fused tensor is permutation invariant in the view order. There is no per-view learned weight
and no concatenation over `K`, which is why the model does not silently depend on how many views
happen to be available. Fine and coarse fusions are summed, and the fine fusion is also passed as
the decoder skip.

## Q4. Is the camera–image coupling preserved, or is geometry decorative?

Preserved, and by construction rather than by convention:

* `_view_uv` projects all 64³ voxel centres through each `CameraView` → `(u, v)` per voxel;
* `CameraConditionedSampler` samples the image features at exactly those coordinates with
  `grid_sample` and zeroes voxels with `|u| > 1` or `|v| > 1`;
* the network **never receives a view index**, so it cannot learn "view 3 means face-on";
* `CameraView.validate()` rejects a transposed or reflected basis at construction, so a bad
  camera fails loudly instead of producing a plausible wrong volume.

What geometry does *not* do: it is not a separate input channel, and no rigid transform is
applied to the output volume. The camera is used only to decide where to look.

## Q5. 64³ versus the 32³ default

Both `GCBPUConfig.out_vox` and `MultiviewConfig.out_vox` default to **32**. Version 1 must set
`out_vox = 64`, `image_size = 100`, `image_channels = 10` explicitly; the defaults are a 32³
research configuration, not the canonical target. This is a configuration hazard, not a bug:
`forward` refuses a 100×100 image when `image_size = 32`, so a wrong configuration fails instead
of silently resizing. The adapter raises on any mismatch (`out_vox`, `image_size`,
`image_channels`, target shape, zero mass).

## Q6. Is the mass output non-negative, and can it be read as Msun per voxel?

* `prob = softmax(logits)` → non-negative and exactly unit-sum; it is a **dimensionless**
  spatial distribution.
* `volumes(prob, log_mass) = prob × exp(log_mass)` → mass per voxel, non-negative, and its sum
  equals `exp(log_mass)`.
* There is no ReLU anywhere in the mass path, so no "clipped negative mass" pathology can occur;
  the positivity comes from the softmax normalisation.
* The **mass convention is natural log**. `pilot_dr2.py` stores `log10` and inverts with
  `10**log_mass`; `volumes()` inverts with `exp`. Mixing the two is a factor-of-~10²⁴ error in
  the reported mass. The adapter emits the natural log and a test pins that the log10 reading is
  wrong (`test_mass_convention_is_natural_log_and_volumes_invert_it`).

## Q7. Latent parameterisation and uncertainty

* `GCBPUModel`: **no latent variable**. Deterministic back-projection; VAE/KL, diffusion,
  attention and FiLM are explicitly absent from the module docstring and from the code.
* `MultiviewCVAE3D`: Gaussian latent of dimension `latent = 16`, log-variance clamped to
  `[lv_min, lv_max] = [-8, 6]` for numerical stability, plus a β-KL term.
* Uncertainty (GCBP-U): `uncertainty_head` emits `radial_bins + 3 = 11` numbers, split by
  `split_uncertainty` into a per-radial-bin profile plus `log_sigma_total`,
  `log_sigma_b_over_a`, `log_sigma_c_over_a`. These are **summary-level** uncertainties on
  aggregate quantities, not a per-voxel error map. They must not be presented as voxel-wise
  confidence.
* `mass_log_normal_nll` uses `exp(log_sigma)` with a `1e-6` floor, so a collapsed sigma cannot
  produce an infinite loss.

## Q8. Which operators are trainable and which are fixed?

| Component | Status |
| --- | --- |
| `MultiScaleEncoder2D`, `MultiViewFusion`, `Decoder3D`, mass head, uncertainty head | trainable (155 949 parameters) |
| `project_world_to_image`, `voxel_centres`, `grid_sample` sampling grid, softmax, `exp` | fixed, no parameters |
| Camera geometry (`CameraView`) | fixed input, never learned, never optimised |
| Target deposition (`voxelise`), normalisation statistics, split | fixed data contract |

No camera parameter, no normalisation statistic and no target quantity is inside the optimiser.

## Q9. Does anything hard-code an assumption that contradicts the canonical data?

| Assumption | Where | Status |
| --- | --- | --- |
| `out_vox = 32`, `image_size = 32`, `image_channels = 1` defaults | `GCBPUConfig`, `MultiviewConfig` | must be overridden; adapter enforces it |
| `fov = 1.0` in the legacy cache builder | `build_cohort_cache.py`, `pilot_dr2.py` | correct convention (half-width = 0.5 cube units = 40 kpc) and verified geometrically; reused by the adapter |
| `log10` mass | `pilot_dr2.py` | **incompatible** with `volumes()`; adapter uses natural log |
| `(V, C+1, S, S)` tensor layout with a *single* mask plane | `pilot_dr2.py` | inconsistent with the documented `C`-channel contract; adapter emits `2C` channels |
| images assumed self-normalised per image | `dr2.build_example` | **contradicts** the canonical normalisation; the adapter uses `CanonicalDataset.model_input` |
| `lambda_proj = 0.5` by default | `GCBPUConfig` | the projection operator is **not verified** (Q12), so Version 1 must pin `lambda_proj = 0` |
| plane operator applied inside the model | none | good: it is not applied twice anywhere |

## Q10. Is the training entry point wired to the model it trains?

**No — this is the most important finding of the audit.** `scripts/train/pilot_dr2.py` is the
only training entry point. It builds its own tensors and evaluates `10**log_mass`, while
`galfold.training.train_model` is annotated `model: MultiviewCVAE3D`, expects
`dataset: Dict[str, np.ndarray]` plus `splits: Dict[str, np.ndarray]`, and calls the
prior/posterior API of the VAE. So:

* the library loop cannot train `GCBPUModel`;
* the script that *does* train a GCBP-U-shaped model does not use the library loop;
* neither path consumes `CanonicalDataset`/`TensorSample`.

`src/galfold/canonical_adapter.py` (new, tested) closes the *data* half of that gap: it converts a
`TensorSample` into GCBP-U inputs and targets with the right shapes, the right camera basis, the
plane operator applied once and the natural-log mass convention. It does **not** provide a
training loop. That is deliberate: a canonical training loop is a training-time artifact and
this mission authorises no training. The gap is a named blocker, not a papered-over detail.

## Q11. Is the projection operator verified?

**No.** `project_mass` implements an explicit voxel-ray mass projection with its own conventions
(parity, depth sign, pixel-centre alignment). Its unit tests check internal consistency
(round-trip, masking, non-negativity) and `tests/test_forward_operator.py` checks the forward
operator's behaviour, but no test establishes that a projected mass volume reproduces a SKIRT
intensity map to any tolerance — nor could it, because an intensity map is attenuated, band-limited
and line-of-sight integrated (doc 02, H). Consequence: `lambda_proj` and `w_proj` must stay `0`
in Version 1; `projection_loss` additionally normalises by the observed total, which is wrong for
a partially covered field (doc 02, G).

## Q12. What equivalence tests exist, and what do they cover?

| Test file | Covers | Runs without torch |
| --- | --- | --- |
| `tests/test_gcbpu.py` (52 tests) | GCBP-U geometry, fusion, losses, configuration refusals | no (`importorskip`) |
| `tests/test_forward_operator.py` | projection/back-projection internal consistency | no |
| `tests/test_multiview_cvae3d.py`, `test_cvae3d_torch_reference.py` | VAE path and the float64 NumPy mirror | no |
| `tests/test_canonical_adapter.py` (**12 tests, new**) | contract→model bridge: basis from the contract, plane operator once, mass convention, config refusals (including refusal of a positive `lambda_proj`), forward output, objective without projection, finite gradients through the adapter | no (torch extra; executed in CI's torch job and locally) |
| `tests/test_cohort_contract.py` (40), `test_cohort128.py` (48) | dataset contract, shapes, partitions, normalisation, refusals | **yes** |

There is no NumPy mirror of GCBP-U, so "equivalence" for the V1 model means *contract*
equivalence (the adapter tests) plus the model's own unit tests — not a second independent
implementation. That asymmetry is stated rather than hidden.

## Findings that constrain the specification

| # | Finding | Severity |
| --- | --- | --- |
| M1 | No canonical training loop exists; the entry point and the library loop train different models | **blocking for training**, addressed by doc 07's loop specification |
| M2 | Legacy path uses `log10` while `volumes()` expects natural log | high — a silent 10²⁴ mass error is possible if the two are mixed |
| M3 | `lambda_proj = 0.5` default with an unverified operator | high — must be pinned to 0 |
| M4 | `out_vox`/`image_size`/`image_channels` defaults describe a 32³ toy, not the canonical target | medium — enforced by the adapter |
| M5 | Per-view coverage is 86–91 %, so any projection term needs per-view masking (doc 02, G) | medium |
| M6 | Uncertainty is summary-level, not per-voxel | medium — reporting constraint |
| M7 | `MultiviewCVAE3D` has no camera input, so it cannot be presented as geometry-aware | low |

**No redesign is proposed and none is needed for Version 1.** All seven findings are handled by
configuration, by the adapter, or by an explicit statement in the training specification.
