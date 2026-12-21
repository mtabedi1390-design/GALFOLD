# GALFOLD — Codex / PyTorch Lightning Handoff

**Branch:** `handoff/m1.5-codex-pytorch-lightning`
**HEAD:** `a10f8db5e74a6de46a56470b525b1e9186bc4a23`
**Base:** `main` @ `9166456` (unchanged, never modified)
**Date:** 18 December 2026
**Test suite:** 177 passing, **1 failing** (`test_gradients_match_finite_differences`)

This document transfers GALFOLD from OpenHands to a Codex + PyTorch Lightning
environment. It records what is real, what is provisional, and what must be fixed
first. Nothing here is a success claim.

---

## 1. Read this first

The project is **not** in a state where model development should continue. One
thing must be fixed before any modelling work: **the analytic gradients do not
match numerical gradients.** Until that test passes, no training result in this
repository is trustworthy.

Do not redesign the architecture before the mathematical and gradient tests pass.

---

## 2. What is actually implemented

| Module | Purpose | State |
|---|---|---|
| `src/galfold/camera.py` | camera-frame gauge: line of sight, roll, parity, depth sign; `to_camera_frame` | working, 13 tests |
| `src/galfold/volumes.py` | mass-conserving CIC deposition, explicit half-extent contract | working, 10 tests |
| `src/galfold/cohort.py` | catalogue parsing (1,154 IDs, uniqueness asserted), resumable downloader | working, untested at scale |
| `src/galfold/models/cvae3d.py` | conditional 3D VAE, numpy, hand-written gradients | **gradients unverified** |
| `scripts/experiments/m1_5_cvae_baseline.py` | the M1.5 experiment | runs; results provisional |
| `scripts/data/acquire_cohort.py` | storage-budgeted resumable acquisition | proven on 3 products |

## 3. What was validated

- **Camera angles.** Baes et al. (2024) A&A 683 A181 Table 1 read from primary
  source (arXiv:2401.04224). θ is a *polar* angle, φ an *azimuth*, "with respect
  to the simulation volume". All five angle pairs match exactly. DR2
  (arXiv:2608.01908v2) §2.2.3 states the directions are fixed in the simulation
  volume, so **one global transform per view is correct** and per-galaxy fitting
  is wrong.
- **CIC deposition.** ε_dep at float64 round-off (1e−16 to 1e−15), verified exact.
- **Volume geometry.** CORE half-extent 5 R_half = 16.130 kpc, voxel 0.2520 kpc
  at 128³ and 0.5041 kpc at 64³; retention **0.963425** (96.3425 %).
  EXTENDED half-extent 50 R_half = 161.298 kpc, retention 0.999315.
  Retention is identical across resolutions — only the half-extent changes it.
- **Pairing.** Subhalo 503987: published lines of sight give r ≥ 0.9985 across
  O1–O4 against the DR2 intrinsic stellar-mass map, mass ratio exactly 1.0000.

## 4. What remains incomplete

- Gradient correctness (blocking).
- Any population-level validation: **one galaxy only**, four views of the same
  object. No generalisation has been demonstrated and none may be claimed.
- No calibrated uncertainty.
- FO/EO excluded — they need the stellar angular-momentum vector over 0.5–2
  R_half, which requires velocities absent from the acquired cutout.
- Roll has **two basins ~180° apart** (O1, O2, O3); the mass map alone cannot
  select between them. This is unresolved and must be carried explicitly.
- Depth sign is **not identifiable** from a scalar mass map; it is fixed by
  convention, and the 3D target is therefore defined only up to a mirror.
- O2 outer-annulus residual (0.727 at σ=5 px, 0.864 at σ=20 px) unexplained and
  quarantined.
- Full cohort not acquired: 2/1154 atlases, 1/1154 cutouts.

## 5. Current model architecture

`src/galfold/models/cvae3d.py`, pure numpy, no torch.

```
x  (4 bands x 16 x 16 = 1024)          y_summary (8 coarse mass fractions)
 |                                            |
 prior  p(z|x):  Linear 1024->256 ReLU -> mu_p, logvar_p
 posterior q(z|x,y): Linear 1032->256 ReLU -> mu_q, logvar_q
 |                                            |
 z = mu_q + exp(0.5 logvar_q) * eps      (reparameterisation)
 |
 decoder: Linear 16->256 ReLU -> Linear 256->512 logits -> reshape 8^3
          -> nearest-neighbour upsample x8 -> 64^3 -> per-sample softmax
 mass head: Linear 16->32 ReLU -> Linear 32->1 -> log total mass
```

Voxel mass = `prob * exp(log_mass)`. The target mass never enters the encoder.

**Architectural limitation:** only 512 free logits, each upsampled to a uniform
8×8×8 block, so the decoder cannot represent structure finer than ~4 kpc. This is
a design limit, not a training accident.

## 6. Current mathematical objective

```
L = w_spatial * NLL(pred_frac, target_frac)          cross-entropy over 64^3
  + w_mass    * Huber(log_mass_pred, log_mass_true, delta=0.5)
  + w_kl      * KL(q(z|x,y) || p(z|x))
  [+ w_proj   * MSE(forward_projection(pred), target_marginal)]   implemented, disabled
```

Defaults: `w_spatial=1, w_mass=1, w_kl=0.01, w_proj=0`. KL is an analytic
Gaussian-Gaussian divergence. Projection consistency compares the predicted mass
volume against the *intrinsic stellar-mass marginal*, never against SKIRT
intensity — those are different physical quantities.

## 7. Data format and volume geometry

**Input (real DR2 SKIRT):** `TNG503987_<view>_<band>.fits`, 800×800, BUNIT
MJy/sr, CDELT 100 pc, 80 kpc field, CRPIX 400.5. Bands used: SDSS_i, SDSS_g,
GALEX_FUV, WISE_W1 (dust-aware). Downsampled to 16×16 per band by block averaging
after `log1p(d/d.max())`.

**Target:** 64³ float64, Msun per voxel, CIC from PartType4.
- Centre: `[34467.65625, 21022.869140625, 3303.837646484375]` ckpc/h
- Periodic wrap: `d -= BOX * round(d/BOX)`, `BOX = 35000.0` ckpc/h, `h = 0.6774`
- Mass: `Masses * 1e10 / h` Msun
- Half-extent `5 * R_half`, `R_half` = **mass-weighted** half-mass radius
  (3.2259649 kpc), **not** the median particle radius
- Boundary: strict `|x| < half`; out-of-domain particles excluded and counted
- Retention 0.963425 — 3.66 % of stellar mass lies outside the domain

**A factor-of-two error here is silent in every aggregate statistic.** Mass
conservation still holds and the array still has the right shape; only the voxel
size betrays it. That is why `tests/test_volumes.py` pins absolute scales.

## 8. Camera-frame assumptions

| Quantity | Status |
|---|---|
| Line of sight | source-verified angles; polar-axis identity conventional |
| Roll | calibrated; **two basins 180° apart**, region-dependent selection |
| Parity | calibrated; degenerate with depth sign |
| Depth sign | **not identifiable**; fixed to +1 by convention |

`camera.to_camera_frame(coords, gauge)` returns `coords @ M` with columns
`(u, v, n)`, an isometry. Parity is a separate 2-D operation, never folded into
the rotation.

## 9. Historical gradient-check failure — audited and corrected in this branch

At the original handoff, `tests/test_cvae3d.py::test_gradients_match_finite_differences`
failed at the first mismatching entry, `Wp1`. Earlier entries in the test's
ordered loop passed; later entries were not reached. The cause was an omitted
`(mu_q - mu_p) ** 2` term in the derivative of the Gaussian KL divergence with
respect to the prior log-variance. The original fixture's raw log-variance
values were not clipped, so clipping did not cause that particular mismatch.
The branch corrects the KL derivative and applies the chain-rule masks for
both clipped log-variance outputs. The decoder ReLU mask was checked and is
consistent with its pre-activation; the projection branch was disabled and did
not cause the observed failure. See `docs/GRADIENT_AUDIT_2026-12-21.md` (the original
`docs/GRADIENT_AUDIT_2026-12-18.md` was not included in the GitHub import).

The cVAE test file now passes 10/10. This fix does not validate the original
M1.5 optimization run: all its training metrics remain provisional until the
experiment is reproduced with verified gradients.

## 10. Provisional model results — not scientifically valid

Corrected run (400 steps, lr 3e-3, seed 0), subhalo 503987, O1–O4:

| View | NLL | TV distance | mass ratio |
|---|---|---|---|
| O1 | 9.759 | 0.522 | 0.954 |
| O2 | 9.759 | 0.526 | 1.227 |
| O3 | 9.759 | 0.525 | 1.042 |
| O4 | 9.759 | 0.524 | 1.015 |

Uniform baseline NLL = ln(262144) = 12.48. Training loss fell 87.2 → 10.2; KL
7629 → 43.6.

**Why these are not valid:** the gradients are unverified, so the optimisation may
not follow the stated objective. Additionally the spatial result is poor — TV ≈
0.52 means roughly half the probability mass is misplaced, while mass ratios are
near 1. The model learned the mass and not the shape, which by the project's own
criterion is a failure.

**Discarded:** the first experiment (NLL pinned at 27.63, mass ratios 0.23–1.81)
was produced by a `_log_softmax` that summed over the whole array instead of per
sample. Those numbers measured a bug and are not results.

## 11. What Codex must fix first

1. **Inspect before modifying.** Read this document, `docs/PROJECT_STATE.md`,
   `docs/CAMERA_FRAME_CONTRACT.md`, `docs/PHASE_1_4R2_GEOMETRY_RECONCILIATION.md`.
2. **Preserve the data contract.** Do not change the half-extent convention, the
   mass-weighted R_half, or the boundary rule. `tests/test_volumes.py` guards them.
3. **Replace the numpy training path with PyTorch and autograd.** Keep the
   architecture and objective; let autograd produce the gradients.
4. **Verify every loss and gradient numerically.** Port
   `test_gradients_match_finite_differences` to `torch.autograd.gradcheck` with
   float64. It must pass before any training run is reported.
5. **Introduce PyTorch Lightning** for the training lifecycle — `LightningModule`,
   `Trainer`, `ModelCheckpoint`, `TensorBoardLogger`, deterministic seeding
   (`pl.seed_everything`), and `Trainer(deterministic=True)`.
6. **Keep the architecture compact and interpretable.** Do not add capacity
   before the gradient tests pass and before the spatial failure is understood.
7. **Reproduce the original experiment** after gradient correctness and compare
   against §10. If the numbers move, that is expected — the old ones were
   produced by unverified gradients.
8. **Evaluate spatial reconstruction separately from total mass.** A model that
   matches mass and not shape has failed.
9. **Never compare an intrinsic stellar-mass map with SKIRT intensity.** They are
   different physical quantities.
10. **Make no population-level claim** until independent galaxies exist.

## 12. PyTorch Lightning integration sketch

```python
class GALFOLDLit(pl.LightningModule):
    def __init__(self, cfg): ...
    def forward(self, x):            # -> (prob 64^3, log_mass)
    def training_step(self, batch, _):
        prob, log_mass = self(batch["image"])
        loss = (self.w_spatial * F.kl_div(prob.log(), batch["frac"], reduction="batchmean")
                + self.w_mass * F.huber_loss(log_mass, batch["log_mass"], delta=0.5)
                + self.w_kl * kl_divergence(...))
        self.log_dict({...}, on_step=False, on_epoch=True)
        return loss
    def configure_optimizers(self): ...
```

Keep `w_proj` switchable for ablation. Log spatial and mass metrics as separate
keys — never a single aggregate.

## 13. Reproducing the last experiment

```bash
python -m pytest -q                                   # 177 pass, 1 fail expected
python scripts/experiments/m1_5_cvae_baseline.py \
    --atlas /path/to/skirt_atlas2 \
    --steps 400 --lr 3e-3 --seed 0 \
    --out /path/to/output
```

Requires the canonical cutout at
`/workspace/galfold-data/source/acquisition/canonical_cutout_with_ids.hdf5`
(SHA-256 `a8174f179989aa86219bb970ccff6ac1a0b35784a5301d6e6908bcc6c4efc58a`)
and the DR2 atlas `skirt_atlas2.tar.gz`
(SHA-256 `41f1bc36e03fd1a260d348218f3241b0f165840d72f41aae563ce19367d84272`).

## 14. Data and credentials

Not in this archive: raw FITS/HDF5, TNG API key, GitHub token, checkpoints.
The TNG API key is supplied only through the `TNG_API_KEY` environment variable
and is never written to disk. Any key previously exposed in a conversation
should be treated as compromised and rotated.

## 15. Honest summary

GALFOLD has a validated camera frame, a correct volume geometry, and a working
data contract for one galaxy. It does not have a working 2D-to-3D model. The
gap is a gradient bug, not a science problem, and it is the first thing to fix.

---

## Audit follow-up — 18 December 2026

The original handoff above records the state before the gradient audit. The
`Wp1` finite-difference discrepancy was subsequently traced to an omitted term
in the derivative of the Gaussian KL divergence with respect to the prior
log-variance. The correct derivative contains
`(mu_q - mu_p)**2 / exp(lv_p)`; the previous implementation omitted it.

The branch now includes this term, propagates gradients through the existing
`clip(logvar, -8, 6)` operations with explicit masks, extends finite-difference
coverage to the posterior/prior log-variance weight heads, and tests saturated
log-variance bias gradients. The cVAE-specific test file passes 10/10.
See `docs/GRADIENT_AUDIT_2026-12-21.md` for the derivation, the extended
numerical comparison, and the projection-term scaling repair (the original
`docs/GRADIENT_AUDIT_2026-12-18.md` was not included in the GitHub import).

This repair does not retroactively validate M1.5. The recorded NLL/TV/mass
metrics were produced before the correction and must be reproduced after
broader gradient checks. The test still samples only selected scalar entries;
full-gradient validation and the PyTorch Autograd port remain future work.

The original archive reported 177 passed and 1 failed (178 collected). A
previous sentence in the M1.5 baseline report incorrectly said "178 passing";
that total is corrected to 177 passing / 1 failing.
