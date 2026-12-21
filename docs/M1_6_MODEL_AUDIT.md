# M1.6 — Independent Technical Audit of the Conditional 3D cVAE

Status: **evidence-based audit** accompanying the M1.6 PyTorch work. Every
empirical claim below is either (a) reproduced by
`scripts/analysis/m1_6_audit_probes.py` (probes A1–A4, recorded verbatim),
(b) read directly from repository source/tests, or (c) explicitly labelled
as a hypothesis. Nothing here claims an experiment that was not run.

Scope audited: `src/galfold/models/cvae3d.py` (NumPy reference), its
training closure test (`tests/test_cvae3d_training.py`), the M1.5 baseline
script, and the historical records in `docs/GRADIENT_AUDIT_2026-12-21.md`
and `docs/PROJECT_STATE.md`. The audit drove the M1.6 redesign
(decisions D-013…D-016 in `docs/DECISIONS.md`).

---

## Q1 — What information is available during training?

**Finding.** The NumPy model trains on three inputs per sample:

| signal | shape | origin |
|---|---|---|
| `x` (4-band 16×16 images) | 1024 | projected observations, per-view |
| `summary` | 8 | **target-derived**: 2³ block sums of the true 3D volume |
| `frac`, `log_mass_true` | 512, 1 | supervision for NLL / Huber terms |

The posterior `q(z|x, summary)` sees the target-derived summary; the prior
`p(z|x)` does not. Both see `x`.

**Evidence.** `cvae3d.py::encode_posterior` concatenates `[x, summary]`;
probe A1 (below) measures how much each input is actually used.

**Action.** The target summary is retained as an *optional, explicitly
named* training/diagnostic channel (`posterior()` in the new model,
`target_summary()` in `galfold.synthetic`), and the deployment path is a
separate method that cannot receive it. The M1.5 per-image max
normalisation is dropped in favour of fixed-unit `log1p(I/i0)` features so
absolute scale (hence mass) remains inferable — see Q5.

---

## Q2 — What information is available at deployment?

**Finding.** Only `x`. A deployed model must produce volumes from images
alone: `z ~ p(z|x)`, `decode(z)`. The NumPy module supports this
(`encode_prior` + `decode`), but nothing in its API *prevents* someone from
evaluating `q(z|x, summary)` and calling the number "the model's
performance".

**Action.** The new model exposes disjoint interfaces:
`prior` / `sample_prior` / `decode` (images only, no summary parameter at
all) versus `posterior` / `posterior_sample` (require `target_summary`,
docstrings mark them TRAINING/DIAGNOSTIC ONLY). Evaluation records carry
`mode` and `uses_target_summary` fields; the experiment JSON carries an
explicit `claims_not_made` list.

---

## Q3 — Is posterior evaluation being confused with image-only inference?

**Finding — partially, historically.** The M1.5 record computes
`per_view_posterior_*` metrics from `q(z|x, summary)`; since M1.5 these are
labelled "posterior" in `PROJECT_STATE.md`, and the closure test is
labelled software-closure-only. The *labels* are correct; the *interface*
made confusion easy, and the summary channel creates a second risk: if the
posterior solves the task from the summary alone, posterior metrics say
almost nothing about image-based inference.

**Evidence (probe A1, reproduced by the committed script).** After closure
training (12 blobs, 300 steps, identical config to
`tests/test_cvae3d_training.py`):

| evaluation | TV vs target |
|---|---|
| posterior, correct `x`, correct summary | **0.222** |
| posterior, **noisy `x`**, correct summary | 0.608 |
| posterior, correct `x`, **wrong summary** | 0.227 |

The summary is empirically near-irrelevant when `x` is intact; the images
dominate. This *mitigates* (does not eliminate) the confusion risk for this
configuration: the posterior here is effectively image-driven.

**Action.** Interfaces separated (Q2), every evaluation labelled, and a
regression test asserts `prior` cannot accept a summary
(`test_prior_is_images_only_and_posterior_requires_summary`).

---

## Q4 — Can the prior learn a useful conditional distribution?

**Finding.** `p(z|x)` receives gradients **only through the KL term** at
`w_kl = 0.01`. Two empirical facts from the closure problem:

- **Matching works when the mapping is deterministic.** Probe A2:
  prior-only TV **0.222** = posterior TV 0.222 (mean-predictor baseline
  0.528); `max|μ_q − μ_p| = 0.128` against a cross-sample μ-spread of
  2.04 (probe A4). On this toy the prior has learned to match the
  posterior.
- **Stochasticity is barely used.** Probe A3: mean pairwise TV across 5
  posterior draws = **0.032** (vs 0.222 signal-level TV); posterior
  σ(z) ≈ 0.137 while μ varies ≈ 2.04 across samples (probe A4). The
  trained "distribution" is close to deterministic, so it does *not*
  represent the ambiguity of the inverse problem.

**Caveat (hypothesis, not measured here):** the M1.5 real-data run's
posterior TV 0.49–0.55 is the same order as the toy mean-predictor TV
0.528. Different targets, so this is not a controlled comparison — it is
recorded only as a hypothesis that the real-data model learned limited
structure beyond a smooth mean. Testing it requires the real data (absent,
see data-readiness section).

**Action.** KL warmup (`kl_warmup_steps`) so early mismatch does not
explode (the historical KL→7629 failure); prior-only evaluation with
sample-diversity and voxel-std metrics reported alongside; decoder now
conditioned on images so the model is a proper conditional VAE
`p(y|x, z)` with `p(z|x)`; no calibration claim anywhere (verification
gate 6 not satisfied by diversity metrics alone).

---

## Q5 — How is physical mass defined and preserved?

**Finding.** The construction is sound: `prob` is a normalised spatial PDF
(softmax), `exp(log_mass)` is the total, voxel mass = `prob · exp(log_mass)`
⇒ Σ voxel mass ≡ `exp(log_mass)` exactly. The Huber loss operates on
log-mass (scale-free), and `tests/test_cvae3d_training.py` tracks mass
ratios.

**Defect found.** The M1.5 input pipeline normalises each image by its own
maximum, which **destroys absolute flux scale**; at inference the model can
only guess total mass from morphology. In the probe (A4 /
`mass_ratio_*`), mass ratios land in 0.73–1.32 — regression toward a
typical mass, consistent with scale-free inputs.

**Action.** New inputs use `log1p(I/i0)` with a **fixed a priori `i0`**
(never dataset- or test-derived); the mass head is conditioned on image
features `phi` as well as `z`. Mass-accounting tests assert
Σ(prob)=1 and finiteness; projection losses compare intrinsic mass to
intrinsic mass only.

---

## Q6 — Are 8³ coarse outputs scientifically adequate?

**Finding — no.** The baseline emits 512 coarse logits, nearest-upsampled
×8. Each coarse cell spans 8 fine voxels = **4.03 kpc**
(0.5041 kpc/voxel), while the canonical galaxy's half-mass radius is
3.23 kpc: the entire inner half-mass region occupies ≈1.6 coarse cells.
No structure finer than ~4 kpc can be represented, and the output is
block-constant by construction. This is below the scientific floor of the
project (0.5 kpc scales motivate the CORE grid).

**Action.** The new decoder starts from a learned 8³×8 feature volume and
refines with interleaved nearest-upsample + 3D-conv stages to full
resolution, with 8× more coarse spatial information (4096 numbers vs 512)
and nonlinear refinement between upsampling steps. Effective resolution is
still bounded by the coarse grid and receptive field — that limit is
stated rather than hidden, and finer ladders (4→8→16→32→64) are
configuration options.

---

## Q7 — Are the objective terms scaled sensibly?

**Finding.** Measured closure contributions at convergence (probe):
`spatial_nll 5.18`, `mass_huber 0.008`, `kl 0.62` under weights
(1, 1, 0.01) ⇒ effective contributions 5.18 / 0.008 / 0.006. So:

- the objective is dominated by the spatial NLL (expected — it is a
  per-voxel sum);
- mass Huber with δ=0.5 converges to tiny values quickly (fine — it is a
  log-scale term);
- KL at 0.01 contributes ~0.1 % — extremely weak pressure on the prior
  (see Q4);
- the projection term uses a **raw MSE** of unit-normalised maps
  (~10⁻⁴–10⁻³ scale), so at any weight comparable to 1 it is
  numerically irrelevant next to the NLL — the weight would have to be
  ~10³ to matter, which is exactly the kind of silent mis-scaling this
  audit exists to catch.

**Action.** New projection loss is a **dimensionless relative MSE**
(`mean((pred−tgt)²)/mean(tgt²)`, `galfold.forward.projection_relative_mse`)
so `w_proj ≈ 1` is meaningful; KL warmup schedule added; all terms logged
separately every checkpoint interval so silent dominance is visible.

---

## Q8 — Does the closure test measure the real scientific task?

**Finding — no, and it is honest about that.** The closure test is
posterior-assisted (summary given), noiseless, mass→mass (same physical
quantity on both sides), single-system-family (12 Gaussian blobs), n=12,
with no held-out split. It verifies software (shapes, KL convergence, TV
reduction) — correctly labelled "software closure" in the repo.

The real task: multi-view, noisy, PSF-affected *observations* → intrinsic
mass volume, evaluated **prior-only** on held-out systems, with ambiguity
acknowledged.

**Action.** New experiment (`scripts/experiments/m1_6_torch_multiview_synthetic.py`):
held-out system splits (leakage-guarded), 5 shape families, 3 views,
PSF+noise observation stage, prior-only vs posterior vs mean-baseline on
the test split, noise and missing-view sensitivity, and an exact
null-space ambiguity test (slice permutation along the LOS leaves the
projection invariant to ~10⁻¹⁶ in float64; any image-only predictor has
worst-case error ≥ TV(pair)/2 — measured, model errors reported beside
the floor).

---

## Q9 — Are the synthetic inputs representative of real observations?

**Finding — no, by construction, and now declared.** The NumPy pipeline's
inputs are exact mass projections; there is no noise, no PSF, no missing
data, no multi-band response, and no radiative transfer (DR2 images are
intensities — a *different physical quantity* from surface mass density).

**Action.** New synthetic framework (`galfold.synthetic`):
- 5 families (sphere / ellipsoid / disk / multicomponent / clumpy),
  random SO(3) rotations, log-uniform mass 10–1000 a.u.;
- observation stage **separately identified** (Gaussian PSF + additive
  noise, metadata records it, numpy and torch implementations cross-tested
  for parity);
- inputs remain *synthetic observations of surface mass density* —
  explicitly **not** SKIRT/JWST intensity; real-intensity inputs remain
  future work gated on the DR2/SKIRT atlas;
- units declared everywhere as arbitrary simulation units (a.u.), never
  Msun;
- rotations of one system are one system — view dropout and held-out
  splits operate on system identity, never on rotations
  (no manufactured sample diversity).

---

## Q10 — What concrete changes most improve the system?

Implemented in M1.6 (details in `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md`):

1. Genuine PyTorch port with float64 NumPy equivalence + `gradcheck` +
   FD regressions for the historical defects (D-013).
2. Proper conditional-VAE architecture: decoder/mass head conditioned on
   fused multi-view image features; masked-mean view fusion with missing-
   view support (D-014).
3. Fine-resolution conv decoder replacing the fixed 8³ nearest blocks (Q6).
4. Fixed-scale input features + image-conditioned mass head (Q5).
5. Smooth SiLU activations so `gradcheck` tests the chain rule instead of
   ReLU kink conventions (documented in the model docstring).
6. Dimensionless projection loss + KL warmup + full loss logging (Q7).
7. Mandatory mode-labelled evaluation (prior-only vs posterior-assisted),
   mean-predictor baseline, null-space floor, sensitivity runs (Q2/Q3/Q8).
8. Checkpoints with config/history/environment metadata; seed control;
   split-leakage assertion (D-015, D-016).

Remaining (not done here, honestly scoped):

- real TNG50 + DR2/SKIRT data (absent in this environment — exact blocker
  recorded in the verification doc);
- radiative-transfer intensity inputs and a true instrumental model;
- calibration experiments before any coverage/uncertainty claim;
- population-level evaluation (needs many independent galaxies);
- a learned 3D target encoder for the posterior (vs the coarse block
  summary), hierarchical latents, and 64³-scale training runs on GPU.

---

## Probe reproduction

```bash
python scripts/analysis/m1_6_audit_probes.py           # prints JSON (A1–A4)
python -m pytest tests/test_cvae3d_torch_reference.py  # equivalence + FD/gradcheck
```

Probe numbers quoted above (closure config: 12 samples, 300 steps, lr 3e-3,
seed 0, `w_kl=0.01`): final losses NLL 5.1824 / Huber 0.0075 / KL 0.6202;
TVs 0.222 (posterior), 0.608 (noisy x), 0.227 (wrong summary), 0.222
(prior), 0.652 (prior+noisy x), 0.528 (mean baseline); sample diversity
0.032; σ(z) 0.137 (posterior) / 0.148 (prior); μ-spread 2.04;
max|μ_q−μ_p| 0.128.
