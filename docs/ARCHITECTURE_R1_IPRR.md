# GALFOLD-R1 — Iterative Projection-Residual Refiner (IPRR)

Status: **implemented, unit-tested, and exercised in a small controlled CPU
experiment.** No GPU run, no remote job, no dataset publication, no merge.
This note records the mathematical contracts, the exact operators, and the
limits of what has actually been measured.

## 1. What R1 is, and what it is not

R1 tests one narrow hypothesis:

> A 3D stellar-mass reconstruction improves if you repeatedly project the
> current estimate into the observed views, measure the residual,
> backproject it, and let a small learned module correct the 3D field.

It is **not** an AlphaFold reproduction. There is no pair representation, no
attention, no diffusion, no new latent hierarchy, no confidence head, and no
new loss family. What is borrowed is the principle of recycling: the same
weights applied at every iteration to the current estimate plus the geometric
evidence it fails to explain.

```
X^(0) = f_θ(I, C)                        frozen M1.6 initialiser, prior path only
r_k   = I_k − A_k(X^(t))                 per-view residual, linear mass units
G^(t) = Σ_k A_k*(w_k r_k / s_k)          backprojected residual
S^(t) = Σ_k A_k*(w_k M_k)                coverage / sensitivity
u^(t+1) = u^(t) + γ tanh(Δ_φ(u^(t), G^(t), S^(t)))
X^(t)  = M̂ · softmax(u^(t))              M̂ from the frozen mass head
```

## 2. Physical and pixel-grid contract

D-001 holds unchanged. Everything R1 touches is an **intrinsic stellar-mass**
quantity:

| symbol | quantity | units |
|---|---|---|
| `X` | intrinsic stellar-mass volume, `D³` voxels | a.u. (synthetic) |
| `A_k(X)` | intrinsic surface-mass-density projection through PSF `k` | a.u./length² |
| `I_k` | synthetic observation of that surface density | a.u./length² |
| `r_k` | difference of two surface mass densities | a.u./length² |

`I_k` is a synthetic observation of surface mass density, **not** a SKIRT or
JWST/Hubble intensity. No radiative-transfer operator exists in this code
path, so no intensity is ever compared with a mass projection.

**Resolution, explicitly.** The synthetic path has no 128×128 stage: volumes
are `D³` and images `3 × D × D` with `D = out_vox` (16 in the job spec, 32
default). The `128` in `galfold.volumes` is the `CORE` particle-volume grid
for TNG ingestion and is unrelated. No tensor is resized anywhere in R1, and
`MultiViewOperator` refuses a shape that does not match `out_vox` rather than
interpolating.

**Camera convention.** View `k` sums one volume axis (`x`, `y`, `z`), and the
image rows/columns are the remaining two axes in row-major order — the
convention of `synthetic.project_volume_axes` and `forward.project_volume`.
The system rotation is already baked into the volume, so no additional camera
matrix, roll, parity, or handedness enters. The PSF width is a per-system
property (one draw, applied to all three views); the operator therefore
carries a per-sample kernel, not a per-batch one.

## 3. Observation operator and its exact adjoint

For view `k` with LOS axis `a_k` and PSF width `σ_k`:

```
A_k = B_k ∘ P_{a_k}          P = axis sum (LOS integral), B = Gaussian PSF
A_k* = P_{a_k}* ∘ B_k*       P* = broadcast along the LOS axis
```

`B_k` is a separable Gaussian convolution with **replicated** borders, exactly
as `synthetic.gaussian_blur_numpy` builds the data. Replicated padding makes
`B_k` non-symmetric, so `B_k*` is *not* `B_k`: it is the transpose of the same
padded convolution, implemented as `conv_transpose2d` followed by folding the
replicated rows/columns back onto the borders. A naive "backprojection" that
reuses the forward blur would be wrong exactly at the boundary, which is where
an extended galaxy puts most of its residual.

Each sample keeps its own truncation radius `ceil(3σ_k)` and is normalised
within that support — matching the generator bit-for-bit. Normalising over a
batch-wide radius instead changes the kernel by ~1e-4 and would make the
operator a *different* operator from the one that produced the images.

**Verification** (float64, `tests/test_refine_operator.py`):

| check | result |
|---|---|
| `⟨P(X), y⟩ = ⟨X, P*(y)⟩`, all axes | ≤ 1.3e-15 |
| `⟨B(x), z⟩ = ⟨x, B*(z)⟩`, σ ∈ {0, 0.5, 1, 1.5, 2.5} | ≤ 2.2e-15 |
| stacked `⟨A(X), r⟩ = ⟨X, A*(r)⟩`, per-sample σ | ≤ 1e-11 |
| operator reproduces the dataset's clean projections | ≤ 1e-9 |
| operator reproduces the generator's blurred views | ≤ 1e-9 |
| batched per-sample blur == dataset scalar convention | bit-identical |
| coordinate frame: cyclic axis permutation maps views exactly | ≤ 1e-12 |
| observed noise std vs declared `noise_frac × mean` | 0.5×–2× |

## 4. Refinement module

* compact 3D residual CNN: `Conv3d(3→16,3) → SiLU → 2 × residual block → Conv3d(16→1,1)`;
* **shared across iterations** — a two-iteration R1 has exactly the same
  refiner parameters as a one-iteration R1 (29,041 each; asserted in tests);
* output layer zero-initialised, so the first update is exactly zero and R1
  starts as the baseline (measured max change 7e-10 at init);
* update bounded: `γ tanh(Δ)` with `γ = 0.5` caps each logit change;
* non-negative mass: `p = softmax(u)` over the flattened grid;
* total mass preserved: `M̂` comes from the frozen mass head and multiplies a
  normalised distribution, so refinement cannot change it. **Total-mass error
  is therefore reported separately and is not a claimed benefit of R1.**

Inputs are `(u, G, S)` in dimensionless form: residuals are divided by each
view's own mean observed signal, and inverse-noise weights
`1/max(noise_frac, 1e-2)²` are normalised over present views. No per-image
normalisation is used anywhere, so absolute signal scale is preserved.

## 5. Training pathway and objective

The initialiser is frozen; only the refiner trains. `z` is drawn from the
**prior** `p(z|I)` during training, so the refiner is fitted on exactly the
initial reconstructions it will see at deployment. The baseline's own
prior/posterior gap is inherited, not introduced, and R1 cannot repair an
initialiser it never trains — a documented trade-off, not a hidden one.

```
L = L_volume + λ_proj · L_observation
L_volume      = spatial_nll(final p, target_frac)         nats / system
L_observation = mean over present views of
                mean((A_k(X) − I_k)²) / mean(I_k²)         dimensionless
```

`λ_proj = 1.0` is the only new weight and the only new term: no radial,
gradient, Wasserstein or adversarial losses were added. The baseline's mass
term is absent because the mass head is frozen (no gradient reaches it).

Precision: FP16 autocast + `GradScaler` on CUDA only; mass normalisation,
softmax, projection accumulation and the losses stay FP32; BF16 is not
assumed (Tesla T4 has no native BF16 Tensor Cores). CPU path is FP32.

## 6. Controlled experiment (CPU, local, no GPU)

60 synthetic systems, `D = 16`, split by system id (42/9/9, D-002), one M1.6
initialiser trained once (200 steps), then two refiners with identical budgets
(200 steps, batch 8, lr 1e-3, `λ_proj = 1`). "Baseline" is iteration 0 of R1:
the same frozen initialiser and the same prior-only deterministic inference.

Test split, **3 seeds** (mean ± std over seeds; n = 9 systems per seed):

| variant | TV ↓ | projection rel-MSE ↓ | enclosed-mass L1 ↓ |
|---|---|---|---|
| baseline | 0.4528 ± 0.0268 | 0.4117 ± 0.1328 | 0.0415 ± 0.0037 |
| R1, 1 iteration | 0.3842 ± 0.0333 (**−15.1 %**) | 0.2704 ± 0.0857 | 0.0272 ± 0.0015 |
| R1, 2 iterations | 0.3464 ± 0.0300 (**−23.5 %**) | 0.1979 ± 0.0639 | 0.0201 ± 0.0009 |

Validation split, same seeds: 0.4453 → 0.3636 (−18.3 %) → 0.3131 (−29.7 %).
TV is better for **every** variant in **every** seed (`runs/r1_aggregate_*.json`
records `improves_in_every_seed: true`), and per system R1-2 improves 26 of the
27 held-out systems across the three seeds (9/9, 9/9, 8/9) — the means are not
carrying a hidden subset of regressions. The improvement is monotone in the
iteration count, and it appears in 3D quantities (TV, enclosed-mass profile,
half-mass radius error 0.085 → 0.047 in seed 0), not only in the projection
term — a lower projection loss alone is explicitly not accepted as evidence.

Sensitivity (seed 0, test split): TV with 1 / 2 / 3 views = 0.415 / 0.375 /
0.370, i.e. the refiner does use additional views; at 15 % noise R1-2 still
improves TV (0.486 → 0.372).

**Robustness control.** With a 3× longer initialiser schedule (600 instead of
200 VAE steps, seed 0) the baseline moves only slightly (test TV 0.4837 →
0.4634) and R1 still improves it by 15.0 % (1 iteration) and 26.3 % (two),
so the gain is not an artifact of a badly under-trained initialiser — though
it does show the initialiser saturating at this data scale.

**What this is not.** Nine held-out systems per seed, synthetic data, one
architecture size, one loss weighting, 200 refiner steps, CPU FP32, and no
hyper-parameter search. Consequences that are stated rather than glossed over:

* **No per-morphology-family claim.** The test split holds 9 systems spread
  over 5 families, so a per-family mean rests on 1–3 systems. The evaluation
  code records `tv_by_family` / `projection_by_family`, and this note does not
  interpret them.
* **No out-of-field-of-view behaviour is tested**, because the synthetic
  observation has no out-of-FOV model: every pixel of the `D × D` grid is
  observed, and the PSF is an infinite-support-in-principle Gaussian truncated
  at `3σ` with replicated borders. What *is* tested is absent/degenerate views
  (masked to zero) and the mask plumbing itself. A real instrument would need
  its own valid-pixel mask and vignetting model, which this operator does not
  claim to supply.
* It is a controlled demonstration on a small sample, not a population-level
  result and not a claim about TNG, SKIRT or JWST data.

## 7. Joint multi-view null space

A single-view depth permutation proves nothing about the multi-view problem:
it leaves one axis sum invariant while the other two change. The honest
construction is a vector in the kernel of the stacked operator
`A = [A_x; A_y; A_z]`, obtained by SVD on the `3D² × D³` matrix (non-trivial
for `D ≥ 4`). With a strictly positive baseline `c` and `t ≤ amplitude/max|v|`,
the pair `(c + t·v, c − t·v)` is non-negative, has equal total mass, and has
identical projections **in every view, including through the PSF**.

Measured (`D = 16`, amplitude 0.9): `TV(a, b) = 0.0171`, projection agreement
`1.0e-17`, total-mass difference `0.0`, both members strictly positive.

Consequences:

* The multi-view ambiguity floor for any image-only predictor is
  `TV(a,b)/2 ≈ 0.0051` on this pair — far below R1's remaining TV error
  (~0.35). The residual error is therefore **not** at the information floor;
  there is real head-room left, which is why the improvement above is not a
  saturation effect.
* The kernel is closed under axis reversal, so a kernel member's flip is also
  an exact multi-view ambiguity (TV 0.0122–0.0129, projections agree to
  ~5e-18). This is a *stronger* ambiguity class than the classical single-view
  permutation and it is reported as such.

## 8. Verified vs not verified

**Implemented and tested** (81 R1 tests; full suite green):
forward/adjoint dot-product identity; operator-vs-generator agreement;
non-negative mass; total-mass preservation; bounded updates; zero first
update; weight sharing across iterations; finite gradients through the loop;
determinism of prior-mean inference; missing-view handling; consistent
permutation invariance and observation/axis mismatch sensitivity; view-count
dependence; joint null-space construction; coordinate-frame consistency under
axis permutation and in-plane transposition.

**Implemented but not experimentally validated**: FP16 autocast + GradScaler
(no GPU available; the CPU path is what ran); multi-seed hyper-parameter
robustness; larger `D`.

**Proposed, not implemented** (deliberately out of scope): pair
representation, attention, diffusion, confidence head, learned `γ`, SKIRT/JWST
observation model, CAMELS ingestion.

**Blocked / not attempted**: anything requiring radiative transfer or real
observations — the observation operator is a mass-projection operator and must
not be pointed at intensity data.

## 9. Reproduction

```bash
# unit + integration tests (no GPU)
python -m pytest tests/test_refine_operator.py tests/test_iprr.py tests/test_r1_experiment.py -q

# controlled comparison, one seed (~40 s on CPU)
python scripts/experiments/run_r1_comparison.py \
    --n-systems 60 --out-vox 16 --vae-steps 200 --refiner-steps 200 \
    --seed 0 --out runs/r1_compare_seed0.json

# aggregate across seeds
python scripts/experiments/aggregate_r1_runs.py runs/r1_compare_seed*.json \
    --split test --out runs/r1_aggregate_test.json
```

## 10. Files

Added: `src/galfold/refine.py`, `src/galfold/models/iprr.py`,
`src/galfold/r1_training.py`, `src/galfold/r1_evaluation.py`,
`scripts/experiments/run_r1_comparison.py`,
`scripts/experiments/aggregate_r1_runs.py`,
`tests/test_refine_operator.py`, `tests/test_iprr.py`,
`tests/test_r1_experiment.py`, this note.

Modified: `docs/DECISIONS.md` (D-018 appended), `docs/WORK_LOG.md` (cycle
record). **No existing module was changed**: `forward.py`, `synthetic.py`,
`multiview_cvae3d.py`, `evaluation.py` and `training.py` are untouched, so the
M1.6 baseline and its evaluation pathway remain exactly as they were.
