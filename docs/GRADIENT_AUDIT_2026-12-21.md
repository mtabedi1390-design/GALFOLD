# GALFOLD gradient audit — 21 December 2026

**Scope:** the hand-written backward pass of `src/galfold/models/cvae3d.py`.
**Status:** the analytic gradients are verified against central finite
differences across every parameter and every objective term. This is a
numerical-correctness audit; it is not evidence of model quality.

This document supersedes the reference to `docs/GRADIENT_AUDIT_2026-12-18.md`
in the M1.5 handoff material. That file was part of the original OpenHands
export and was **not** included in the GitHub import
(`docs/REVIEW_AND_IMPORT_2026-12-18.md`); the derivation and findings below
restate what is recoverable from the import and add the audit the handoff
itself recommended as the next step.

---

## 1. Background: the original defect and its correction

The original M1.5 run used an analytic Gaussian KL derivative that omitted
the squared mean-offset term with respect to the prior log-variance. For

```
KL = 0.5 * (lv_p - lv_q + (exp(lv_q) + (mu_q - mu_p)^2) / exp(lv_p) - 1)
```

the correct derivatives are

```
d KL / d lv_q = 0.5 * (exp(lv_q) / exp(lv_p) - 1)
d KL / d mu_q = (mu_q - mu_p) / exp(lv_p)
d KL / d lv_p = 0.5 * (1 - (exp(lv_q) + (mu_q - mu_p)^2) / exp(lv_p))
```

The historical code used `0.5 * (1 - exp(lv_q)/exp(lv_p))` for
`d KL / d lv_p`, dropping `(mu_q - mu_p)^2 / exp(lv_p)`. The branch
`codex/m1.5-cvae-gradient-audit` corrected the derivative and propagated the
chain rule through the clipped log-variance outputs with explicit
inside-bounds masks. The first finite-difference failure in the historical
test was `Wp1`, consistent with the defect.

The recorded M1.5 training metrics (NLL ≈ 9.76, TV ≈ 0.52, mass ratios
0.95–1.23) were produced **before** this correction and remain invalid as
model-performance evidence.

## 2. Defects found and repaired in this audit

### 2.1 Projection-consistency gradient and loss disagreed (repaired)

The projection term (historically disabled, `w_proj = 0`) reported

```
L_proj = mean((proj - target)^2)          # mean over all elements
```

but its analytic gradient was scaled by `element_count / batch_size`
relative to that mean and the reported loss omitted `w_proj` entirely.
Consequences if the term were ever enabled: the projection gradient would
enter `n` times too strong relative to the other terms, and the logged
loss would not match the optimised objective.

**Repair** (`cvae3d.backward`): the gradient is now exactly that of
`w_proj * mean(residual^2)` over all `(sample, pixel)` elements, the
reported loss includes the same `w_proj` factor, and a
`projection_mse` component was added to the returned loss dictionary so
the logged total decomposes correctly.

### 2.2 Audit coverage was too narrow (extended)

The historical check examined one coordinate (`(0, 0)`-style index) of ten
weight matrices with `eps = 0`. Biases were never checked; the
reparameterisation path contributed nothing because `eps` was zero; the
projection branch was never differentiated; and a single coordinate per
parameter cannot localize a defect that depends on activation patterns.

## 3. Audit performed (this integration)

New test module `tests/test_cvae3d_gradients.py` (9 tests):

1. **Every parameter × four coordinates × five objective configurations.**
   All 20 parameter arrays (10 weight matrices and 10 bias vectors) are
   checked at first/quarter/middle/last coordinates under
   `spatial_only`, `mass_only`, `kl_only`, `projection_only`, and
   `combined` (`w_spatial=1, w_mass=1, w_kl=0.01, w_proj=0.5`) weights,
   with a **non-zero** `eps` so the reparameterisation path
   `z = mu_q + exp(0.5 lv_q) * eps` is active. Central differences
   (`h = 1e-5`) must agree with the analytic gradient to
   `1e-5 * max(1, |numeric|)`. All configurations pass.
2. **Loss decomposition.** The reported `total` equals the exact weighted
   sum of `spatial_nll`, `mass_huber`, `kl`, and `projection_mse`.
3. **Projection scaling regression.** Doubling `w_proj` doubles both the
   reported loss and every gradient entry — the direct regression test
   for the §2.1 repair.
4. **Reparameterisation path.** With `eps != 0` the encoder
   log-variance gradients differ from the `eps = 0` run, proving the
   decoder loss reaches `lv_q` through `z`.
5. **Clip bounds.** Inside `(-8, 6)` the clipped heads pass gradient
   (non-zero `Wq_lv`, `bq_lv`); pushed outside, the heads and their
   feeding weight matrices receive exactly zero gradient.

Additional training-level check: `tests/test_cvae3d_training.py` runs the
M1.5 Adam loop on a controlled synthetic projection-closure problem
(12 smooth-blob targets, LOS-projection inputs, fixed seeds, 300 steps).
The corrected gradients reduce every term of the objective:

| quantity | initial | after 300 steps |
|---|---:|---:|
| total | 18.91 | 5.20 |
| spatial NLL | 6.45 | 5.18 |
| mass Huber | 12.25 | 0.008 |
| KL | 20.71 | 0.62 |
| posterior TV to target | — | 0.14–0.33 per sample |

The KL term stays bounded (0.62), in contrast to the historical
pre-correction run whose KL climbed to 7629 by step 250. This experiment
is a synthetic software closure only; its numbers are not comparable to
the real-DR2 M1.5 metrics and establish no astronomical claim.

## 4. What this audit does not establish

- **No model-quality claim.** Gradient correctness is necessary, not
  sufficient. The historical M1.5 metrics remain invalid; the spatial
  reconstruction in that run was poor (TV ≈ 0.52) even before the
  gradient bug was known.
- **Clip-boundary kinks.** Finite differences are not asserted exactly at
  the clip thresholds (`-8`, `6`), where the clipped function has a kink
  and the subgradient choice is convention, not measurement.
- **Single coordinates per parameter are sampled**, not every element;
  coverage is four spread coordinates × 20 parameters × 5 objective
  configurations = 400 checked gradients, plus the structural
  scaling/decomposition tests.
- **No PyTorch cross-check.** The handoff recommended porting the same
  contract to plain PyTorch and validating with float64
  `torch.autograd.gradcheck`. That port was **not** performed in this
  integration: this environment has no CPU-only PyTorch wheel channel
  available, and a CUDA-weighted install is inappropriate for a 2-core
  runner. The NumPy reference remains the verified implementation.
- **No canonical-data or cross-galaxy validation** of any kind follows
  from this audit.

## 5. Commands executed (21 December 2026, local sandbox)

```bash
python -m pytest -q tests/test_cvae3d_gradients.py   # 9 passed
python -m pytest -q tests/test_cvae3d_training.py    # 1 passed
python -m pytest -q                                  # full suite, see
                                                     # docs/BRANCH_INTEGRATION_AUDIT.md
```

## M1.6 regression coverage (2026-12-21, later)

The M1.6 PyTorch line pins every defect class recorded above with
permanent regression tests in `tests/test_cvae3d_torch_reference.py`:

- **Prior-head KL terms (`Wp1`/`Wp2`/`Wp3`)** — `test_fd_regression_prior_head_kl_terms`
  re-derives central finite differences on the prior head in the failure
  regime (`mu_q != mu_p`, `lv_p` far from `lv_q`) and
  `test_kl_gradients_match_closed_form` checks the closed-form derivatives
  against autograd in three regimes.
- **Projection-branch posterior terms** —
  `test_fd_regression_projection_branch_posterior_terms` runs FD on
  posterior and decoder parameters with `w_proj > 0`.
- **Full analytic-backward equivalence** —
  `test_parameter_gradient_equivalence_vs_numpy` compares torch autograd
  to the NumPy analytic backward for every parameter with the projection
  term both off and on.

See `docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md` §2.1 for the recorded run.
