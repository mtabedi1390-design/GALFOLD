# M1.6 — Verification Record and Experiments

Date: 2026-12-21. Branch: `arena/3025b694-galfold` (from `28bb60a`).
Companion documents: `docs/M1_6_MODEL_AUDIT.md` (10-question audit),
`docs/DECISIONS.md` D-013…D-017, `docs/GRADIENT_AUDIT_2026-12-21.md`
(historical defect record).

## 0. Evidence classes (what this document does and does not contain)

| class | status in M1.6 |
|---|---|
| **Software verification** | ✅ achieved: NumPy↔PyTorch equivalence, gradcheck, FD, full test suite |
| **Synthetic reconstruction** | ✅ achieved: held-out synthetic systems, prior-only vs baseline, sensitivity, ambiguity bounds |
| **Simulation evaluation** (TNG50/DR2) | ❌ blocked: no data, no credentials in this environment (§6) |
| **Population generalisation** | ❌ not attempted: needs many independent real systems |
| **Real observational validation** | ❌ not attempted |

No calibration/coverage claim is made anywhere (verification gate 6 is not
satisfied — sample spread is reported descriptively only). Posterior-assisted
numbers are never presented as image-only performance.

## 1. Environment (as measured)

- 2 CPU cores, 3 GB RAM, no GPU (`torch.cuda.is_available() == False`),
  11 GB free disk at end of run; Python 3.11.2, numpy 2.4.6,
  torch 2.16.0+cu132 (CPU usable), pytest 9.2.0.
- `keyring` not installed → the model-mesh test skips (expected).
- No TNG50/DR2 data files and no data credentials anywhere in the
  filesystem (depth-5 scan); `GH_TOKEN`/`GITHUB_TOKEN` only.
- torch is an **optional** extra (`galfold[torch]`); torch tests
  `importorskip`, so CI without the extra skips them by design.

## 2. Software verification

### 2.1 NumPy ↔ PyTorch reference equivalence (D-013)

`tests/test_cvae3d_torch_reference.py` — **11 passed**:

| test | proves |
|---|---|
| `test_forward_equivalence_prob_and_mass` | decoded `prob`, `log_mass` match NumPy at rtol 1e-12 (float64) |
| `test_sampling_equivalence_posterior_path` | μ, lv, and sampled z match NumPy (same eps draw) |
| `test_loss_components_equivalence_with_and_without_projection` | every loss component (incl. projection on/off) matches NumPy's reported losses at 1e-11 |
| `test_parameter_gradient_equivalence_vs_numpy` (w_proj 0.0 and 0.3) | **torch autograd ≡ verified NumPy analytic backward** for all 20 parameter tensors, rtol 1e-7 / atol 1e-10 |
| `test_gradcheck_inputs_x_summary_eps` | `torch.autograd.gradcheck` on (x, summary, eps) |
| `test_gradcheck_all_parameters` | `gradcheck` over **every** parameter via `torch.func.functional_call` |
| `test_kl_gradients_match_closed_form` | KL grads vs independent hand-derived formulas in three regimes incl. the historical failure shape (lv_p far from lv_q, μ_q≠μ_p) |
| `test_fd_regression_prior_head_kl_terms` | central FD on Wp1/Wp_lv/Wp_mu/bp_* — the block whose KL derivatives were dropped pre-audit (first FD failure `Wp1`) |
| `test_fd_regression_projection_branch_posterior_terms` | central FD on posterior + decoder params with `w_proj>0` — the projection-branch defect class |
| `test_reference_requires_explicit_eps_for_reproducibility` | interface contract (explicit randomness) |

**Deliberate differences from the NumPy reference (documented in
`cvae3d_torch.py`):**
1. `torch.clamp` passes the subgradient at the exact clip boundary
   (±8/6) whereas the NumPy backward masks strictly inside the open
   interval — identical everywhere except the measure-zero boundary;
   equivalence tests use interior values.
2. `forward` returns `cache=None` (autograd needs no activation cache).
3. Parameters are raw `(in,out)` `nn.Parameter`s (no `nn.Linear`
   transpose), so the port stays mechanical.

### 2.2 Improved model and operators

- `tests/test_multiview_cvae3d.py` — **11 passed**: config validation;
   masked view fusion (mask semantics + corrupted-view invariance);
   **interface separation** (prior cannot accept a summary; posterior
   rejects wrong summary dims); distributional outputs; reproducible
   sampling with genuine stochasticity; image-conditioned decoding;
   dtype contract; objective components/backward; KL-warmup accounting;
   **gradcheck on objective inputs and on all parameters** (tiny config);
   total-objective consistency.
  - *Design note:* the model uses smooth **SiLU** activations. ReLU with
    zero biases produced exact zero pre-activations whose kink makes
    gradcheck disagree with the numerical Jacobian by construction; this
    is documented in the model docstring (D-014 rationale).
- `tests/test_forward_operator.py` — **10 passed**: axis/mass-accounting
   contracts, zero-sigma identity, interior mass conservation, **torch↔numpy
   blur parity (rtol 1e-10)**, observation-stage metadata contract,
   relative-MSE scale invariance, gradcheck on projection + blur +
   observation paths.
- `tests/test_synthetic.py` — **10 passed**: SO(3) rotations, all five
   families, projection mass accounting (Σ views = total mass to 1e-10),
   observation separation, summary transform, **fixed-scale input
   features** (regression against the M1.5 per-image max-normalisation
   defect), split determinism/disjointness, dataset reproducibility and
   unit/quantity metadata.
- `tests/test_training_evaluation.py` — **13 passed**: loss reduction,
   seed determinism and seed sensitivity, view-dropout robustness, config
   validation, checkpoint round-trip (bit-identical outputs),
   environment metadata, **mode labelling** (prior/posterior flags),
   mean-baseline train-statistics contract, null-space invariance/floor
   bookkeeping, leakage guard, and the D-017 projection-units regression.

### 2.3 Full suite (recorded run)

```
$ /home/user/venv/bin/python -m pytest -q
169 passed, 2 skipped in 16.73s
```
Skips (both expected): `test_sensenova_international` (keyring absent),
`test_leakage_control` (DR2 atlas absent — the §6 blocker, not a defect).
Before the final edits the suite was re-run; exact final count is
re-producible with the command above.

## 3. Audit probes (A1–A4)

Reproduce: `python scripts/analysis/m1_6_audit_probes.py` (pure NumPy).
Config identical to `tests/test_cvae3d_training.py` closure (12 blobs,
300 Adam steps, lr 3e-3, seed 0, w_kl=0.01). Quoted results are in
`docs/M1_6_MODEL_AUDIT.md` Q3/Q4 (posterior 0.222 / noisy-x 0.608 /
wrong-summary 0.227; prior 0.222 vs mean baseline 0.528; sample diversity
0.032; σ(z)≈0.14 vs μ-spread 2.04).

## 4. Synthetic reconstruction experiment

### 4.1 Discarded iteration (why D-017 exists)

The first full run (`outputs/m1_6/`, 600 steps) exposed a
**quantity mismatch**: the projection term compared unit-sum `prob`
against mass-unit `clean_views`, so its value sat ≈1.0 (pure scale
mismatch) and its gradient was numerically negligible. The run's TV/mass
numbers remain valid but its projection metrics were meaningless and its
`w_proj` had no effect. This was fixed (predicted mass =
`prob·exp(log_mass)` vs mass-unit projections, dimensionless relative
MSE) and pinned by
`test_baseline_projection_mse_zero_for_identical_train_eval` (D-017).

### 4.2 Recorded run (run2, corrected)

Command (CPU, 439.3 s wall):

```bash
python scripts/experiments/m1_6_torch_multiview_synthetic.py \
  --out outputs/m1_6_run2 --steps 2000 --n-systems 96 \
  --log-every 250 --n-samples 8 --scheduler cosine
```

Setup: 96 synthetic systems (5 families), D=32³ grid, splits by system id
67/14/15 (leakage-checked), 3 views each, PSF σ∈[0.5,1.5] px + 5 % noise
observation stage, inputs `log1p(I/i0=1)` (fixed scale), latent 16,
decoder 8³→32³ conv refinement, Adam lr 3e-3 + cosine, KL warmup 100
steps to β=0.01, `w_proj=0.5`, view dropout 0.1, float32, seed 0.
Full record: `outputs/m1_6_run2/m1_6_results.json` (untracked; key
numbers below).

**Test-split results (15 held-out systems):**

| evaluation | TV ↓ | mass rel.err ↓ | projection rel.MSE ↓ | sample diversity (TV) |
|---|---|---|---|---|
| **prior-only** (deployable) | **0.3949** | **0.0586** | **0.2946** | 0.148 (voxel σ̄ 7.4e-6) |
| posterior-assisted (uses target summary) | 0.3626 | 0.0622 | 0.2506 | n/a (1 draw) |
| mean-predictor baseline (train stats) | 0.4129 | 0.6421 | 1.0340 | 0 |
| prior-only, +30 % extra noise | 0.4384 | 0.0769 | 0.3075 | 0.102 |
| prior-only, first view only | 0.3937 | 0.0682 | 0.2727 | 0.136 |

Reading:
- The deployable prior **beats the trivial baseline on all three shape/
  mass metrics** (TV −4.4 % relative, mass error 11× lower, projection
  consistency 3.5× better). This is synthetic-reconstruction evidence on
  held-out systems — not simulation or real-data evidence.
- Posterior > prior (0.363 vs 0.395): the target summary still helps;
  the gap is reported, not hidden (Q3 discipline).
- Observation noise degrades TV by +0.044 and shrinks sample diversity;
  dropping two of three views barely changes TV — the three orthogonal
  views of one system are highly redundant, so this ablation is weak;
  recorded as-is, not over-interpreted.
- Per-system prior TV ranges 0.142–0.717 (heterogeneous difficulty;
  disks/clumpy systems are harder) — mean-only reporting would hide this.

**Training trajectory:** total loss 8.64 (step 250) → 8.27 (step 2000);
NLL 8.45 → 8.13; mass Huber 0.038 → 0.004; KL 0.099 → 5.62 (the
posterior–prior gap **widens** over training under β=0.01 — a recorded
limitation; the prior lags the posterior). Val prior TV plateaued ≈0.54
(val split is genuinely harder than test: per-system TVs differ);
best val TV 0.538 at step 750.

**Null-space / non-identifiability (z-axis slice permutation):**
projection invariance error **3.5e-18** (exact in float64); mean
irreducible floor (TV(pair)/2) **0.3414**; model mean worst-member TV
**0.7081** ≈ 2.1× the floor. The model is *not* at the information-theoretic
bound — the floor is a lower bound for any image-only predictor, and the
gap to it is head-room, not a failure. No claim of ambiguity quantification
beyond this pair construction.

### 4.3 What was verified vs demonstrated

- **Verified (software):** equivalence/gradcheck/FD (§2), deterministic
  re-runs (identical histories for identical seeds), checkpoint
  round-trip, split leakage guard, quantity/unit contracts.
- **Demonstrated (synthetic):** prior beats mean baseline on held-out
  synthetic systems; posterior>prior gap; noise sensitivity; exact
  projection-null-space floor; mass recovery ≈6 % median-ish mean error.
- **Not demonstrated:** anything on TNG50/DR2; calibration; population
  generalisation; performance at 64³; real intensity inputs.

## 5. Reproducibility

```bash
# audit probes (numpy only)
python scripts/analysis/m1_6_audit_probes.py
# focused verification (torch extra installed)
python -m pytest tests/test_cvae3d_torch_reference.py \
  tests/test_multiview_cvae3d.py tests/test_forward_operator.py \
  tests/test_synthetic.py tests/test_training_evaluation.py
# full suite
python -m pytest -q
# experiment (≈7.5 min on 2 CPU cores)
python scripts/experiments/m1_6_torch_multiview_synthetic.py \
  --out outputs/m1_6_run2 --steps 2000 --n-systems 96 \
  --log-every 250 --n-samples 8 --scheduler cosine
```

Checkpoints store: model config, train config, step, full history, split
membership, dataset identity (n, grid, seed, families, units), and
environment versions (`galfold.training.environment_metadata`). Seeds:
dataset 0 (builder), splits 1, training 0, evaluation seeds offset
deterministically inside the script. Outputs land in git-ignored
`outputs/`.

## 6. Real-data readiness (exact blocker)

Environment scan (depth-5 across `/home /opt /srv /data /mnt /workspace
/tmp`, excluding venv/.git): **no HDF5/FITS/TNG/DR2/atlas/cutout files
exist**; no `TNG_API_KEY` or equivalent in the environment; only
repo documentation mentions TNG. Therefore:

1. **Canonical target** — TNG50-1 snap 99, subhalo 503987 (ID and
   expected sorted-ID SHA-256 `9cd5d310…` per `PHASE_1_PAIRING_RESULT`):
   cannot be fetched or verified here. The previous credential is
   documented as compromised/rotated and must not be used; a fresh,
   user-provisioned credential is required.
2. **DR2/SKIRT atlas** — canonical input identity expects
   `canonical_cutout_with_ids.hdf5` (sha `a8174f…`) and atlas file
   (sha `41f1bc…`, per the integration audit): absent; acquisition code
   (`build_canonical_input_from_tng_api.py`,
   `run_estimator_ground_truth_validation.py`) is unrecoverable and must
   be rewritten against the live API before any real-data claim.
3. **Storage** — 11 GB free at end of M1.6 (venv≈ 8.6 GB of the used
   9.4 GB). Any cohort download must declare a budget first (standing
   rule: no silent large downloads).

**Single-galaxy limitation (standing):** even with the canonical galaxy,
its 4–5 correlated views are *one* galaxy — rotations/views never create
independent identities; no population claim is possible from it.

**Derived dataset requirements for the next stage** (from the M1.6
experiment design, not from unavailable data):
- *Pipeline validation:*1 system (canonical galaxy) + its views →
  end-to-end real-input smoke; metrics identical to §4.2 minus baseline
  claims.
- *Simulation-evaluation evidence:* ≥ 50–100 **independent** systems with
  ≥ 3 views each (matching the 96-system synthetic design so metrics are
  comparable), split by subhalo id with the existing leakage guard;
  per-system storage to be measured on first acquisition (budget within
  the 11 GB free, or extend storage explicitly).
- *Population generalisation:* multiple snapshots/simulations only after
  single-simulation evaluation passes; temporal lineage reviewed per
  verification gate 7.

## 7. Known limitations (current)

1. Posterior–prior KL grows during training (β=0.01 too weak to keep the
   prior tracking a strengthening posterior) — prior-only TV would likely
   improve with KL capacity/schedule work.
2. Grid is 32³ (CPU-scaled); 64³ runs untested; coarse ladder is a
   config option but unexercised at scale.
3. Inputs are single-channel surface-density observations, not multi-band
   intensities; no radiative transfer or instrumental model.
4. Null-space demo covers slice permutations along one axis only (exact
   and sufficient to prove non-identifiability; not a full ambiguity
   characterisation).
5. Sample diversity is reported descriptively; **no calibration claim**.
6. Val split (14 systems) is small and harder than test; best-val model
   selection is noisy (final model reported, not best-val).
7. CI without the torch extra skips the torch tests — the recorded
   evidence above comes from this environment with torch installed.

## 8. Integration record

- Branch: `arena/3025b694-galfold` (from `28bb60a` = previous main tip);
  recoverable backups `backup/pre-m1.6-28bb60a` and tag
  `backup/m1.6-base` created before work started.
- **PR #13** → `main`, merged `9062ce4` (2026-12-21T12:11:23Z).
  Commits: `33d342a` (M1.6 implementation + docs), `e744ded` (CI
  collection fix: `importorskip("torch")` in the reference test — the
  first PR head failed CI because pytest 9 re-raises ImportError raised
  inside an `importorskip`'d module when the module exists-but-fails;
  with torch truly absent (CI's case) it skips correctly; both paths
  verified locally: with torch **170 passed, 2 skipped**; torch-absent
  simulation **124 passed, 6 skipped**, exit 0).
- CI on PR head (run `50797409752`): pass on Python 3.10, 3.11, 3.12.
- Post-merge CI on `main` (run `50797734933`): **success**.
- Diff review:24 files / +4080 lines then +2/-1; secret scan clean;
  no checkpoints or datasets committed (`outputs/`, `dist/` ignored);
  wheel `galfold-0.1.0-py3-none-any.whl` builds; YAML parses.
