# 08 — Adversarial review and final verdict

Schema: `galfold.training_readiness.adversarial_review/v1`
Machine-readable scorecard: `scorecard.json`.

The review is written against the package itself, not against the intention behind it. Each row
states how the failure would happen, what evidence exists, what it would cost, what is done about
it, and whether it blocks a controlled training run.

Severity: **critical** = invalidates the target or the evaluation; **high** = produces wrong
numbers silently; **medium** = misleads a reader but the numbers stay right; **low** = cosmetic or
process.

## The 18 failure classes

| # | Failure | Severity | Evidence (in this package) | Consequence if it happened | Action taken | Blocking? |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Domain truncation presented as total mass** — an 80 kpc cube reported as the galaxy's stellar mass | critical | doc 01: mass-weighted 9.87 % lost, worst 27.25 %, two galaxies > 20 % | every mass number becomes a lower bound reported as a total; the best-looking model is the one that ignores the halo | target formally defined as **in-domain**; prohibited-claims list; retention stratification in evaluation | no (closed by definition) |
| 2 | **Silent renormalisation** — rescaling the cube to hide the missing mass | critical | `target_diagnostics.renormalised = false` on 128/128; `test_voxelise_never_renormalises` | the target stops being mass; conservation becomes unfalsifiable | forbidden by contract, asserted per galaxy, re-checked in `mass_reconciliation.json` | no |
| 3 | **Intensity treated as mass** — a flux→mass conversion sneaks into the pipeline | critical | doc 02 A: no conversion exists; `project_mass` rejects MJy/sr | units become meaningless; a model could "explain" brightness as mass | contract rule + rejection paths + adapter emits no derived channel | no |
| 4 | **Unverified projection loss** — `L_proj` quietly on, teaching the model its own projection | high | doc 04 Q11: operator never validated against an observation; coverage 86–91 % per view | model optimises a wrong forward operator; errors look like physics | `lambda_proj = 0` in the spec **and** the adapter refuses `lambda_proj > 0` unless explicitly opted in (`test_a_positive_projection_weight_is_refused_by_default`) | no (closed in code) |
| 5 | **Double parity flip** — mirroring applied twice, so every galaxy is reflected | high | doc 02 C/D; `test_documented_plane_geometry_is_recovered_after_one_flip` compares sampled columns against the mirrored alternative | reconstructions are mirrored; every error metric degrades in a way that looks like model weakness | adapter applies the operator exactly once; involution test; geometry test distinguishes one flip from zero/two | no |
| 6 | **Absolute-orientation claim** — the 59/60 parity result read as "the sky orientation is verified" | critical | doc 02 F and preserved flags: `geometry_verified = false` | a scientific claim the evidence cannot support; the entire camera line is discredited | two flags kept separate; explicit list of what is *not* sufficient; reserved audit galaxies not reused | no for training; **yes** for any orientation claim |
| 7 | **Preprocessing leakage** — normalisation statistics fitted on val/test | high | doc 02 E: `fit_partitions = ["train"]`, 2 225 = 89×5×5 images, `validation_or_test_used = false` | optimistic validation, invisible in the metrics | frozen statistics, fail-closed loader, source split hash pinned | no |
| 8 | **Split leakage** — an image (or view) of a test galaxy appears in training | critical | doc 05: galaxy-level disjoint sets, 128 unique ids, no member hash shared across partitions, no duplicate target tensor | test metrics are meaningless | recomputed membership sha, image-hash cross-partition check, reserved camera-audit ids excluded | no |
| 9 | **Provenance gap** — a checkpoint cannot say which data, split or preprocessing produced it | medium | doc 05 G1/G2: preprocessing version is global, not per sample; voxel count is implied by shape | irreproducible results; ambiguous comparisons | manifest hash + split sha + normalisation version recorded in every checkpoint (doc 07 §6); adapter asserts shapes | no |
| 10 | **Mass-convention error** — `log10` read as `ln` (or the reverse) | high | doc 04 Q6: `pilot_dr2.py` uses `log10`, `volumes()` uses `exp`; the ratio is a factor of ~10²⁴ | reported masses are absurd or silently rescaled | adapter emits natural log; `test_mass_convention_is_natural_log_and_volumes_invert_it` pins it and shows the log10 reading is wrong | no |
| 11 | **Configuration drift** — model left at 32³ / 32 px / 1 channel defaults | high | doc 04 Q5/M4: both configs default to `out_vox=32`, `image_size=32` | training would silently target the wrong grid or fail on shape | adapter refuses mismatched `out_vox`, `image_size`, `image_channels`, target shape; `forward` refuses wrong image size | no |
| 12 | **Wrong model identity** — `MultiviewCVAE3D` (no camera input) presented as the geometry-aware V1 | high | doc 04 Q1: `MultiviewCVAE3D` has no camera argument at all; `train_model` is annotated for it only | the "geometry-conditioned" claim becomes false; ablations become meaningless | V1 pinned to `GCBPUModel` in doc 07; a run with another model is declared a different experiment | no |
| 13 | **Uncertainty over-claim** — 11 summary numbers reported as a per-voxel error map | medium | doc 04 Q7: radial bins + 3 scalars, no per-voxel sigma | users believe they have localised confidence they do not have | explicitly summary-level; calibration reported separately in doc 07 §5.1 | no |
| 14 | **Sub-voxel over-reach** — claims about structure inside 1.25 kpc | high | doc 03 §6: compact vs shell arrangements inside one voxel give **identical** 64³ grids; central voxel 19 % lower than at 128³ | fabricated resolution; unreproducible claims | non-claimable list; resolution re-check protocol; no resolution change proposed | no |
| 15 | **Overfitting / false generalisation** — 89 training galaxies, 18 test galaxies | high | doc 07 §5.3: training metrics never evidence; per-galaxy reporting required | a good training curve read as a scientific result | early stopping on val, per-galaxy test tables, baselines mandatory, explicit "no population-level generalisation" prohibition | no |
| 16 | **Evaluation without referents** — metrics reported with no baseline | high | doc 07 §5.2: constant-mass, band-sum, shuffled-image, camera-scrambled controls | a number with no meaning; a model no better than the median mass can look impressive | baselines mandatory in every result table | no |
| 17 | **Dataset drift** — silent regeneration or a hand-edited tensor | critical | doc 05 §4: contract versions per galaxy, builder refuses reuse across contracts, this mission wrote nothing under `docs/evidence/cohort128*` | results cannot be reproduced; comparisons across runs are invalid | versioned contracts, provenance hashes, membership sha recomputation | no |
| 18 | **Operational failure** — nondeterminism, unrepeatable compute plan, or a run started without authorisation | medium | doc 07 §6: measured 13 s/step, 2.6 GB, ≈ 10 min/epoch CPU; seeds and checkpoint metadata specified | irreproducible run; or the mission boundary is breached | deterministic ordering, seed 2027, artifact list, explicit "no GPU reservation", stop-and-wait for authorisation | no |

Additional prohibitions carried in from earlier missions and still enforced: do not tune camera
angles/rolls/signs on Cohort-128; do not use particle-derived oracle orientation; do not reuse the
10 reserved camera-audit galaxies as independent validation; do not discard the high-mass,
high-loss galaxies to improve a statistic (that would delete exactly the systems 229933, 282779,
117251 — all in train); do not mark a risk resolved because a document mentions it.

## The 10 conditions for `READY FOR CONTROLLED TRAINING`

| # | Condition | Result |
| --- | --- | --- |
| 1 | Target formally defined, reconciled against per-galaxy records, claims enumerated | **PASS** — doc 01, 5/5 claims reproduced exactly |
| 2 | Input→target audit complete (A–H), flags preserved | **PASS** — doc 02 |
| 3 | 64³ grid validated independently, non-claimable properties enumerated | **PASS** — doc 03 |
| 4 | Model audit complete, Version 1 model identified from source | **PASS** — doc 04, `GCBPUModel` |
| 5 | Cohort and provenance verified, splits recomputed | **PASS** — doc 05, 11/11 + 17/17 checks |
| 6 | No leakage: galaxy-level split, no shared image, train-only preprocessing | **PASS** — docs 02 E, 05 §2 |
| 7 | Metadata exposure audited, gaps declared and mitigated | **PASS with declared gaps** — doc 05 G1/G2 (non-blocking) |
| 8 | Losses inspected before use; no unverified projection term | **PASS** — doc 07 §4, adapter guard test |
| 9 | Evaluation protocol with baselines and per-galaxy reporting | **PASS** — doc 07 §5 |
| 10 | Every adversarial failure class has an action and no unresolved critical blocker | **FAIL** — class 1–18 are handled, but a **canonical training loop does not exist**, so the loop that would use this specification has never been executed on canonical data |

## Blockers

**B1 (blocking). No canonical training loop exists.** `galfold.training.train_model` trains
`MultiviewCVAE3D` on dict-shaped arrays; `scripts/train/pilot_dr2.py` trains a GCBP-U-shaped model
on a *different* dataset with a different mass convention. `canonical_adapter.py` closes the data
half and is covered by 12 tests (including a backward pass), but no code in the repository can
iterate the canonical dataset, compute `gcbp_objective`, step an optimiser and checkpoint the
result. This mission is forbidden from taking an optimizer step, so the gap cannot be closed
here — it must be closed by the next mission, with the smoke run described in doc 07 §6 as its
acceptance test.

**Closed during this mission:** unsafe `lambda_proj` default (adapter refuses it, tested), plane
operator applied once (adapter + tests), log10/ln ambiguity (adapter + tests), configuration
drift (adapter refusals), test-order contamination in `test_view_geometry.py` (fixed + 3
regression tests).

**Declared, not blocking:** metadata gaps G1/G2; the mass-loss tail (a definitional cost, not an
error); summary-level uncertainty; `geometry_verified = false` (which blocks *claims*, not
training); no independent NumPy mirror of GCBP-U.

## Final verdict

> **CONDITIONALLY READY — BLOCKERS REMAIN**

The scientific target, the input contract, the grid, the model identity, the cohort and the
evaluation protocol are now defensible and reproducible, and every number quoted in this package
is regenerated by a committed script. Two things are true and must be said together: the
*specification* is ready, and the *implementation* that would consume it does not exist yet. That
is one substantive blocker (B1), not a matter of polishing documentation.

The verdict is not `NOT READY` because nothing in the specification is unsound or unverified in a
way that would have to be undone; it is not `READY FOR CONTROLLED TRAINING` because a run today
would have to be improvised outside the specification, which is precisely how the log10/natural-log
and double-parity failures happen.

**Standing principle, unchanged: a successful audit is not permission to train.** This mission
stops here and waits for the owner's authorisation before any optimizer step, GPU allocation or
dataset regeneration.
