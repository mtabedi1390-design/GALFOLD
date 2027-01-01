## 1. What changed relative to `geolift/hvae-pr` (audit → repair)

The v1 branch claimed every component IMPLEMENTED/UNIT-TESTED. Re-auditing the
*source* (not the report) against the architecture brief found the following
defects; each is fixed and regression-tested in v2:

| # | Defect found in v1 source | Fix in v2 |
|---|---|---|
| 1 | Integrated forward hard-coded `mode=STUDENT` in the reasoner even when Teacher states were supplied; Teacher **pair** states were computed but never used | Teacher singles *and* pairs enter the reasoner in `TEACHER_ASSISTED` mode (zero-padded slots at Student inference); `ModalityError` otherwise |
| 2 | `view_bases` were never passed to the lifting; only axis-aligned views worked; fusion was a plain mean | real cameras everywhere (encoder conditioning, lifting, projection, recycling splat); reliability-gated fusion with disagreement / coverage channels |
| 3 | Lifting built voxel coordinates in reversed axis order relative to the npz view convention (view *k* sampled at a permuted pixel) | array-axis coordinate convention; `project_volume(v, axis_basis(k)) == v.sum(axis=k)` exactly; lifting reproduces the view pixel for every view (tested) |
| 4 | **StructureModule wrote children in parent-major blocks but the array was read as C-order** — the decoded volume was spatially scrambled relative to the target and the projections (mass conserved, geometry wrong) | `blocked_to_grid` places every child at its true position; one octant convention across split head, dense refinement, sparse refiner and Teacher targets; per-parent conservation verified independently |
| 5 | Adaptive 1024³/4096³ refinement used `logits=None` → uniform 1/8 splits (not learned); selection by an absolute mass threshold that died after one level | learned implicit-field splits, level-independent overdensity selection, learned gate, per-level cap, traceable reasons; reaches level 12 with <10⁻³ of the dense cells |
| 6 | Triangle updates targeted singles only; in 1-layer configs the triangle step was disconnected from the output | triangle→**pair** updates on terminal sparse edges + final pair→single aggregation (gradient audit) |
| 7 | Recycling feedback was passed into an ignored argument — the loop ran but the feedback never reached the reasoner; the posterior variance update never affected the output | feedback reaches the reasoner; density log-variance includes the fine posterior log-variance; `delta_logvar` receives gradients |
| 8 | Encoder scales 2 and 4 were computed but unused | multi-scale lifting (all three scales back-projected and fused) |
| 9 | Fine KL used N(0, I) for the fine level ("approx") | learned conditional prior p(z_f | z_c), exact closed-form KL (Monte-Carlo verified) |
| 10 | Trainer had no validation / checkpoint selection / resume; no AMP; all Teacher supervision dropped after stage A | per-epoch STUDENT-mode validation, best-by-TV checkpoint, resumable state (model/optimizer/scheduler/scaler/RNG), fp16 only where safe (masses fp32), Teacher *targets* as labels in every stage |
| 11 | `geolift_train` was not in the payload builder's allow-list → the Kaggle mode could never be dispatched | mode enabled; push-request parameters; data tier discovered on the kernel; remote unit tests; artefacts collected; checkpoints published as release assets |
| 12 | Canonical catalog schema had **no** SFT field; the genuine-star (SFT>0) filter existed only in one reader | schema 1.1.0 with `stellar_formation_time` + `genuine_star_filter`; `require_genuine_stars=True` fails closed; raw TNG cutout → canonical converter records wind-phase exclusions |

