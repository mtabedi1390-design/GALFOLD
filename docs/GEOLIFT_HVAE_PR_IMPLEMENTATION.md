# GeoLift-HVAE-PR — Implementation Contract (v2)

**Status:** IMPLEMENTED · UNIT-TESTED · INTEGRATION-TESTED on branch `geolift/hvae-pr-v2`.
GPU execution and training evidence classes are recorded in
`docs/GEOLIFT_HVAE_PR_STATUS.md` (the evidence ledger), never in this file.

This document is the engineering reference for the implementation in
`src/galfold/geolift/`: the architecture graph, the tensor / coordinate /
physical-unit / execution-mode contracts of every module, and the tests
that pin each contract.

## 1. Architecture graph (all components, all connections)

```
Image / Student path
  multi-view, multi-band images (B,V,Cb,H,W) + cameras (B,V,3,3) + masks
    → MultiScaleSpectralEncoder        scales 1, 1/2, 1/4; band + camera conditioning
    → GeometryAwareLifting ×3 scales   back-projection through the real camera bases,
                                        reliability-gated view fusion (+ disagreement,
                                        coverage channels); scales fused by projection
    → spatial Singles (B, G³, W+2)

Particle / Teacher path (training only)
  genuine-star particles (coords kpc, masses Msun; PartType4, SFT > 0)
    → HierarchicalParticleEncoder      per-level singles (frac, log ρ, sub-cell centroid,
                                        second moments), pair states on the reasoner graph,
                                        hierarchy mass fractions, child-fraction targets
    → ParticleTeacher.serve → Teacher Single (B,G³,8) + Pair (B,E,4) states

Geometric reasoning core
  Singles (+ feedback) ⊕ teacher slots (TEACHER_ASSISTED only)
    → SparsePairformer                 RBF pair geometry, sparse edge set (O(N) edges),
                                        pair→single messages, triangle→pair updates,
                                        final pair→single aggregation
    → h (B,G³,W), pairs (B,E,W)

Probabilistic reconstruction
  h → HierarchicalVariationalLatent    coarse q(z_c|x), fine q(z_f|x,z_c),
                                        learned conditional prior p(z_f|z_c), exact KL
    → StructureModule                  log-normal total mass, softmax splits root→coarse→fine
                                        (EXACT conservation; children placed at true positions)
    → MassConservingRefinement         dense refinement to the target grid, every split recorded
    → MassField (masses, density log-variance, hierarchy)

Observation feedback
  MassField → OrthographicCameraProjection (real cameras; mass-conserving; outside-FOV mass reported)
    → ObservationResidualConfidence    masked, noise-normalised residual + bounded confidence
    → IterativeRefinement              residual maps splatted back through the cameras → feedback
                                        features → Sparse Pairformer re-reasons → PosteriorUpdate
                                        (μ, log σ²) → re-decode  [K iterations]

Resolution hierarchy
  MassField → SparseOctreeRefiner      learned implicit sub-cell field, traceable selection,
                                        softmax splits; sparse octree with nominal level 10
                                        (1024³) and queryable level 12 (4096³); no dense tensor
    → AdaptiveMassField                point density / uncertainty, box mass, subvolumes, lineage
```

## 2. Cross-cutting contracts

### 2.1 Coordinates

* Volumes are indexed `[axis0, axis1, axis2]` (C-order). The voxel at array
  index `(i, j, k)` has coordinate `((i+0.5)/G·2−1, (j+0.5)/G·2−1, (k+0.5)/G·2−1)·E`
  in **array-axis order** (`E` = box half-extent, default 16.13 kpc).
* A camera is an orthonormal basis `M = [u v n]` (columns): `n` line of sight,
  `u` image-row direction, `v` image-column direction (`docs/CAMERA_FRAME_CONTRACT.md`).
  `geometry.axis_basis(k)` is the npz convention camera of view `k`
  (`views[k] == volume.sum(axis=k)`), and `project_volume(v, axis_basis(k))`
  reproduces that sum **exactly** (regression-tested).
* Child octants: `k → (axis0, axis1, axis2) = ((k>>0)&1, (k>>1)&1, (k>>2)&1)`
  (`structure.CHILD_OCTANT_ORDER`); the split head, dense refinement, sparse
  refiner and the Teacher's child-fraction targets all use this order, and
  `structure.blocked_to_grid` places every child at its true position.
* The absolute camera gauge (roll / parity / depth sign) against DR2 headers
  remains **unverified** (`GeometryStatus.camera_gauge_verified = False`).

### 2.2 Physical units and modalities

| Quantity | Symbol | Units | Modality |
|---|---|---|---|
| intrinsic stellar mass density field | ρ★(x) | Msun / kpc³ (mass per cell stored) | `STELLAR_MASS_DENSITY_3D` |
| projected surface mass | Σ★(u,v) | Msun / pixel (mass-conserving splat) | `PROJECTED_SURFACE_MASS_2D` |
| synthetic observation of Σ★ | — | PSF + noise applied to Σ★ | `SYNTHETIC_OBSERVATION_2D` |
| SKIRT radiative-transfer intensity | I_ν | MJy/sr | `SKIRT_RT_INTENSITY_2D` — **UNSUPPORTED** |
| telescope image | — | instrument units | `TELESCOPE_IMAGE_2D` — **UNSUPPORTED** |
| dark matter | — | — | out of scope |

`assert_same_modality` guards every residual / likelihood; the RT operator
raises `CapabilityError` unless a `RadiativeTransferEmulator.validate` report
from *held-out* SKIRT data has been recorded. A mass projection is never
substituted for RT intensity.

### 2.3 Mass conservation

Every split is `softmax(logits)` over the children, so
`Σ_children m = m_parent` up to float round-off (relative error ≤ 1e-5,
measured every epoch). Conservation is **monitored, never penalised**.

### 2.4 Execution modes

| Mode | Teacher inputs into reasoner | Teacher targets as labels | HDF5 access |
|---|---|---|---|
| `ReasonerMode.STUDENT` (inference) | forbidden (`ModalityError`) | allowed during training | forbidden (test monkeypatches `h5py`) |
| `ReasonerMode.TEACHER_ASSISTED` (training) | allowed | allowed | allowed (training data only) |

### 2.5 Data tiers (recorded in every artefact)

| Tier | Source | Student input | Teacher particles | Label |
|---|---|---|---|---|
| `synthetic_native` | analytic bulge+disk population (bars, warps, spiral clumps, flaring; 10^9.8–10^12 Msun; TNG50 particle mass / softening floor) | projected mass (exact forward operator) | sampled stars (all SFT>0 by construction) | **NOT TNG, NOT real data** |
| `tng50_raw_cutout` | TNG50-1 cutouts → canonical HDF5 1.1.0 (`adapters/tng_raw.py`) | projected mass | genuine stars (SFT>0 enforced) | real data (requires `TNG_API_KEY`) |
| `tng50_npz` | retained 32³ cohort | projected mass | voxel-centre surrogate (labelled) | real data (cohort not present in this environment) |

Splits are by galaxy identity (npz/cutout) or by **family** (synthetic), so
all views / realisations of one object stay in one split (`leak_report`).

## 3. Module contracts

| Module | Key tensors | Contract | Tests |
|---|---|---|---|
| `geometry.py` | `project_volume(v, M, n_pix, ihe) → (img, outside)` | Σimg + outside = Σv exactly; axis-aligned ≡ axis sum; differentiable | `test_data_geometry_contracts.py` |
| `lifting.py` (encoder) | `(B,V,Cb,H,W) → {1,2,4}: [(B,C_s,H_s,W_s)]` | masked views/bands → zero features; camera + band conditioning; no view index | `test_modules.py` |
| `lifting.py` (lifting) | `→ singles (B,G³,C+2)` | voxel centres sampled at their projected pixel (exact for axis cameras); confidence per (cell,view); disagreement + coverage channels | `test_modules.py` |
| `pairformer.py` | `(B,G³,C_in) → h (B,G³,W), pairs (B,E,W)` | E = O(N) edges (≈6 per cell), T = O(N) triangles; triangle updates change pair states; teacher states rejected in STUDENT | `test_modules.py` |
| `latent.py` | `h → μ_c, σ_c, μ_f, σ_f, μ_p(z_c), σ_p(z_c)` | closed-form KL(q(z_f|x,z_c) ‖ p(z_f|z_c)) matches Monte Carlo; bounded log-variance | `test_modules.py` |
| `structure.py` | `MassField(masses (B,G_t³), log_total, log_sigma_total, logvar_density, hierarchy)` | exact conservation per split; children at true positions; density = mass / cell volume; uncertainty separate from mass | `test_modules.py` |
| `adaptive_field.py` | `refine(…) → cells(level, morton, mass, logvar, parent)` | learned softmax splits; ≤ cap cells per level; reaches level 12 (4096³) with <1e-3 of the dense cells; uncertainty grows below the physical cell size | `test_modules.py` |
| `forward_operators.py` | `OrthographicCameraProjection(bases)` | per-view mass conservation; mass outside FOV reported; RT/instrument UNSUPPORTED | `test_modules.py` |
| `residual.py` | `(pred, obs, mask, σ) → residual, norm_residual, confidence ∈ (0,1]` | modality check; masked pixels excluded; confidence 1 for a perfect match | `test_modules.py` |
| `recycling.py` | `run(decode, observed, reason, state, …)` | K iterations; posterior updated each iteration; K=0 leaves the state | `test_modules.py` |
| `particle.py` | `TeacherStates(singles (B,L³,8), pairs (B,E,4), latent_targets, refinement_targets)` | SFT>0 required; centroid inside the cell; child fractions sum to 1 | `test_data_geometry_contracts.py` |
| `model.py` | `forward(images, …, mode) → volume, maps, field, pairs, residual, adaptive` | all components connected (gradient audit); Teacher isolation; adaptive export round-trips the dense field | `test_model_integration.py` |
| `training.py` | curriculum A/B/C, validation, best checkpoint, resume, AMP | stages observed; conservation ≤1e-5 every epoch; resume restores weights/step | `test_model_integration.py` |
| `evaluation.py` | TV, mass error, view rel-MSE, profile MAE, coverage, ECE, baselines, ablations | geometric baselines and view/recycling ablations reported with every evaluation | `test_model_integration.py` |
| `schema.py`, `adapters/` | canonical catalog 1.1.0 with `stellar_formation_time` | `require_genuine_stars=True` fails closed without SFT>0 proof | `test_data_geometry_contracts.py` |

## 4. Known limitations (carried honestly)

1. Camera gauge unverified → all geometry is gauge-relative.
2. No SKIRT / instrument forward operator: the observational Student is **not**
   trained; only the mass-modality Student is.
3. Synthetic-native training data is not TNG; population-level claims about
   TNG50 galaxies require the `tng50_raw_cutout` tier (TNG API key).
4. Sparse-refinement levels beyond the particle-resolved grid are a learned
   prior with growing uncertainty, not a measurement.
5. The inverse problem is not uniquely identifiable: uncertainty is reported
   (per-cell log-variance, calibration coverage/ECE), not a unique reconstruction.
