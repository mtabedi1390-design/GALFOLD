# GALFOLD-R2 — DR2 Optical Multi-View 3D Reconstruction

**Status:** architecture and acceptance contract; implementation and training are not yet complete.  
**Branch:** `research/r2-dr2-optical-128`  
**Parent:** `d52dd2c107b0754fd4819f04cccc650951cc880a`  
**Primary task:** infer a physically plausible 3D intrinsic stellar-mass distribution from the dust-attenuated optical images in TSA DR2, supervised by the matched TNG50-1 PartType4 stellar particles.

## 1. Scientific target and scope

R2 is not a cosmetic enlargement of GCBP-U. It must address the main failure exposed by the 24-galaxy run: matched images only modestly outperformed shuffled images (0.1613 versus 0.2001 dex on four test galaxies). R2 must demonstrate that the predicted 3D structure depends materially on the correct optical images, not merely on a learned mass/morphology prior.

The optical inputs are **TNG50-SKIRT Atlas DR2 synthetic observables**, generated with SKIRT. They are not real JWST/Hubble observations. The target is the intrinsic stellar-mass distribution from PartType4. These quantities must remain separate:

- DR2 optical intensity: `MJy/sr`, input only.
- PartType4 stellar particle masses: intrinsic 3D target.
- PartType4-derived projected stellar mass: mass-unit geometric target/diagnostic only.
- Physical property maps (e.g. `Sigma_star`): distinct products with their own units; never select them as broadband inputs.

The official DR2 sample contains 1,154 TNG50-1, z=0 galaxies in the stellar-mass-complete interval (10^{9.8})–(10^{12},M_\odot). DR2 images use an 80 kpc × 80 kpc field of view and 100 pc pixels. The atlas contains the random views O1–O5 and dedicated FO/EO views. O5 is antipodal to O4 and must not be counted as an independent viewing direction.

## 2. Primary DR2 input contract

### Main inputs

Use **dust-attenuated** optical broadband images in:

`SDSS_u, SDSS_g, SDSS_r, SDSS_i, SDSS_z`

Use the four independent orientations:

`O1, O2, O3, O4`

This produces a fixed `(4 views, 5 optical bands)` input tensor, with explicit per-view/per-band availability and valid-pixel masks. Preserve each band as an independent channel. Never average the bands to grayscale.

- O5 is retained as an antipodal/mirror sensitivity control, not as a fifth independent view.
- FO/EO may be retained for secondary diagnostics only. They must not silently enter the primary R2 input because their orientations are defined from each galaxy's stellar angular momentum and therefore carry simulation-derived orientation information.
- Dust-free `_nodust` images are an ablation/control dataset, not the main input.
- Exclude all physical-property layers from the broadband selector.

### Photometry and normalization

Every selected FITS member must pass:
- verified galaxy/view/band identity from the filename and manifest;
- two-dimensional image shape and finite-value audit;
- `BUNIT` validation as `MJy/sr`;
- explicit dust-included versus dust-free classification.

Do **not** apply independent per-image peak/std normalization. That destroys cross-band colour and relative surface-brightness information. Use a signed `asinh` or comparably stable transform with per-band scale/statistics fitted on the training split only. Save those values in the model checkpoint and apply them unchanged to validation/test/inference. Preserve physical flux ratios as far as the transform permits.

The native images are 80 kpc on a side at 100 pc/pixel. The training input may be downsampled to 256×256 with a documented flux-preserving block operation, but the source FITS and source hashes must be retained. Add controlled PSF/noise/background augmentation only as an explicit, parameter-recorded robustness layer; do not claim that idealized DR2 is already a realistic telescope image.

## 3. Geometry and target alignment gate — must pass before full training

The five random DR2 sightlines are defined relative to the TNG simulation volume. Use O1–O4 as the primary view set, with a single common world-coordinate convention for every galaxy.

The current R2 path must **not** reuse the previous FO/EO angular-momentum frame or its per-galaxy camera matrices. The target volume must be expressed in a fixed TNG simulation coordinate frame and the same physical 80 kpc cube represented by the DR2 images. Its centre must match the DR2 rendering centre, not a silently substituted PartType4 mass centroid.

Before acquiring/training the full cohort:
1. Recover the published O1–O5 direction vectors and document the world-to-camera and pixel-axis conventions.
2. Resolve image-plane axis order, roll, parity, handedness, centre, and line-of-sight sign as far as the data release permits.
3. Validate the transform on multiple independent galaxies, including asymmetric morphologies, not just subhalo 503987.
4. Use a global calibration derived from a designated calibration subset only if required. Freeze it before validation/test evaluation. Never fit a per-test-galaxy camera using its PartType4 target.
5. If a discrete ambiguity remains, represent it explicitly and report fixed-frame and mirror-aware metrics separately. Do not hide it by selecting the best target-aligned orientation for every test object.

A positive determinant alone is not a camera calibration. If exact image/particle alignment cannot be established, block geometry-dependent projection losses and state which parts of R2 remain valid.

## 4. Cohort: at least 128 independent galaxies

Build a cohort of **at least 128 successfully audited galaxies**, not 128 images or views.

Start from the official 1,154-galaxy DR2 catalogue. Candidate selection must span:
- stellar mass across the full available log-mass range;
- star-forming/quiescent state, using catalogue SFR and derived sSFR;
- structural diversity measured after cutout ingestion.

For each ingested galaxy, compute and record at least:
- (log M_\star), (log mathrm{sSFR}), and gas fraction;
- stellar kinematic morphology such as (kappa_\mathrm{co}), when the required velocities are available;
- stellar inertia-tensor axis ratios (b/a) and (c/a);
- size and mass-retention diagnostics;
- optical morphology diagnostics from the dust-attenuated images (e.g. concentration/asymmetry/Gini–(M_{20})) where implementation is reliable.

Use deterministic mass × sSFR stratification for the initial selection, then audit the measured morphology distribution. If the 128-object set is too concentrated in any structural regime, backfill from the official catalogue rather than labeling the cohort “diverse” without evidence. Report continuous distributions and counts; do not force simplistic spiral/elliptical labels when no validated labels exist.

Keep all views, bands, and cutouts of one galaxy in exactly one split. Target split: approximately **90 train / 19 validation / 19 test** for 128 usable galaxies. Stratify the split by mass and sSFR bins, and check that the held-out set covers the measured structural descriptors. Use deterministic IDs/seeds and save the exact membership.

Acquisition must be sharded and resumable. Stream each raw atlas/cutout into its compact cache, verify product and member hashes, and remove raw downloads only after cache integrity checks pass. Backfill failed objects until at least 128 pass all checks. Never fabricate data or treat a cache upload as an audit.

## 5. R2 model: Optical Geometry-Lifted 3D Residual U-Net

Implement one coherent model, named **R2-OM3D** (Optical Multi-view 3D Reconstruction). The goal is a substantially more expressive model than the 32³ GCBP-U block, while keeping the computation auditable.

### Architecture

1. **Shared multi-scale 2D optical encoder**  
   A residual feature-pyramid encoder processes each O1–O4 view using the same weights. Input channels are the five optical bands plus explicit availability/validity masks. Preserve spatial features at multiple scales; do not collapse a whole image to one vector before geometric fusion.

2. **Geometry-conditioned feature lifting**  
   Lift multi-scale image features into a common 3D coordinate lattice using the validated O1–O4 camera transforms. Carry per-voxel view coverage and validity masks. Fuse views with a learned reliability/gating mechanism that is permutation-consistent with the declared camera metadata. A view index must never substitute for camera geometry.

3. **Large 3D residual U-Net decoder**  
   Use a hierarchical 3D residual encoder/decoder with skip connections and multi-scale outputs. The first full-data target is a **64³ mass volume** on the common 80 kpc cube (8× the voxels of the old 32³ model). Profile 64³ and a higher-resolution candidate on the actual GPU; increase resolution only if peak memory and training stability are demonstrated. Do not silently interpolate a 32³ prediction and call it high-resolution inference.

4. **Physically separated output heads**  
   Predict a normalized non-negative spatial mass distribution and total stellar mass separately; combine them as `volume = probability × total_mass`. Add a calibrated summary uncertainty output. The mass distribution must remain finite, non-negative, and have the declared total mass to numerical tolerance.

Do not add diffusion, a VAE, or a Transformer simply to make the model look larger. Any such component requires a controlled ablation against this R2 baseline. Report parameter count, activation/memory profile, and actual GPU use.

## 6. Training objective and anti-shortcut controls

Primary supervision is the matched PartType4 3D mass distribution and total mass. A permitted projection term compares the predicted PartType4 mass volume with PartType4-derived mass projections through the same **validated** camera and pixel geometry.

Never compare `MJy/sr` optical intensity directly against a mass volume or mass projection. Do not use a raw intensity–mass correlation as a physical loss.

Use a multi-scale spatial objective so the network is trained on both global morphology and local mass distribution. Include total log-mass likelihood, 3D distribution loss, and physically interpretable profile/shape diagnostics. All loss terms must declare their quantity and units in code and in the report.

Mandatory controls:
- constant/mean stellar-mass baseline;
- image-free or learned-prior baseline;
- matched inputs versus galaxy-shuffled optical inputs;
- band ablations (u/g/r/i/z);
- view ablations (one, two, and four independent views);
- dust-included versus dust-free diagnostic;
- fixed-frame versus separately labeled mirror-aware evaluation.

The R2 image-dependence gate passes only if matched optical inputs outperform the image-free and shuffled-input controls on held-out galaxies, with paired per-galaxy effect sizes and uncertainty intervals. If it does not pass, report that the system is still prior-dominated. Do not choose the metric or threshold after inspecting the test results.

## 7. Training and reproducibility

- Train on the real audited DR2/PartType4 cohort, with galaxy-level splits.
- Use at least three independent training seeds for the final robustness assessment, subject to available compute.
- Use a real CUDA GPU for the main run. Record GPU name, CUDA/PyTorch versions, precision, peak allocated memory, throughput, and wall time. A CPU smoke test is not a GPU result.
- On T4-class hardware, use FP16 AMP with GradScaler where supported; keep mass reductions and loss accumulation in FP32. Do not assume BF16 support.
- Use bounded batch size, gradient accumulation/checkpointing as required, early stopping on validation only, and validation-selected checkpoints.
- Checkpoints must contain model/optimizer/scheduler/scaler states, RNG states, config, normalizer stats, cohort manifest hash, exact split membership, camera calibration version, Git commit, and software/hardware metadata.
- The test split is evaluated after all model/threshold/checkpoint choices have been frozen.

## 8. Evaluation

Report per-galaxy and aggregate held-out metrics:
- total stellar-mass absolute error in dex;
- 3D normalized mass-distribution error (including multi-scale TV and a physically scaled transport/profile metric);
- enclosed-mass profile and half-mass-radius errors;
- shape-tensor axis-ratio/orientation errors, respecting unresolved mirror ambiguity;
- matched-camera mass-projection agreement, only after the geometry gate passes;
- uncertainty calibration and coverage;
- paired matched-versus-shuffled and image-free effects with bootstrap confidence intervals;
- results broken down by mass, sSFR, and structural-morphology quantiles.

Never infer uniqueness of a 3D volume from a finite set of 2D projections. State that the output is a posterior/regularized estimate under the learned prior and the available views.

## 9. Deliverables and release gate

Create under `docs/evidence/r2/`:
- `cohort_manifest.json` and morphology coverage report;
- camera-alignment audit and fixed camera matrices/version;
- training configs and all seed records;
- per-galaxy validation/test metrics;
- baseline/shuffle/ablation comparisons;
- checkpoint SHA-256 and reload verification;
- resource profile and a concise scientific report.

The implementation must add regression tests for O1–O4 parsing, fixed optical channel order, missing-band masks, train-only normalization, camera alignment, global-coordinate target construction, galaxy-level split leakage, mass conservation, strict checkpoint loading, and shuffled-input controls.

**R2 is not complete when a large network merely trains.** Completion requires at least 128 audited galaxies, a real CUDA training run, strict checkpoint reload, held-out quantitative evaluation, and a statistically supported image-dependence result. If any gate fails, record the failure and do not claim high accuracy.
