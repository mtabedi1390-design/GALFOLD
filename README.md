<!-- GALFOLD research showcase -->
<p align="center">
  <img src="assets/galfold-hero.svg" alt="GALFOLD — From 2D light to 3D structure" width="100%" />
</p>

<h1 align="center">GALFOLD</h1>
<p align="center"><strong>Probabilistic 3D galaxy reconstruction from incomplete astronomical observations</strong></p>

<p align="center"><a href="https://galfold-web.vercel.app/"><strong>Visit the GALFOLD project website ↗</strong></a></p>
<p align="center">
  <a href="https://github.com/mtabedi1390-design/GALFOLD"><img src="https://img.shields.io/badge/research-computational%20astrophysics-6f7cff?style=flat-square" alt="Computational astrophysics" /></a>
  <img src="https://img.shields.io/badge/status-scientific%20validation%20%26%203D%20readiness-5478c8?style=flat-square" alt="Scientific validation and 3D reconstruction readiness" />
  <a href="https://www.tng-project.org/"><img src="https://img.shields.io/badge/data-IllustrisTNG-4b9bca?style=flat-square" alt="IllustrisTNG data" /></a>
  <a href="https://github.com/mtabedi1390-design/GALFOLD/commits/main"><img src="https://img.shields.io/github/last-commit/mtabedi1390-design/GALFOLD/main?style=flat-square&color=8b7ee8" alt="Last commit" /></a>
  <a href="https://doi.org/10.5281/zenodo.25367405"><img src="https://zenodo.org/badge/github/1474965763.svg" alt="Zenodo DOI: 10.5281/zenodo.25367405" /></a>
</p>

<p align="center">
  <a href="#research-problem">Research problem</a> ·
  <a href="#visual-atlas">Visual atlas</a> ·
  <a href="#completed-computational-foundation">Completed foundation</a> ·
  <a href="#methodology">Methodology</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

> **Current research stage — 27 December 2026.** **COMPUTATIONAL FOUNDATION ESTABLISHED — SCIENTIFIC VALIDATION & 3D RECONSTRUCTION READINESS.** GALFOLD has completed its initial computational foundation, Cohort-128 acquisition and forensic validation, and canonical tensor/data-pipeline implementation. The repository now contains a 128-galaxy simulation cohort, a fixed galaxy-level split, a versioned five-band/multi-view tensor pipeline, genuine-star-only 3D mass targets, train-only preprocessing, and automated leakage controls. The active research stage is no longer infrastructure construction: it is validation of the O1–O5 simulation-view contract, 3D target-domain compatibility, out-of-domain mass, and spatial-resolution adequacy.

> **Current readiness.** The cohort and loader contracts are established, but GALFOLD is **NOT READY for training**. Gates E and G passed the loader-readiness audit; Gate F remains **UNVERIFIED** because independent verification of the complete physical 3D camera geometry has not been established. The current contract keeps `geometry_verified=false`. The committed view-basis audit reports numerically orthonormal, right-handed O1–O5 basis constructions; that is a mathematical consistency result, not independent physical camera verification. The 80 kpc / 64³ target is also still under domain and resolution assessment. No Cohort-128 reconstruction training, end-to-end reconstruction-performance claim, or validation on real telescope observations is claimed.

> **Latest validation execution.** The O1–O5 basis artifacts establish a mathematically consistent, right-handed simulation-view construction, while retaining unresolved physical sky parity, roll relative to north, and near/far depth ambiguity. The first committed 20-galaxy raw domain/resolution comparison produced **0 successful per-galaxy diagnostics**: all 20 records failed at the 96³-versus-128³ grid-comparison step. A later source commit added API-based `SubhaloPos` retrieval and bounded retries for truncated downloads, but that code change is not itself a successful post-fix validation. Until a new run produces inspectable per-galaxy results, raw domain/resolution convergence remains **UNVERIFIED**. The failed run is preserved in `docs/evidence/view_domain_resolution/`; it is not treated as a successful resolution study.

> **Cohort-128 at a glance.** The committed dataset contains 128 galaxies in an 89/21/18 galaxy-level train/validation/test split, 640 attenuated five-band view tensors of shape `(5, 100, 100)`, and 128 genuine-stellar mass targets of shape `(64, 64, 64)`. The 12-galaxy bounded raw-data re-acquisition audit matched 12/12 source archives; the remaining 116 records are supported by committed provenance records and checksums rather than a new raw-byte re-acquisition in that audit. The target-domain audit reports a median out-of-domain stellar-mass fraction of approximately 0.32%, with a maximum of approximately 27.25%; this is an active scientific issue, not a discarded failure.

> **Training status — NOT AUTHORIZED.** A successful data pipeline is not evidence that 3D reconstruction works. Training remains a separate decision after the current view/domain/resolution validation and an explicitly defined experimental protocol.

> **Evidence.** See the [Cohort-128 acquisition and validation record](docs/evidence/cohort128/README.md), [forensic audit](docs/evidence/cohort128_forensic/README.md), [loader and tensorization report](docs/COHORT128_LOADER_RESULT.md), [loader evidence](docs/evidence/cohort128_loader/README.md), and the [current view/domain/resolution evidence](docs/evidence/view_domain_resolution/).

> **Historical-note clarification.** The dated M1.5/M1.6 entries below record the state of those earlier prototype milestones at the time. They are historical records, not the current project status, and are superseded by the current research-stage and readiness statements above.

> **M1.5 research update — 18 December 2026.** A first NumPy cVAE prototype was executed on four DR2 views of one simulated galaxy. It is not a validated reconstruction model: the original training metrics predate a corrected KL-gradient implementation, the spatial reconstruction was weak, and no cross-galaxy generalisation or calibrated uncertainty has been demonstrated. See [current status](docs/STATUS_2026-12-18.md), [handoff review](docs/REVIEW_AND_IMPORT_2026-12-18.md), and [gradient audit](docs/GRADIENT_AUDIT_2026-12-21.md).

> **Branch integration — 21 December 2026.** The audited M1.5 line (PR #10) and the scientific-governance assets of the research prototype branch have been consolidated with repairs: two latent production-path defects in the Phase 0.3 gate (CSV writer crash on text columns; the 50 × R½ aperture mis-keyed as 49 by float64 truncation), a projection-consistency gradient/loss scaling inconsistency in the cVAE, and dangling documentation references from the handoff import. See the [branch integration audit](docs/BRANCH_INTEGRATION_AUDIT.md).

> **M1.6 PyTorch update — 21 December 2026.** The cVAE has been independently audited (10 questions, reproducible probes) and a PyTorch line established: a float64 reference port proven equivalent to the verified NumPy gradients (incl. `gradcheck` and historical-defect FD regressions), a redesigned conditional multi-view cVAE with strictly separated prior-only vs posterior-assisted interfaces, differentiable quantity-separated forward operators, a deterministic training/evaluation pipeline, and a CPU synthetic experiment in which the deployable prior beats a mean-predictor baseline on held-out synthetic systems. Real-data evaluation remains blocked (no TNG50/DR2 data or credentials in this environment); no calibration or population claims are made. See the [M1.6 audit](docs/M1_6_MODEL_AUDIT.md) and [verification record](docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md).

---

## The idea

Astronomical images compress a three-dimensional galaxy into a two-dimensional projection. GALFOLD investigates whether the hidden stellar structure can be inferred from incomplete, noisy, multi-band observations—without pretending that a fundamentally ambiguous inverse problem has one uniquely determined answer.

The long-term objective is a **distribution of physically plausible 3D structures**, accompanied by calibrated uncertainty and forward-projection checks.

<p align="center">
  <img src="https://assets.science.nasa.gov/dynamicimage/assets/science/missions/webb/science/2022/07/STScI-01G8H1K2BCNATEZSKVRN9Z69SR.png?fit=clip&h=2000&w=2000" alt="NASA Webb First Deep Field" width="82%" />
  <br />
  <sub>Context image: Webb’s First Deep Field. NASA, ESA, CSA, and STScI. This is an external astronomical observation, not a GALFOLD reconstruction.</sub>
</p>

## Research problem

A telescope does not directly record depth along the line of sight. A simplified observation model is

$$
I_{\lambda}^{\mathrm{obs}}(x,y)
=
\mathcal{N}_{\lambda}
\left[
\mathrm{PSF}_{\lambda}
*
\int j_{\lambda}(x,y,\ell)\,d\ell
\right]
+
\epsilon_{\lambda}(x,y),
$$

where \(j_{\lambda}\) is the wavelength-dependent emissivity, \(\ell\) is line-of-sight depth, \(\mathrm{PSF}_{\lambda}\) is the instrument point-spread function, \(\mathcal{N}_{\lambda}\) represents observational/instrumental effects, and \(\epsilon_{\lambda}\) denotes noise.

The intended inference target is

$$
p\!\left(
G_{3D}\mid I_{\lambda_1},I_{\lambda_2},\ldots,S,K,z,\mathcal{P}
\right),
$$

with \(G_{3D}\) the latent 3D galaxy structure, \(S\) spectroscopic information, \(K\) kinematic constraints, \(z\) redshift, and \(\mathcal{P}\) physical priors.

**Why probabilistic inference?** Different intrinsic structures can generate similar projections. The model must represent degeneracy and uncertainty rather than output a visually convincing but unjustified single volume.

### Actual model inference — early GCBP-U checkpoint

<p align="center">
  <a href="docs/evidence/cinematic_inference/galfold_cinematic_reconstruction.mp4">
    <img src="assets/galfold-inference.gif" alt="Animated render of the actual GCBP-U predicted intrinsic stellar-mass volume for held-out TNG50 subhalo 208816" width="92%" />
  </a>
  <br />
  <sub>Actual checkpoint inference output · 84 frames · 12 fps · 960 px wide. The animation is derived directly from the original model-inference video.</sub>
  <br />
  <a href="docs/evidence/cinematic_inference/galfold_cinematic_reconstruction.mp4">Original MP4</a> · <a href="docs/evidence/cinematic_inference/inference_validation_report.md">Inference validation report</a>
</p>

This is a render of an **actual checkpoint prediction**, not a conceptual illustration: the verified GCBP-U checkpoint produced a 32³ intrinsic stellar-mass volume for held-out TNG50 subhalo 208816. The 168-frame, 24 fps video rotates the predicted volume; it does not animate invented intermediate states.

**Scope matters.** This is an earlier development-model result, evaluated on four held-out galaxies from a 24-galaxy development cohort. Its inputs were synthetic SKIRT FO/EO views with the earlier six-band, log-scaled/self-normalised contract—not the current Cohort-128 five-view tensor pipeline. The four-galaxy metrics are mixed and do not establish population generalisation, unique 3D recovery, real-observation performance, or readiness of the current Cohort-128 pipeline. The video visualises the final predicted volume only; it is not yet a complete trace of every internal stage of the model's forward pass.

The full checkpoint hash, exact inference run, held-out metrics, controls, and rendering limitations are recorded in the [validation report](docs/evidence/cinematic_inference/inference_validation_report.md).

## Visual atlas

The following gallery combines public scientific reference material with a clear distinction between observation, simulation, and artist’s concept. **None of these external images or animations is a GALFOLD model output.**

### Simulations and observations

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.tng-project.org/static/tng/media/TNG50_galaxies_Halpha_starlight_z2.png">
        <img src="https://www.tng-project.org/static/tng/media/TNG50_galaxies_Halpha_starlight_z2.png" alt="TNG50 galaxy montage showing H-alpha and optical stellar light" width="100%" />
      </a>
      <sub><strong>TNG50 galaxy population.</strong> H-alpha gas emission and optical stellar light in a montage of simulated high-redshift disk galaxies. Credit: TNG Collaboration; A. Pillepich and D. Nelson.</sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://www.tng-project.org/static/tng/media/TNG50_galaxies_skirt_54across_4k.png">
        <img src="https://www.tng-project.org/static/tng/media/TNG50_galaxies_skirt_54across_4k.png" alt="TNG50 synthetic stellar-light galaxy images" width="100%" />
      </a>
      <sub><strong>Synthetic galaxy light.</strong> TNG50 galaxies rendered with dust radiative-transfer modelling. Credit: TNG Collaboration.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.tng-project.org/static/tng/media/TNG50_protocluster_z2_dm_gasvel_4k.png">
        <img src="https://www.tng-project.org/static/tng/media/TNG50_protocluster_z2_dm_gasvel_4k.png" alt="TNG50 simulated protocluster and gas velocity field" width="100%" />
      </a>
      <sub><strong>Cosmic environment.</strong> A TNG50 proto-cluster visualization, included as large-scale simulation context. Credit: TNG Collaboration.</sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://science.nasa.gov/asset/webb/webbs-first-deep-field-nircam-image/">
        <img src="https://assets.science.nasa.gov/dynamicimage/assets/science/missions/webb/science/2022/07/STScI-01G8H1K2BCNATEZSKVRN9Z69SR.png?fit=clip&h=1200&w=1200" alt="Webb First Deep Field" width="100%" />
      </a>
      <sub><strong>Deep-field observations.</strong> Webb’s First Deep Field, an example of crowded extragalactic imaging. Credit: NASA, ESA, CSA, STScI.</sub>
    </td>
  </tr>
</table>

### Animated galaxy anatomy

These NASA Scientific Visualization Studio GIFs illustrate how a galaxy’s apparent structure changes with viewing angle and how its conceptual components extend beyond the bright disk. They are **artist’s-concept animations**, not direct measurements and not GALFOLD predictions.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/MW_Anatomy.gif">
        <img src="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/MW_Anatomy.gif" alt="NASA animated Milky Way anatomy" width="100%" />
      </a>
      <sub><strong>Milky Way anatomy.</strong> Face-on to edge-on view. Credit: NASA Scientific Visualization Studio; Scott Wiessinger and Adriana Manrique Gutierrez.</sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/Dark_Matter_Halo_800_v2.gif">
        <img src="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/Dark_Matter_Halo_800_v2.gif" alt="NASA conceptual animation of a Milky Way dark matter halo" width="100%" />
      </a>
      <sub><strong>Dark-matter halo concept.</strong> A NASA artist’s visualization of the surrounding halo. Its presence here does not imply that GALFOLD can infer dark matter from stellar images alone.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/Stellar_Halo_800.gif">
        <img src="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/Stellar_Halo_800.gif" alt="NASA conceptual animation of the Milky Way stellar halo" width="100%" />
      </a>
      <sub><strong>Stellar halo concept.</strong> A view of the extended stellar component. Credit: NASA Scientific Visualization Studio.</sub>
    </td>
    <td width="50%" valign="top">
      <a href="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/Bulge_400.gif">
        <img src="https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014900/a014935/Bulge_400.gif" alt="NASA conceptual animation of the Milky Way central bulge" width="100%" />
      </a>
      <sub><strong>Central bulge concept.</strong> A face-on to edge-on view of the central component. Credit: NASA Scientific Visualization Studio.</sub>
    </td>
  </tr>
</table>

More official material: [TNG simulation media library](https://www.tng-project.org/media/) · [NASA Milky Way Anatomy](https://science.nasa.gov/svs/milky-way-anatomy/) · [TNG50 galaxy-formation movie](https://www.tng-project.org/movies/tng/tng50_single_galaxy_formation_g1_2160p.mp4).

## Completed computational foundation

The computational-foundation milestone is complete. GALFOLD has moved from building its initial scientific software and acquisition infrastructure to testing whether the simulation-view geometry, target domain, and spatial resolution support a defensible 2D-to-3D reconstruction problem.

### Cohort-128 and canonical tensor dataset

| Dataset property | Verified record |
|---|---:|
| Distinct galaxies | **128** |
| Galaxy-level split | **89 train / 21 validation / 18 test** |
| Split seed | **2027** |
| Input views | **O1–O5** |
| Optical bands | **u, g, r, i, z** |
| Attenuated five-band view tensors | **640**, each `(5, 100, 100)` |
| Individual band/view input cells | **3,200** |
| 3D genuine-stellar targets | **128**, each `(64, 64, 64)` |
| Target domain | **80 kpc** cube, SubhaloPos-centred |
| Target voxel size | **1.25 kpc** per axis |
| Stored target quantity | **stellar mass per voxel (`Msun`)** |
| Genuine stellar particles | **110,263,350** |
| Wind-phase particles excluded | **2,185** |
| Genuine stellar mass represented by the cohort | **6.4192 × 10¹² M☉** |
| Wind-phase mass recorded separately | **1.9620 × 10⁸ M☉** |

The native SKIRT DR2 images are 800 × 800 at 100 pc/pixel over an 80 kpc field. The model-facing images are 100 × 100, produced by an 8 × 8 area mean; the resulting pixel scale is 0.8 kpc while the field of view is preserved. These are attenuated intensity inputs in `MJy/sr`. Dust-free products remain separate diagnostic data, not silently mixed into the primary input.

The 3D target is constructed from PartType4 particles with `GFM_StellarFormationTime > 0`, using current particle masses. Wind-phase particles (`GFM_StellarFormationTime <= 0`) are excluded from the stellar target and accounted for separately. The stored quantity is mass per voxel in `Msun`; density is derived only through the documented voxel volume.

CIC deposition is conservative within the declared in-domain support, with a reported maximum relative residual of approximately `7.76 × 10⁻¹⁵`. This does **not** mean the cube contains the entire galaxy. The committed cohort audit reports a median out-of-domain stellar-mass fraction of approximately **0.32%**, a maximum of approximately **27.25%**, and a mass-weighted out-of-domain fraction of approximately **9.87%**. High-loss systems remain visible in the cohort and are part of the active spatial-domain investigation; the targets are not renormalized to hide excluded mass.

The canonical split is read from the committed `docs/evidence/cohort128/split.json`; it is not regenerated by the loader. Preprocessing parameters are fitted on training galaxies only and then reused for validation and test. The input allowlist separates attenuated optical intensity from intrinsic mass targets and diagnostic maps.

The tensor dataset was generated and validated through CI. Its binary artifacts are not stored in Git; the repository preserves the builder, schema, manifest, checksums, and evidence. The complete loader contract and its limitations are documented in [the Cohort-128 loader result](docs/COHORT128_LOADER_RESULT.md).

> **Verification scope.** The forensic audit independently re-acquired and re-derived raw source data for a bounded 12-galaxy sample, matching all 12 archive checksums. The other 116 galaxies are supported by the committed per-galaxy records and archive digests; they were not all independently re-downloaded during that bounded audit. This distinction is retained rather than overstating raw-source re-verification.

### Current view and spatial validation

The O1–O5 provenance records contain published line-of-sight angles and a documented reference-axis construction. The latest committed basis audit reports right-handed bases with determinants numerically equal to +1 and orthonormality deviations no larger than approximately `4.4 × 10⁻¹⁶`. The input/target consistency audit reports 128/128 galaxy records checked, 3,200 band/view input cells, and no recorded identity or allowlist problems.

These results establish internal mathematical and data-contract consistency. They do **not** independently verify the complete physical camera geometry. The frozen image-plane X-mirror remains a 2D reflection, not a 3D rotation, and `geometry_verified=false` remains the project contract.

The current scientific workstream examines:

- Whether the documented O1–O5 basis construction fully and correctly maps each view to the simulation frame.
- Whether the projected 80 kpc image support is physically compatible with the fixed 80 kpc 3D cube.
- Whether high out-of-domain mass in extended systems is scientifically acceptable.
- Whether 64³ preserves the spatial information needed for the intended inference task, compared with 96³ and 128³ diagnostic grids.

See [view-source provenance](docs/evidence/view_domain_resolution/view_source_provenance.json), [camera-basis audit](docs/evidence/view_domain_resolution/camera_basis_audit.json), and [input/target consistency results](docs/evidence/view_domain_resolution/input_target_consistency.json).

### Initial single-galaxy reference case

The first reference case remains **IllustrisTNG TNG50-1 · Snapshot 99 · Subhalo 503987**.

| Reference quantity | Historical canonical result |
|---|---:|
| Genuine stellar particles extracted | **1,073,719** |
| Physical stellar mass from particle sum | **6.1313 × 10¹⁰ M☉** |
| Physical stellar half-mass radius | **3.2259 kpc** |
| Relative particle-sum/catalog mass discrepancy | **4.22 × 10⁻⁸** |
| Wind particles in the selected stellar sample | **0** |

The particle-sum/catalog comparison is a numerical extraction check, not an observational mass measurement.

### Historical multi-scale density fields

The original single-galaxy work also constructed two Cloud-in-Cell (CIC) fields:

| Field | Grid | Half-width | Particle retention | Mass-deposition error |
|---|---:|---:|---:|---:|
| CORE | 128³ | 5 R₁/₂ | **96.3423%** | ≈ 2.2 × 10⁻¹⁶ |
| EXTENDED | 256³ | 50 R₁/₂ | **99.9315%** | ≈ 1.5 × 10⁻¹⁵ |

These CORE/EXTENDED grids belong to the original single-galaxy reference work. They are not the current Cohort-128 target contract.

> **Two different diagnostics:** particle retention measures how much of the selected sample falls inside a spatial crop; mass-deposition error measures conservation for particles deposited into that grid. A small deposition error does not mean that a crop contains all particles.

## Methodology

The computational and data foundation is now established. The active methodology has shifted to validating the geometric and spatial assumptions that connect the observed 2D inputs to the intrinsic 3D target.

- **Particle-level provenance:** retain simulation identity, snapshot, subhalo identity, source-header units, centering, genuine-star selection, and explicit mass accounting.
- **Observation semantics:** keep SKIRT intensity (`MJy/sr`), intrinsic surface-mass density, and intrinsic 3D stellar mass as separate physical quantities.
- **Galaxy-level evaluation:** keep every view and band of one galaxy in one committed partition; fit preprocessing on training galaxies only.
- **View geometry:** derive O1–O5 directions from documented sources, keep the 3D basis separate from the 2D image reflection, and expose unresolved camera information.
- **Spatial validity:** quantify target-domain truncation and compare resolutions using the same particles, coordinate frame, and physical bounds.
- **Forward consistency:** remains a required research validation path; it is not yet evidence of a trained or validated reconstruction model.

### Target inference workflow

The diagram below is a **research architecture**, not a description of a completed neural system.

```mermaid
flowchart LR
    A["Multi-band images<br/>PSF · noise · redshift"] --> B["Observation encoder"]
    B --> C["Latent 3D representation"]
    C --> D["Probabilistic posterior<br/>samples + uncertainty"]
    D --> E["Differentiable forward projection"]
    E --> F["Observation consistency<br/>and physical validation"]
    F -. "iterative refinement" .-> C
```

Candidate research directions include geometric representations, rotation-aware or E(3)/SE(3)-equivariant learning, Neural ODEs, and Liquid Neural Networks. These are **candidates for investigation**, not methods currently demonstrated by GALFOLD.

### Historical geometric-estimator work

The Phase 0.3 A/B/C estimator comparison, Variant A reproduction gate, methodology, synthetic regression tests, and TNG Lab execution procedure remain part of the repository's earlier geometric-methodology work.

The historical **24/24 synthetic-test result** validates the tested software contracts only. It does not establish physical estimator validity across the Cohort-128 population, verify O1–O5 camera geometry, or demonstrate 3D reconstruction performance.

- [Estimator analysis script](scripts/analysis/compare_ellipsoidal_estimators.py)
- [Synthetic estimator test suite](tests/test_ellipsoidal_estimators.py)
- [Estimator methodology](docs/methodology/ellipsoidal-estimator-comparison.md)
- [Historical notebook audit](docs/audits/notebook-audit-2026-12-08.md)
- [TNG Lab production runbook](docs/TNG_LAB_RUNBOOK.md)
- [Exact-SHA TNG Lab bridge](docs/TNG_LAB_GITHUB_BRIDGE.md)

For the exact status of the historical canonical estimator reproduction gate, use its methodology, runbook, and current project-state evidence. Do not infer completion from the synthetic test count.

## Roadmap

| Milestone | Workstream | Status |
|---|---|---|
| 1 | Computational foundation: particle schemas, provenance, HDF5 ingestion, projection and numerical accounting | **COMPLETED** |
| 2 | Cohort-128 acquisition and forensic data validation | **COMPLETED** |
| 3 | Canonical tensor pipeline, physical target semantics, persisted split and leakage controls | **COMPLETED** |
| 4 | O1–O5 simulation-view contract, spatial-domain compatibility and resolution convergence | **CURRENT** |
| 5 | Controlled training preparation: experimental protocol, baselines, metrics, uncertainty and stop conditions | **NOT STARTED — gated by scientific validation and explicit authorization** |
| 6 | Cohort-based training and held-out scientific evaluation | **NOT AUTHORIZED** |
| 7 | Instrument-specific observation modeling, external telescope validation and broader generalization | **FUTURE** |

The completion of Milestones 1–3 describes computational and data-pipeline maturity. It does not imply that the inverse problem has been solved, that the complete physical camera geometry is verified, or that a Cohort-128 model has been trained.

## Scientific safeguards

1. **Prevent data leakage.** All projections of a given galaxy must remain in the same data split; splitting individual projections independently would leak galaxy identity across training and evaluation.
2. **Do not conflate mass and light.** A stellar mass-density projection is not a telescope image. Synthetic observations require an emission model and instrument effects.
3. **Report crop losses explicitly.** Spatial retention and deposited-mass conservation are separate quantities.
4. **Separate convergence from validity.** A numerically converged estimator is not automatically a physically correct estimator.
5. **Respect geometric degeneracy.** Principal-axis orientations may be unstable when eigenvalues are nearly degenerate even if axis ratios remain comparatively stable.
6. **Constrain claims to the data.** Stellar photometry alone cannot uniquely determine every 3D component; kinematics, spectroscopy, lensing, and physical priors may be needed for additional constraints.

## Data, reproducibility, and compute

- **IllustrisTNG:** [tng-project.org](https://www.tng-project.org/) — simulation data and project documentation.
- **CAMELS:** [camels.readthedocs.io](https://camels.readthedocs.io/) — complementary simulation suites for testing variation across realizations and physical parameters.
- **TNG50 reference paper:** [Nelson et al. (2019), arXiv:1902.05554](https://arxiv.org/abs/1902.05554).
- **NASA image/animation context:** [TNG media](https://www.tng-project.org/media/) and [NASA SVS — Milky Way Anatomy](https://science.nasa.gov/svs/milky-way-anatomy/).

Large raw simulation files and derived HDF5 products are intentionally kept outside this Git repository. The repository should contain code, compact documentation, provenance, and reproducible procedures—not multi-gigabyte scientific data products.



## Reproducibility and developer workflow

From a fresh checkout with Python 3.10 or newer:

```bash
python -m pip install -e ".[test,tng]"
python -m pytest -q
```

Run the controlled synthetic projection pilot in a new output directory:

```bash
python scripts/experiments/run_synthetic_projection_pilot.py \
  --output-dir results/experiments/plummer-pilot-001 \
  --seed 20261209 \
  --particles 100000
```

This pilot projects **intrinsic stellar particle mass** from a synthetic Plummer distribution. It is not a telescope image, a TNG production run, or a trained reconstruction.

The full CI workflow is designed to run the package tests and wheel build on Python 3.10, 3.11, and 3.12. Check [GitHub Actions](https://github.com/mtabedi1390-design/GALFOLD/actions/workflows/ci.yml) for the exact commit SHA before relying on a test claim.

### Agent and scientific governance

- [Canonical agent operating contract](AGENTS.md)
- [Scientific method and evidence standard](docs/SCIENTIFIC_METHOD.md)
- [Agent handoff and continuity](docs/AGENT_HANDOFF.md)
- [Agent roles](docs/AGENT_ROLES.md)
- [Execution and data safety](docs/EXECUTION_SAFETY.md)
- [Project state](docs/PROJECT_STATE.md)
- [Research roadmap and work packages](ROADMAP.md)
- [Append-only decision log](docs/DECISIONS.md)
- [Scientific metric definitions](docs/science/METRICS.md) and [verification rules](docs/science/VERIFICATION.md)
- [Six-branch audit](docs/BRANCH_AUDIT_2026-12-12.md)
- [Branch integration audit (21 December 2026)](docs/BRANCH_INTEGRATION_AUDIT.md)

Specialist Codex profiles are included. Their presence does not mean a persistent autonomous swarm or self-organizing runtime is already deployed.

## Repository

```text
GALFOLD/
├── .codex/agents/              # specialist agent profiles
├── .agents/skills/             # bounded work-cycle skill
├── .github/workflows/          # package, contract, and test CI
├── assets/                     # credited research visuals
├── docs/
│   ├── evidence/
│   │   ├── cohort128/          # acquisition manifest and per-galaxy records
│   │   ├── cohort128_forensic/ # independent cohort audit
│   │   ├── cohort128_loader/   # canonical tensorization and loader evidence
│   │   └── view_domain_resolution/ # active geometry/domain/resolution evidence
│   ├── science/                # metric definitions and verification rules
│   ├── audits/                 # historical and current audit records
│   └── handoff/                # research provenance and experiment records
├── scripts/
│   ├── analysis/               # geometric estimator analyses
│   ├── data/                   # DR2 acquisition and canonical tensor builders
│   └── experiments/            # bounded synthetic research prototypes
├── src/galfold/                # schemas, projections, cohort contract, data interfaces
├── tests/                      # scientific contracts, geometry, data and regression tests
├── ROADMAP.md
├── AGENTS.md
├── README.md
└── Untitled.ipynb              # preserved historical notebook
```

The repository preserves the historical estimator and M1.5/M1.6 prototype work alongside the current Cohort-128 acquisition, forensic validation, canonical tensor pipeline, and scientific-governance records. Historical prototype experiments are not evidence of a validated Cohort-128 reconstruction model. See the [branch audit](docs/BRANCH_AUDIT_2026-12-12.md), [branch integration audit](docs/BRANCH_INTEGRATION_AUDIT.md), and [Cohort-128 loader result](docs/COHORT128_LOADER_RESULT.md).

## Collaboration

GALFOLD is an independent research project. Technical feedback and collaboration are welcome, particularly in computational astrophysics, inverse problems, simulation-based inference, geometric deep learning, differentiable rendering, and uncertainty calibration.

- **Repository:** [github.com/mtabedi1390-design/GALFOLD](https://github.com/mtabedi1390-design/GALFOLD)
- **Research profile:** [github.com/mtabedi1390-design](https://github.com/mtabedi1390-design)

---

<sub>**Scope and attribution.** The figures above are linked from the TNG Collaboration and NASA public media pages and are credited to their respective creators. They are illustrative reference material, not outputs from the GALFOLD code. No end-to-end reconstruction performance, publication status, or validation on real telescope data is claimed here. The project software is licensed under the [Apache License, Version 2.0](LICENSE). This license does not grant rights to third-party images, animations, simulation data, or other external materials; those remain subject to their own licenses and terms.</sub>
