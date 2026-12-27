<!-- GALFOLD research showcase | main branch -->
<p align="center">
  <img src="assets/galfold-hero.svg" alt="GALFOLD — From 2D light to 3D structure" width="100%" />
</p>

<h1 align="center">GALFOLD</h1>
<p align="center"><strong>Probabilistic 3D galaxy reconstruction from incomplete astronomical observations</strong></p>

<p align="center"><a href="https://galfold-web.vercel.app/"><strong>Visit the GALFOLD project website ↗</strong></a></p>
<p align="center">
  <a href="https://github.com/mtabedi1390-design/GALFOLD"><img src="https://img.shields.io/badge/research-computational%20astrophysics-6f7cff?style=flat-square" alt="Computational astrophysics" /></a>
  <img src="https://img.shields.io/badge/status-foundation%20%26%20validation-e3a34b?style=flat-square" alt="Foundation and validation" />
  <a href="https://www.tng-project.org/"><img src="https://img.shields.io/badge/data-IllustrisTNG-4b9bca?style=flat-square" alt="IllustrisTNG data" /></a>
  <a href="https://github.com/mtabedi1390-design/GALFOLD/commits/main"><img src="https://img.shields.io/github/last-commit/mtabedi1390-design/GALFOLD/main?style=flat-square&color=8b7ee8" alt="Last commit" /></a>
  <a href="https://doi.org/10.5281/zenodo.25367405"><img src="https://zenodo.org/badge/github/1474965763.svg" alt="Zenodo DOI: 10.5281/zenodo.25367405" /></a>
</p>

<p align="center">
  <a href="#research-problem">Research problem</a> ·
  <a href="#visual-atlas">Visual atlas</a> ·
  <a href="#verified-foundation">Verified foundation</a> ·
  <a href="#methodology">Methodology</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

> **Research status — December 2026.** GALFOLD is in its simulation-grounded computational-foundation and methodology-validation stage. The repository includes the Phase 0.3 estimator comparison and an initial Python foundation for canonical particle schemas, provenance-aware HDF5 ingestion, galaxy-level splits, seeded viewing rotations, and Level 1 intrinsic stellar-mass projections, together with the M1.5 line: a source-verified camera-frame gauge, mass-conserving CIC volume construction, map-comparison validation, DR2 cohort acquisition tooling, and a NumPy cVAE baseline whose hand-written gradients now pass an extended finite-difference audit. An end-to-end neural 2D-to-3D reconstruction system, canonical TNG production validation, instrument-aware observation synthesis, validation on real telescope observations, and scientific reconstruction-performance claims are **not yet completed**.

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

### GALFOLD model inference — early GCBP-U checkpoint

<p align="center">
  <img src="assets/galfold-inference-concept.gif" alt="Animated rendering of the predicted intrinsic stellar-mass volume for held-out TNG50 subhalo 208816 from an early GCBP-U checkpoint" width="92%" />
  <br />
  <sub>Actual checkpoint inference · 84 frames · 12 fps · 960 × 540. This animation is derived from the original 168-frame, 24-fps model-inference render.</sub>
</p>

This is an **actual GCBP-U checkpoint prediction** of the intrinsic stellar-mass volume for held-out TNG50 subhalo 208816. It is an early development result, evaluated on four held-out galaxies from a 24-galaxy development cohort using synthetic SKIRT FO/EO inputs and an earlier six-band preprocessing contract. It is **not** an output from the current Cohort-128 five-view pipeline and does not establish population generalisation or performance on real telescope observations.

The animation rotates the predicted 32³ volume; it does not depict invented intermediate model states or the model's internal layers. Display interpolation and false colour are for visualisation only; quantitative evaluation uses the raw voxel grid. The volume is a predicted intrinsic stellar-mass field—not a photometric image, not SKIRT intensity, and not a unique recovery of the galaxy's true 3D structure.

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

## Verified computational foundation

The first reference case is **IllustrisTNG TNG50-1 · Snapshot 99 · Subhalo 503987**.

| Reference quantity | Result |
|---|---:|
| Genuine stellar particles extracted | **1,073,719** |
| Physical stellar mass from particle sum | **6.1313 × 10¹⁰ M☉** |
| Physical stellar half-mass radius | **3.2259 kpc** |
| Relative particle-sum/catalog mass discrepancy | **4.22 × 10⁻⁸** |
| Wind particles in the selected stellar sample | **0** |

The selected sample consists of genuine stellar PartType4 particles. The particle-sum/catalog comparison is a numerical extraction check; it is not an observational mass measurement.

### Multi-scale density fields

Cloud-in-Cell (CIC) deposition has been constructed and checked at two scales.

| Field | Grid | Half-width | Particle retention | Mass-deposition error |
|---|---:|---:|---:|---:|
| CORE | 128³ | 5 R₁/₂ | **96.3423%** | ≈ 2.2 × 10⁻¹⁶ |
| EXTENDED | 256³ | 50 R₁/₂ | **99.9315%** | ≈ 1.5 × 10⁻¹⁵ |

> **Two different diagnostics:** particle retention measures how much of the selected sample falls inside a spatial crop; mass-deposition error measures conservation for the particles deposited into that grid. A small deposition error does not mean that a crop contains all particles.

## Methodology

The current foundation focuses on reliable simulation-grounded inputs and geometric characterization before model complexity is introduced.

- **Particle-level provenance:** preserve the reference simulation, snapshot, subhalo identity, units, centering, and mass accounting.
- **Multi-scale representation:** retain both a high-resolution central field and a wider context field.
- **Morphology diagnostics:** inspect radial profiles, projections, principal axes, and iterative ellipsoidal shape estimates.
- **Estimator validation:** compare geometric selection/shape estimators using synthetic tests before interpreting production measurements.
- **Forward consistency (planned):** project a candidate 3D reconstruction and compare it with the input observation under the relevant observing model.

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

### Geometric estimator work

The Phase 0.3 A/B/C estimator comparison, Variant A reproduction gate, methodology, synthetic regression tests, and TNG Lab execution procedure are included in this main-branch integration. A historical GitHub Actions run on the Phase 0.3 development branch passed **24/24 estimator tests**; the new full-project CI must be checked on the exact integrated `main` SHA. Synthetic tests validate software contracts, not scientific validity on the canonical galaxy.

- [Estimator analysis script](scripts/analysis/compare_ellipsoidal_estimators.py)
- [Synthetic estimator test suite](tests/test_ellipsoidal_estimators.py)
- [Estimator methodology](docs/methodology/ellipsoidal-estimator-comparison.md)
- [Historical notebook audit](docs/audits/notebook-audit-2026-12-08.md)
- [TNG Lab production runbook](docs/TNG_LAB_RUNBOOK.md)
- [Exact-SHA TNG Lab bridge](docs/TNG_LAB_GITHUB_BRIDGE.md)

**Still pending:** execute the Variant A reproduction gate and Variants B/C against the canonical TNG50-1 snapshot 99, subhalo 503987 HDF5 in authorized TNG JupyterLab.

## Roadmap

| Stage | Workstream | Status |
|---|---|---|
| 0 | TNG50 reference extraction and numerical accounting | **Established** |
| 0 | Multi-scale CIC density fields and diagnostics | **Established** |
| 0.3 | Ellipsoidal estimator comparison and synthetic tests | **24/24 synthetic tests passing; real TNG run pending** |
| 1 | Reproducible simulation adapters and dataset schema | Schema, canonical HDF5 adapter, galaxy-level split manifest, projection foundation, **camera-frame gauge, CIC volume contract, map-comparison validation, and DR2 cohort acquisition tooling implemented**; cross-galaxy cohort acquisition blocked on storage/credentials |
| 2 | Synthetic observations: stellar populations, dust, filters, PSF, noise | Planned |
| 3 | Transparent 2D-to-3D baseline and benchmark protocol | **NumPy cVAE baseline executed on one galaxy (4 views); gradients audited; results provisional and unvalidated** — see [status](docs/STATUS_2026-12-18.md) and [gradient audit](docs/GRADIENT_AUDIT_2026-12-21.md) |
| 4 | Probabilistic volumetric reconstruction and calibrated uncertainty | Planned |
| 5 | Held-out simulation evaluation and real-observation validation | Planned |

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



## Software foundation and developer workflow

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
├── .codex/agents/              # scout, physics, pipeline, and test specialist profiles
├── .agents/skills/             # bounded work-cycle skill
├── .github/workflows/          # full package/test CI
├── assets/                     # credited research visuals
├── ROADMAP.md                  # research phases and bounded work packages
├── docs/                       # methods, audits, handoff, Phase 1 records, governance
│   ├── science/                # metric definitions and verification rules
│   ├── audits/                 # recovery and notebook audits
│   └── handoff/                # M1.5 provenance, experiment records
├── scripts/analysis/           # Phase 0.3 estimator comparison
├── scripts/experiments/        # synthetic pilot and M1.5 cVAE baseline
├── scripts/data/               # storage-budgeted DR2 cohort acquisition
├── scripts/codex/              # bounded orchestration runner (historical INFRA evidence)
├── src/galfold/                # schema, splits, projection, HDF5 adapter,
│   │                           # camera gauge, CIC volumes, validation,
│   │                           # cohort acquisition, cVAE model, providers
├── tests/                      # estimator, schema, HDF5, projection, camera,
│                               # volumes, validation, leakage, cVAE, gradient,
│   │                           # training-closure, and provider tests
├── pyproject.toml
├── AGENTS.md
├── README.md
└── Untitled.ipynb              # preserved historical notebook
```

The estimator comparison, Python package foundation, M1.5 research line, tests, governance documents, and reproducible TNG Lab procedures are included in this integration. See the [branch audit](docs/BRANCH_AUDIT_2026-12-12.md) for the original consolidation decisions and the [branch integration audit](docs/BRANCH_INTEGRATION_AUDIT.md) for the 21 December 2026 integration.

## Collaboration

GALFOLD is an independent research project. Technical feedback and collaboration are welcome, particularly in computational astrophysics, inverse problems, simulation-based inference, geometric deep learning, differentiable rendering, and uncertainty calibration.

- **Repository:** [github.com/mtabedi1390-design/GALFOLD](https://github.com/mtabedi1390-design/GALFOLD)
- **Research profile:** [github.com/mtabedi1390-design](https://github.com/mtabedi1390-design)

---

<sub>**Scope and attribution.** The figures above are linked from the TNG Collaboration and NASA public media pages and are credited to their respective creators. They are illustrative reference material, not outputs from the GALFOLD code. No end-to-end reconstruction performance, publication status, or validation on real telescope data is claimed here. The project software is licensed under the [Apache License, Version 2.0](LICENSE). This license does not grant rights to third-party images, animations, simulation data, or other external materials; those remain subject to their own licenses and terms.</sub>
