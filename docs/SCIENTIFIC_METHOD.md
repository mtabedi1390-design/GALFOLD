# GALFOLD — Scientific Method and Evidence Standard

## 1. Scientific question

Can a model infer a useful, physically meaningful 3D representation of a galaxy's stellar structure from one or more 2D projected observations, and under what assumptions is that reconstruction identifiable?

A visually plausible reconstruction is not sufficient evidence. Projection is many-to-one: distinct 3D distributions can produce similar 2D observables. The project must quantify ambiguity and uncertainty rather than imply that a unique solution always exists.

## 2. Separate the inference problem into stages

Do not conflate these tasks:

1. **Geometric reconstruction:** infer 3D stellar density/shape from projected mass or light.
2. **Observational forward modeling:** map simulation particles/fields to instrument-like observables.
3. **Inverse inference:** recover latent structure from those observables.
4. **Physical interpretation:** determine which inferred quantities are robust and which depend on priors or simulation assumptions.

A successful forward renderer does not validate an inverse model. A successful inverse model on noiseless projections does not establish performance on realistic observations.

## 3. Ground truth and data lineage

- Treat the simulation catalog and particle data as distinct sources; document which is used for each quantity.
- Record simulation name, resolution level, snapshot, subhalo ID, particle type, selection criteria, and any sub-selection.
- Record units at every stage, including scale factor, Hubble parameter, comoving/physical conversion, and coordinate origin.
- Record whether masses are particle masses, catalog masses, or derived sums.
- Check mass conservation and particle-count consistency after every spatial selection or gridding operation.
- Keep canonical source data immutable. Derived products must have new versioned names and manifests.
- Never infer that a data file is correct merely from its filename.

## 4. Projection and observational realism

For every projection, record:
- line-of-sight direction and coordinate transform;
- pixel scale, field of view, image dimensions, and centering;
- quantity projected (mass, luminosity, surface brightness, velocity, etc.);
- stellar population and bandpass assumptions where applicable;
- PSF, pixel response, noise, background, dust, and selection effects included or omitted;
- all random seeds and parameter values.

Clearly label idealized projections versus instrument-realistic synthetic observations. Do not describe an image as JWST-realistic unless the relevant instrument response and calibration assumptions are explicitly modeled and validated.

## 5. Train/validation/test separation

- Split by galaxy/subhalo, not merely by randomly sampled views of the same object, whenever the scientific claim concerns generalization to unseen galaxies.
- Views from the same galaxy must not leak across splits when that would allow memorization of object-specific structure.
- Document whether rotations, augmentations, snapshots, or related subhalos create correlated samples.
- Fit normalization, feature transforms, and preprocessing parameters on training data only.
- Keep a final test set untouched until model and hyperparameters are frozen.
- Report both within-object reconstruction and out-of-object generalization separately.

## 6. Baselines and ablations

At minimum, compare against simple, interpretable baselines before claiming a learned method is effective. Candidate baselines include:
- symmetry/axisymmetry assumptions;
- ellipsoidal density models;
- analytic or parametric profiles;
- deprojection under explicitly stated geometric assumptions;
- a trivial mean/template predictor where appropriate.

Ablate data channels, view count, noise, resolution, priors, and model components. Explain why each baseline is fair and what assumptions it encodes.

## 7. Metrics and uncertainty

Do not use one metric as the sole success criterion. Choose metrics tied to the scientific quantity:
- mass conservation and radial-profile error;
- density-field errors (with clearly stated normalization and masking);
- shape parameters and principal-axis orientation;
- enclosed-mass fractions and half-mass radius;
- projection-space residuals;
- calibration and uncertainty coverage;
- robustness across orientations and held-out objects.

Report definitions, units, aggregation method, confidence intervals or uncertainty estimates, and failure cases. Compare to the baseline and include per-object distributions, not only a favorable aggregate.

## 8. Numerical and implementation checks

- Validate coordinate conventions and rotation matrices with known test cases.
- Check conservation before and after voxelization/interpolation.
- Test resolution dependence and boundary effects.
- Check empty voxels, extreme dynamic range, NaNs, infinities, and degenerate shapes.
- For iterative algorithms, specify convergence criteria precisely. Particle-count equality is not equivalent to full membership-mask equality.
- For near-degenerate eigenvalues, principal-axis directions may be unstable; quantify this and avoid overinterpreting orientation flips.
- Use deterministic seeds where possible and record nondeterminism where not.
- Add unit tests for scientific invariants, not only software plumbing.

## 9. Neural models

For LNN, Neural ODE, or other continuous models, document:
- state definition and physical interpretation;
- independent/dependent variables and units;
- vector field/ODE parameterization;
- solver, tolerances, step sizes, and adjoint method if used;
- conservation or equivariance constraints, if any;
- architecture, parameter count, loss terms, and regularization;
- training stability, gradient checks, and sensitivity to solver settings.

Do not claim that a model is physically informed merely because it uses a continuous-time architecture. State the actual physical constraints enforced and test them.

## 10. Claim levels

Use precise language:
- **Observed:** directly present in a source file, log, or measured output.
- **Reproduced:** independently rerun with recorded configuration and matching result within stated tolerance.
- **Supported:** multiple relevant tests support the claim, with limitations stated.
- **Hypothesis:** plausible but not yet tested.
- **Unknown:** evidence is absent or insufficient.

Never elevate a hypothesis to a result in README text, abstracts, figures, or agent reports.

## 11. Literature and citation practice

Prefer primary papers, simulation documentation, instrument documentation, and authoritative technical references. Verify bibliographic metadata and the exact claim supported by each citation. Distinguish peer-reviewed publications from preprints. Do not fabricate DOI, arXiv IDs, quotations, or references.

## 12. Minimum experiment record

Every experiment must produce a machine-readable configuration or manifest containing:
- experiment ID and timestamp;
- code commit SHA;
- input file paths and hashes;
- simulation identifiers and selection;
- units and conversion conventions;
- parameters and random seeds;
- software versions and hardware;
- command or notebook entry point;
- output paths and hashes;
- metrics and warnings.

The human-readable report must explain the scientific question, result, limitations, and reproduction steps.
