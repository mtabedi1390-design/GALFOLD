# M1.5 handoff review and GitHub import — 18 December 2026

## Import decision

The OpenHands export was reviewed and imported as a source/documentation snapshot
on a new branch based on the **current** GitHub `main`, rather than replaying
the archive's historical branch base. The export's original base was
`91664561adf4ad3547d905126945586e132e080b`; current `main` had since advanced to
`ffc335839b9bd0b82e332666bbb93f97713eb883` with two commits adding the changelog,
citation metadata, Zenodo DOI, and associated project metadata. Those newer main
changes are retained.

The original 34-commit Git bundle is preserved in the original ZIP. This import
brings the reviewed source changes and project records forward as a single
auditable snapshot; it does not pretend that the imported commit recreates the
original 34-commit ancestry. Local OpenHands memory is excluded.

## Integrity and hygiene checks

- ZIP SHA-256 matched: `dd5b70d1e49176bb0e82527c085f2e227752566a41e9d03ffe2d8b6e8ba32ad9`.
- ZIP integrity test passed; 116 entries.
- All 115 entries in `MANIFEST.sha256` verified.
- Git bundle recovered in a clean repository at the expected handoff branch/HEAD.
- Source and handoff documents scanned for common secret patterns; no matches
  found in the files reviewed for import.
- Raw FITS/HDF5, `.npy`/`.npz`, checkpoints, runtime caches, credentials, and
  `.openhands/memory/` are excluded. Raw scientific data remains outside Git.

## Engineering audit

For the diagonal Gaussian KL,
`d KL / d log(var_p) = 0.5 * (1 - (exp(lv_q) + (mu_q - mu_p)^2) / exp(lv_p))`.
The previous NumPy code omitted the squared mean-offset term. The first failing
finite-difference entry was `Wp1`; earlier entries in the test loop had passed,
and later entries were not reached. The branch corrects this derivative and
propagates through clipped log-variance outputs with explicit masks. The cVAE
test file passes 10/10, and the schema/split, validation, and volume subset
passes 34/34.

The full repository test suite was not completed after the correction. CI must
be checked on the exact branch commit before treating the full suite as green.

## Scientific interpretation

M1.5 is **not validated**. The recorded training metrics were generated with
the incorrect manual gradient and remain invalid as model-performance evidence.
Spatial TV was approximately 0.52, a poor result. The experiment contains four
views of one galaxy, not independent galaxies. No population generalisation,
calibrated uncertainty, or reconstruction-accuracy claim is established.

## Recommended continuation

1. Keep the corrected NumPy implementation as a transparent reference.
2. Extend gradient verification across more parameter coordinates, both clipping
   boundaries, and every objective term before enabling projection consistency.
3. Port the same model/data/loss contract to plain PyTorch; verify with float64
   `torch.autograd.gradcheck`.
4. Add PyTorch Lightning only after the plain PyTorch model and loss pass.
5. Re-run M1.5 using the exact raw inputs and checksums; assess spatial structure
   separately from total mass.
6. Acquire independent galaxies with galaxy/group-level split isolation before
   any generalisation claim.
