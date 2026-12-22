# GCBP-U cinematic inference and validation

- **Checkpoint SHA-256**: `e1dddcd91a42895ddf6860cff05302d53501629d31b0093ece28f79e60939062`  (verified: True)
- **Git commit**: `98964107f37b78dc5a21b7d9087b46b95c722825`
- **Run ID**: `51101501877`
- **Hardware**: cpu / fp32 / torch 2.1.2+cu121
- **Inference duration**: 1.139 s (render 345.83 s)
- **Test galaxies**: 208816, 375075, 563471, 633614
- **Cohort manifest SHA-256**: `61e53ad32eb74af7c2466ca0d15893ba9cd223149c595a0f728aecb2fc01a7d4`

## Held-out results (per galaxy)

| subhalo | predicted M* | reference M* | signed error (dex) | 3D TV | 3D cosine | centroid offset (vox) | proj r | mass conservation | shuffled err (dex) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 208816 | 0.9031 | 0.6367 | +0.152 | 0.380 | 0.847 | 0.37 | 0.887 | 0.999997 | 0.077 |
| 375075 | 0.8167 | 0.8834 | -0.034 | 0.378 | 0.842 | 0.18 | 0.970 | 0.999986 | 0.257 |
| 563471 | 1.6581 | 1.1188 | +0.171 | 0.633 | 0.304 | 0.81 | 0.622 | 0.999998 | 0.241 |
| 633614 | 1.8687 | 0.6947 | +0.430 | 0.453 | 0.775 | 0.29 | 0.913 | 1.000000 | 0.159 |

## Aggregate

- median abs mass error: **0.1613 dex** (max 0.430)
- mean normalized 3D TV: 0.4608; mean cosine: 0.6917
- mean matched-camera projection Pearson r: 0.8481
- mass conservation max |deviation|: 1.42e-05
- all volumes finite: True; non-negative: True
- shuffled-input control median error: 0.2001 dex

## Reproduction of the training record

- training record test median: 0.1613 dex (run 51088633768)
- reproduced here: 0.1613 dex — match: **True**
- checkpoint SHA agrees with the training record: True

## Render

- `docs/evidence/cinematic_inference/galfold_cinematic_reconstruction.mp4` (written: True, 168 frames @ 24 fps, [1920, 1080])
- source: predicted stellar-mass volume (prob x predicted mass)
- interpolation: trilinear on display rays; scientific grid stays 32^3 and all metrics use raw voxels
- colour: indigo → magenta → gold (false colour, not photometric)

## Validation checks

- checkpoint_hash_verified: **True**
- strict_state_dict_load: **True**
- galaxy_ids_match_checkpoint_test_split: **True**
- outputs_finite: **True**
- outputs_non_negative: **True**
- mass_conservation_within_1e-3: **True**
- reproduces_training_record: **True**

## Limitations

- Four held-out galaxies from a 24-galaxy development cohort; no population claim.
- 3D reconstruction is not unique: many volumes project to the same images.
- Inputs are synthetic SKIRT renders (log-scaled, self-normalised), not observations.
- Mass conservation is an internal property of the decoder output, not evidence that the true mass is correct.
- Rendered imagery uses display interpolation and a false-colour transfer function; it is not quantitative.

The render is a visualisation of the model's predicted intrinsic stellar-mass volume. It is not a photometric image, not SKIRT intensity, and a plausible-looking volume does not demonstrate that the 3D reconstruction is correct or unique.
