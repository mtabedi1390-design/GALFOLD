# 01 — The 128³ target contract

## What was added

A second, separately versioned target contract:

| Field | 64³ contract (unchanged) | 128³ contract (new) |
| --- | --- | --- |
| version | `cohort128-target/fov80-n64/v2` | `full-dr2-target/fov80-n128/v1` |
| extent | 80 kpc | 80 kpc |
| grid | 64³ | 128³ |
| voxel | 1.25 kpc, 1.953125 kpc³ | **0.625 kpc, 0.244140625 kpc³** |
| quantity | stellar mass per voxel | stellar mass per voxel |
| unit | Msun | Msun |
| centring | `SubhaloPos` | `SubhaloPos` |
| out-of-domain | excluded and reported, never folded back | same rule |
| deposition | CIC over the 8 stencil corners, face-straddling weights renormalised over in-grid corners | same function |
| renormalisation | none | none |

The contract lives in `src/galfold/cohort_contract.py` as `TARGET_128`, is registered in
`SUPPORTED_TARGETS`, and is resolved by version with `target_by_version()`. An unknown version
is refused:

```
ContractError: target contract 'full-dr2-target/fov80-n128/v2' is not approved;
known versions are ['cohort128-target/fov80-n64/v2', 'full-dr2-target/fov80-n128/v1']
```

## Why a separate version instead of a parameter

The strongest possible failure in this project would be training and reporting on a target that
silently differs from the one the checkpoint claims. The 64³ contract had to stay byte-identical
because mission-5/6 artifacts and the immutable 64³ evidence depend on it. A new version string
means:

- a 64³ dataset declares `cohort128-target/fov80-n64/v2` and cannot be opened as a 128³ dataset;
- a 128³ dataset declares `full-dr2-target/fov80-n128/v1` and cannot be opened as a 64³ one;
- a checkpoint carries `target_contract` and `model_out_vox`, so the model refuses a
  cross-grid load even if someone bypasses the dataset check (see `04`).

## Generation: from particles, not from the 64³ cube

`scripts/data/acquire_full_dr2.py --target 128` builds the cube from the same raw TNG
PartType-4 particle lists that feed the images — no copy of, interpolation of, or arithmetic on
the 64³ cube anywhere in the path. The audit in `03` proves it operationally: a genuine 128³ cube
block-summed to 64³ does not reproduce the 64³ cube exactly (mean L1 6.7 %), which an upsampled
copy necessarily would (it would be 0).

`upsampling_used: false` is recorded in `resolution_audit.json`, and
`tests/test_full_dr2_128.py` covers
`test_128_cube_is_not_a_flat_upsample_of_the_64_cube` and
`test_conservative_deposition_conserves_mass_on_both_grids`.

## Domain, units and the sum convention

- The cube is 80 kpc on a side, centred on `SubhaloPos`; the same centring as the images.
- Voxel values are **masses in Msun**, not densities. Density is a derived view
  (`mass / 0.244140625 kpc³`) and is never an independent target.
- The model's mass head predicts a distribution over voxels whose sum is the total stellar mass
  (Msun); `lambda_proj = 0` and the objective are unchanged from V1.
- Mass outside the 80 kpc cube is excluded and reported per galaxy; it is never renormalised
  into the cube. For the three acquired members it is 6.7 %, 7.2 % and 27.2 % of the genuine
  mass (see `02`).

## Grid resolution versus observable resolution

The 128³ grid stores 625 pc structure. The input images are 100×100 pixels over 80 kpc, i.e.
800 pc per stored pixel, from 100 pc native SKIRT sampling. The 128³ target is therefore
numerically **finer than the data that constrain it**, and this package never claims otherwise:
`128_is_finer_than_images: true`, `target_voxels_per_stored_pixel: 209.7152`. See `03` for the
statement the numbers support.
