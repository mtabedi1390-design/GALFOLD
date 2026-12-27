# 03 — Resolution audit: 64³ versus 128³ from the same particles

Reproduce with:

```
python scripts/audit/full_dr2_resolution.py --count 2 --out docs/evidence/full_dr2_128
```

The audit downloads the same galaxy's products twice — once depositing onto the 64³ grid, once
onto the 128³ grid — then block-sums the 128³ cube to 64³ before comparing, so the comparison
isolates *grid resolution* and not total mass. It never builds one grid from the other.

## Result (2 galaxies, both successful)

| Quantity | 64³ | 128³ |
| --- | --- | --- |
| occupancy, galaxy 1 | 99.59 % | 80.96 % |
| occupancy, galaxy 2 | 96.91 % | 64.11 % |
| particles per occupied voxel, galaxy 1 | 24.58 | 3.78 |
| particles per occupied voxel, galaxy 2 | 12.17 | 2.30 |
| median of the two galaxies (occupied fraction) | 98.25 % | 72.53 % |
| median of the two galaxies (particles/voxel) | 18.38 | **3.04** |
| max abs conservation residual | 2.74e-15 | 8.55e-16 |
| r50, galaxy 1 / galaxy 2 | 7.15 / 6.93 kpc | 7.15 / 6.81 kpc |
| r90, galaxy 1 / galaxy 2 | 27.75 / 26.54 kpc | 27.75 / 26.51 kpc |
| concentration r90/r50, galaxy 1 / galaxy 2 | 3.879 / 3.829 | 3.882 / 3.892 |
| mass within 2 kpc, galaxy 1 | 7.55e10 Msun | 1.07e11 Msun (+41 %) |
| mass within 2 kpc, galaxy 2 | 3.28e10 Msun | 4.13e10 Msun (+26 %) |
| out-of-domain fraction | 6.70 / 7.22 % | 6.70 / 7.22 % (identical, as it must be) |

The 128³ cube block-summed to 64³, against the 64³ cube:

| Galaxy | L1 relative difference | max voxel difference | central 8-voxel L1 |
| --- | --- | --- | --- |
| 1 | 6.25 % | 1.34e9 Msun | 3.57 % |
| 2 | 7.22 % | 1.28e9 Msun | 3.71 % |
| both (mean / max) | 6.74 % / 7.22 % | — | — |

`upsampling_used: false`, `flat_upsampling_used: false`.

## What the numbers say

1. **The 128³ cube is not the 64³ cube.** A flat upsampling would give a block-summed L1
   difference of exactly zero. It is 6.7 % on average and 3.6 % in the central 3×3×3 region,
   because 12.2→18.4 particles land in different voxels depending on the grid. This is the
   operational proof that the target was generated at 128³, not derived from 64³.
2. **Deposition stays exactly conservative on both grids.** Residuals are at machine precision
   (≤2.7e-15), so no mass is created or lost by refining the grid.
3. **Bulk structure is stable, the inner profile is not.** r50 and r90 move by ≤1 %, while the
   mass within 2 kpc moves by +41 % (galaxy 1) and +26 % (galaxy 2) — the inner profile is
   where grid refinement buys something and where it also adds particle shot noise.
4. **At 2–4 particles per occupied voxel, 128³ is sparsely sampled.** The occupied fraction
   falls from 97–100 % to 64–81 %: the cube is mostly empty at 625 pc. That is honest intrinsic
   structure (a galaxy really is centrally concentrated), but it means voxel-level Poisson noise
   is a first-order effect at this grid, which is a *limitation of the target*, not something a
   bigger decoder can fix.

## Resolution framing (recorded in `resolution_audit.json`)

```
native_image_kpc_per_pixel : 0.1
stored_image_kpc_per_pixel : 0.8     (100x100 pixels over 80 kpc)
target_voxel_kpc_64        : 1.25
target_voxel_kpc_128       : 0.625
target_voxels_per_stored_pixel : 209.7152
128_is_finer_than_images   : true
```

The 128³ grid is 1.28× finer in linear scale than the stored images and 6.25× finer than the
native 100 pc SKIRT sampling cannot be recovered from them. **The 128³ target therefore
represents the intrinsic stellar mass distribution more finely than the observations constrain
it. No 625 pc observable structure is claimed, and no claim is made that the 100×100 images can
determine the 128³ target voxel-by-voxel.** What the grid buys is a less lossy representation of
intrinsic mass for the mass-integrated objective, plus sensitivity to whether a model can place
mass in the right half-kiloparsec without being told where the galaxy is.

## Revisited 64³/96³/128³/256³ audit

Only 64³ and 128³ are *approved contracts* and were measured here. 96³ and 256³ remain
unaudited, deliberately: building a grid no contract uses would have consumed dispatches that
the acquisition of the 1144 members needs more (see `06`). The audit script is
contract-driven, so adding them is a registration change plus a re-run, not new physics code.
The 64³ results in `docs/evidence/full_tng50_dr2/` are untouched and immutable.
