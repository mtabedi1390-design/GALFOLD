# GALFOLD R2 — DR2 optical multi-view reconstruction (architecture contract)

> **Provenance note.** The task brief names this file as the primary specification and
> points at start commit `e258ac42…`. Neither exists in this repository: the commit is
> not an object here and this document was absent. This file is therefore a
> *reconstruction* of the contract from the enumerated Phase 2–8 requirements, and the
> implementation below follows it. Anything the brief specified that is not captured
> here should be reported so it can be corrected rather than silently assumed.

## Data contract

| Item | R2 contract | Baseline (GCBP-U / R1) — unchanged |
| --- | --- | --- |
| Views | `O1, O2, O3, O4` (independent orientations) | `FO`, `EO` (angular-momentum frames) |
| `O5` | antipodal control for `O4`, never an input | — |
| Bands | `SDSS_u, g, r, i, z` dust-attenuated, 5 fixed channels | 6 bands incl. `WISE_W1` |
| Units | `MJy/sr`, enforced per member | same |
| Missing band | zero channel + `band_mask=False` | same |
| Invalid pixel | `pixel_mask=False`, never imputed | not tracked |
| Normalisation | **train-only, per band, shared across views**, frozen | per-image self-normalisation (scale destroyed) |

Optical intensity is an *input*. It is never a mass label, and no loss compares it to a
mass volume.

## Model: R2-OM3D

1. **Shared multi-scale residual 2D encoder** — one encoder, applied to each of the four
   views, with per-band channels and mask planes concatenated so a missing band is a
   stated fact.
2. **Camera-conditioned lifting** — each view's 2D feature map is lifted along its own
   verified viewing direction into a 3D grid, with the field-of-view and pixel scale from
   the camera contract.
3. **Geometry-aware fusion** — 3D features are merged with explicit per-view coverage
   masks and learned reliability weights; unobserved regions stay marked, so the decoder
   cannot present them as recovered.
4. **Hierarchical 3D residual U-Net** — encoder/decoder with skip connections at the
   first full-cohort resolution of **64³**. A higher-resolution variant may be selected
   only after profiling on real hardware, and interpolated output is never described as a
   higher-resolution reconstruction.
5. **Separate heads** — a non-negative spatial mass distribution (softmax over the grid,
   giving exact mass conservation) and a total stellar mass in `log10` code units.
6. **Calibrated uncertainty** — a predicted `log_sigma` for total mass and radial mass
   bins, scored with a Gaussian NLL and reported with coverage.

Explicitly excluded: diffusion, VAE and Transformer components. Each would need
controlled evidence that the coherent architecture above is insufficient.

## Losses

- shape: total variation between unit-sum predicted and reference `PartType4` volumes;
- mass: Gaussian NLL on `log10` total stellar mass;
- projection: predicted **mass** projections against matched `PartType4` mass projections
  through the verified cameras only. Blocked while any camera ambiguity is open.

## Camera contract (status: OPEN — see the camera audit)

Required before any projection loss or geometry-dependent claim:
published `O1`–`O4` viewing directions; image-axis order; image-plane orientation, roll,
parity and handedness; line-of-sight sign; galaxy image centre versus particle centroid;
physical scale and the 80 kpc field of view. One common TNG frame for the target volume.
Calibration uses a designated training subset and is then frozen; a held-out galaxy is
never calibrated with its own `PartType4` target.

Until that audit closes, the model may train on shape and mass terms only, and no claim
of geometric correctness may be made.

## Cohort

≥128 audited galaxies from the official 1,154-galaxy DR2 sample; galaxy-level splits of
roughly 90/19/19 with all views and filters of a galaxy in one split; deterministic mass
and sSFR stratification, then an audit of *structural* diversity (kinematic disc fraction
`kappa_co`, stellar inertia-tensor axis ratios, optical morphology diagnostics) — because
mass stratification alone is not morphological diversity.
