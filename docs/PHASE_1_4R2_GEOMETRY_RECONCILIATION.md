# M1.4-R2 — Canonical volume geometry reconciliation

**Date:** 18 December 2026 · Branch `phase-1/m1-pairing-harness`
**Outcome: the M1.4-R "16.8 % CORE mass loss" was an artifact of my own code.**
The canonical CORE retains 96.34 %.

## 1. Root cause — two independent errors

### Error 1: full-side versus half-extent

The M1.4-R function signature was

```python
cic_volume(coords, mass, extent_kpc, n_vox)   # extent = FULL SIDE
```

but I called it as `cic_volume(d, m, 5 * rh, 64)`, intending the canonical
*half*-extent of 5 R_half. The resulting box had half-extent 2.5 R_half — **half
the intended domain in every direction**, one eighth the volume.

The diagnostic confirms it: my reported voxel was 0.2417 kpc; a 64³ grid with
half-extent 5 R_half must have 0.5041 kpc, and 0.2417 × 2 = 0.4834, matching the
legacy 128³ CORE voxel of 0.2520 to within the R_half difference.

### Error 2: R_half was a count median, not a mass-weighted radius

I computed `np.percentile(|r|, 50)` = **3.0931 kpc**. The mass-weighted half-mass
radius is **3.2260 kpc** (audited: 3.225964997376438; recomputed here
3.225964918471, agreement 7.9e-8 kpc). For unequal particle masses the median of
the radius distribution is not R_half. This made the box 4.1 % too small on top
of the factor-of-two error.

## 2. Canonical grid definitions

A grid is now specified only by an explicit half-extent in kpc. Side length is
`2h`; voxel size is `2h / n_vox`; the origin is the subhalo centre; axis order is
`xyz`; the boundary is strict `|x| < h` with out-of-domain particles excluded and
counted; deposition is trilinear CIC with weights clipped (not dropped) at the
boundary voxel.

| Config | n³ | half-extent | full side | voxel | ε_dep | f_retained |
|---|---|---|---|---|---|---|
| **CORE** | 128³ | 16.130 kpc = 5 R_half | 32.260 kpc | 0.2520 kpc | 1.29e−16 | **0.963425** |
| **CORE 64³** | 64³ | 16.130 kpc = 5 R_half | 32.260 kpc | 0.5041 kpc | −1.29e−16 | **0.963425** |
| **EXTENDED** | 256³ | 161.298 kpc = 50 R_half | 322.596 kpc | 1.2601 kpc | −1.49e−15 | **0.999315** |
| **EXTENDED 64³** | 64³ | 161.298 kpc = 50 R_half | 322.596 kpc | 5.0406 kpc | −8.47e−15 | **0.999315** |
| M1.4-R box (erroneous) | 64³ | 8.065 kpc = 2.5 R_half | 16.130 kpc | 0.2520 kpc | 0.0 | 0.845873 |

The diagnostic expectations in the mission brief — 0.504 kpc and 5.040 kpc for
64³ — are reproduced exactly.

## 3. The two metrics, separated

- **Deposition conservation** ε_dep = (M_voxel − M_in) / M_in is at float64
  round-off (1e−16 to 1e−15), **not exactly zero**. The earlier report printed
  `0.0` because the value was rounded for display; that was wrong to present as
  exact. Clipping at the boundary keeps the eight CIC weights summing to one, so
  in-domain mass is conserved to round-off.
- **Geometric retention** f_retained = M_in / M_total is a property of the domain
  alone. CORE 64³ and CORE 128³ give **identical** retention (0.963425), which is
  the proof that resolution is irrelevant to truncation and only the half-extent
  matters.

## 4. Decomposition of the reported 16.8 % loss

| Candidate cause | Contribution |
|---|---|
| Smaller spatial box (2.5 R_half instead of 5) | **dominant, essentially all of it** |
| Particles genuinely outside the canonical domain | 3.66 % (the real CORE truncation) |
| Boundary handling | none — clipping conserves in-domain mass |
| Centring error | none — identical centre used throughout |
| Half-extent misinterpretation | the factor-of-two itself |

Preserved as a historical result: the 2.5 R_half box retains 0.845873 (84.59 %).
The originally reported 83.24 % came from half-extent 7.733 kpc
(2.5 × the median radius 3.0931); the reconstructed equivalent at 2.5 R_half
mass-weighted is 84.59 %. Both are labelled **non-canonical**.

**Corrected statement: the canonical CORE volume truncates 3.66 % of the stellar
mass, and EXTENDED truncates 0.069 %.**

## 5. Resource audit review

Atlas sizes (6 galaxies, stratified by stellar mass, one per octile of the
mass-sorted catalogue — **preliminary, n = 6**):

| Subhalo | M⋆ | Atlas bytes |
|---|---|---|
| 650791 | 6.6e9 | 577,523,007 |
| 645295 | 8.5e9 | 546,355,668 |
| 63879 | 1.2e10 | 470,438,623 |
| 368844 | 1.7e10 | 586,426,674 |
| 575190 | 2.6e10 | 625,391,060 |
| 459557 | 4.5e10 | 595,333,694 |

mean **567 MB**, median **586 MB**, range **470–625 MB**. With n = 6 and no
mass trend evident, the sampling error on the mean is ≈ 23 MB (s/√n) but the
systematic uncertainty from the unmeasured 99.5 % of the cohort is unknown.

**Tier 2 reconciliation.** Byte costs per particle are exact: Coordinates 24,
Velocities 24, Masses 4, GFM_StellarFormationTime 4, ParticleIDs 8.

| Set | Fields | B/particle |
|---|---|---|
| Tier 1 | Coordinates, Masses | 28 |
| **Tier 2 required for FO/EO** | + Velocities | **52** |
| Optional | + GFM, ParticleIDs | 64 |

The 8-hour figure assumed 64 B/particle and N ≈ 5 M. The increment over Tier 1 is
36 B/particle, so for the measured particle-count range (1.07 M – 5.6 M) the
cohort increment is **44–232 GB**, i.e. **2–10 h** at 6.2 MB/s. The point
estimate of 8 h sits at the high-mass end and is **not representative**; the
honest statement is a range, because the cohort particle-count distribution is
unmeasured.

## 6. First-model readiness

**Not implemented.** The paired dataset for subhalo 503987 is available and
validated (DR2 atlas + PartType4 cutout, both SHA-256 verified; camera frame
validated in Phases 1.1–1.3), so there is **no data blocker**. The cVAE baseline
was not written, and no model output exists or is claimed. The blocker is working
budget in this session, not the science.

## 7. Tests

`tests/test_volumes.py`, 10 tests, all passing. They pin absolute scales rather
than self-consistent relations, because a factor-of-two domain error is invisible
to any self-consistency check: mass conservation still holds, the array still has
the right shape, and only the voxel size reveals it. Covered: voxel-size
contract, canonical 0.504/5.041 kpc values, factor-of-two detection, boundary
particles just inside and outside, deposition conservation, retention as a
distinct quantity, edge clipping, mass-weighted R_half versus count median,
run-to-run reproducibility, and the canonical configuration table.

Full suite: **169 passing**.
