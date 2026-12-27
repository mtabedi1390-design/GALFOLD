# 04 — Mass accounting, target reconciliation and the 80 kpc domain

## 1. The target, restated

For every galaxy: the genuine stellar population of `PartType4` (only particles with
`GFM_StellarFormationTime > 0`; wind-phase particles never enter the cube and their mass is
recorded separately) is deposited with cloud-in-cell weighting into a fixed
**80 kpc / 64³ / 1.25 kpc** cube centred on `SubhaloPos`, in **M☉ per voxel**. CIC weights of
a particle whose stencil crosses a face are renormalised over the in-grid corners, so the
cube is exactly conservative and is never rescaled. Out-of-domain mass is recorded and
reported; it is never redistributed.

Units: masses 10¹⁰ M☉/h → M☉ by dividing by h = 0.6774; coordinates ckpc/h (comoving) →
physical kpc via a/h with a = 1 at snapshot 99; both conversions are recorded per galaxy in
`units`.

## 2. Reconciliation against the catalogue

`mass_reconciliation.json` compares, per galaxy, the genuine stellar mass reconstructed from
the particles with the TNG subhalo `mass_stars`:

| Statistic | Value (30 galaxies) |
|---|---|
| Worst catalogue relative residual | **4.49 × 10⁻⁶** (4.5 ppm) |
| Median catalogue relative residual | ≈ 9 × 10⁻⁷ |
| Galaxies within 10 ppm | 30 / 30 |

The agreement is at floating-point level, which is what a correct unit chain looks like: a
wrong h-factor would produce a 32 % error, a wrong `a` factor nothing at all at z = 0, and a
missing mass factor 10¹⁰ — none of which is present.

## 3. Deposition conservation

| Statistic | Value |
|---|---|
| Max abs relative deposition residual | **3.45 × 10⁻¹⁵** |
| Galaxies above 10⁻¹² | 0 / 30 |

`deposited_mass == in_domain_mass` to machine precision for every galaxy: the grid integrates
to the mass that entered it.

## 4. How much mass the 80 kpc cube keeps

| Statistic | Value (30 galaxies) |
|---|---|
| Out-of-domain fraction, min | 0.00 % |
| Out-of-domain fraction, median | 0.24 % |
| Out-of-domain fraction, mass-weighted | 2.94 % |
| Out-of-domain fraction, max | 7.22 % (subhalo 2), 6.70 % (subhalo 1), 3.45 % (subhalo 5) |
| Galaxies losing > 5 % | 2 / 30 |
| Galaxies losing > 10 % | 0 / 30 |
| Galaxies losing > 20 % | 0 / 30 |

The two lossy galaxies are the two most massive in the sample (3.9 × 10¹¹ and
1.9 × 10¹¹ M☉) and also the two with the largest cutouts (358 MB and 173 MB): their stellar
halos extend past 40 kpc. Nothing was renormalised, excluded or down-weighted to hide this —
they are labelled, and `retention` (the in-domain mass fraction) travels with every sample
into the batcher.

## 5. Is 80 kpc still the right domain for 1 154 galaxies?

What this evidence supports:

* For the thirty galaxies audited, the cube keeps **≥ 92.8 %** of the genuine stellar mass,
  and the deposit is exactly conservative.
* Loss scales with mass, and the mass range covered by the audit (log₁₀ M★ 9.91 – 11.60)
  spans almost the whole catalogue range (log₁₀ 9.80 – 11.91). The three lossiest galaxies
  are the three most massive in the audit and stay inside 8 % loss; the low-mass end loses
  essentially nothing (median 0.24 %).

What this evidence does **not** support:

* Any claim that the *whole* 1 154-member cohort stays inside a given loss bound. 30 of
  1 154 is 2.60 %. The extremes of the catalogue (above 4 × 10¹¹ M☉ and below 8 × 10⁹ M☉)
  are still unaudited, and while the trend is monotone in mass, a trend measured on 30
  galaxies is not a measurement of 1 154.
* Any change of the domain. The mission forbids changing 80 kpc / 64³ / 1.25 kpc to improve
  retention, and the correct reading of the evidence is that the domain remains defensible,
  not that it has been proven optimal.

**Consequence.** `reconcile_masses` runs unchanged over all 1 154 members as soon as their
products exist; the target-domain audit becomes complete at that point, mechanically, with
no code change. Until then the audit is explicitly labelled a thirty-galaxy audit.

## 6. Reproduce

```
python scripts/data/acquire_full_dr2.py report --evidence docs/evidence/full_tng50_dr2 \
  --data /tmp/full_dr2_tensors
```

writes `mass_reconciliation.json` (summary + per-galaxy rows) and refreshes `coverage.json`.
