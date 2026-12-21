# GALFOLD — Project State Snapshot

> Continuity snapshot, not live telemetry. Verify exact Git state, test runs, manifests, and TNG Lab environment before relying on it.

Last repository inventory: 12 December 2026.

## Project objective

Test whether useful, physically meaningful three-dimensional stellar structure can be inferred from incomplete two-dimensional projected information. IllustrisTNG provides controlled 3D simulation ground truth. Keep geometric reconstruction, observational forward modeling, inverse inference, and physical interpretation separate.

## Historical canonical target

| Field | Previously audited value |
|---|---|
| Simulation | TNG50-1 |
| Snapshot | 99 |
| Subhalo | 503987 |
| Genuine stellar particles | 1,073,719 PartType4 |
| Physical stellar mass | approximately 6.131254 × 10^10 Msun |
| Physical half-mass radius | approximately 3.225901924 kpc |
| Hubble parameter | 0.6774 |
| Box size | 35,000 ckpc/h |

Previously audited center in simulation coordinates: approximately [34467.65625, 21022.86914, 3303.83765] ckpc/h.

The catalog stellar mass was previously recorded as 4.153311729 × 10^10 Msun/h and the particle sum as 4.153311554 × 10^10 Msun/h, with relative difference approximately 4.22 × 10^-8. These remain historical audit values until source fields and units are rechecked.

## Original software foundation

- Canonical stellar-particle schema and HDF5 provenance checks.
- Deterministic identity-level dataset split and leakage guard.
- Seeded SO(3) viewing-direction sampling.
- Intrinsic stellar-mass projection with explicit crop and mass accounting.
- Synthetic Plummer projection regression.
- Phase 0.3 estimator comparison and canonical-result audit.
- Agent role and workflow documentation.

## Phase 0.3.4 update — 17 December 2026

The canonical A/B/C ellipsoidal estimator comparison was reproduced against the audited TNG50-1 reference case. It passed its pre-registered comparison gate. See `docs/PHASE_0_3_4_CANONICAL_RESULTS.md` for the exact algorithm, tolerances, and results.

## Phase 1 update — 18 December 2026

- DR2 source angles were read from the cited literature; one global LOS transform per view is the correct intended design.
- The full image-plane frame is not externally specified: roll and parity are calibrated and the near/far sign is not identifiable from a scalar mass map.
- O5 is antipodal to O4 and must not be treated as an independent view.
- Only one galaxy is locally available; no cross-galaxy empirical validation is possible.
- O2's outer residual remains unexplained and quarantined.
- FO/EO require velocities that are absent from the acquired cutout.

## M1.4-R2 and M1.5 update — 18 December 2026

The canonical CORE grid is 64³, half-extent 5 R_half = 16.130 kpc, voxel 0.5041 kpc, and mass retention 0.963425. The earlier 83.24 % retention claim was caused by a factor-of-two box-size error and an unweighted median radius; it is not canonical. EXTENDED retains 0.999315.

A first NumPy cVAE baseline ran on four DR2 views of subhalo 503987 using four image bands. Its prior is image-only; its posterior also sees a coarse summary of the 3D target during training. The initial test found an incorrect KL prior log-variance derivative. The derivative has now been corrected on the import branch, including the clipping chain-rule mask, and the cVAE tests pass 10/10.

The training metrics generated before this fix are invalid as scientific performance evidence. Spatial TV was approximately 0.52, the spatial reconstruction was weak, and no model-quality claim is supported. One galaxy and four correlated views do not support population generalisation or calibrated uncertainty. The original DR2 input files remain outside Git and must be supplied separately with checksum verification.

## Immediate engineering sequence

1. Extend the gradient finite-difference checks to more parameter coordinates and lower/upper clipping boundaries.
2. Port the same cVAE architecture, objective, and data contract to plain PyTorch; run float64 `torch.autograd.gradcheck`.
3. Add PyTorch Lightning after the plain PyTorch model and loss pass tests.
4. Re-run the single-galaxy baseline using the exact input checksums; report spatial and mass metrics separately.
5. Resolve the data/storage budget and acquire independent galaxies before any population-level claim.

## Explicit non-claims

This snapshot does not establish a validated 2D-to-3D reconstruction model, uncertainty calibration, generalisation to unseen galaxies, full DR2-cohort acquisition, telescope-realistic JWST/Hubble rendering, or validation against real telescope observations.
