# GALFOLD — Project State Snapshot

> This is a continuity snapshot, not a live telemetry source. Every agent must verify it against the current Git history, files, manifests, and TNG Lab environment before relying on it.

## Project objective

Test whether three-dimensional stellar structure can be inferred from two-dimensional projected observations. IllustrisTNG provides controlled 3D simulation ground truth. The project should distinguish geometric inversion, realistic forward observation modeling, and learned inverse inference.

## Historical canonical target

| Field | Previously audited value |
|---|---|
| Simulation | TNG50-1 |
| Snapshot | 99 |
| Subhalo | 503987 |
| Stellar particles | 1,073,719 |
| Stellar mass (physical) | approximately (6.131254\times10^{10}\ M_\odot) |
| Stellar half-mass radius | approximately 3.225902 kpc |
| Hubble parameter | 0.6774 |
| Box size | 35,000 ckpc/h |

Previously audited center in simulation coordinates: approximately ([34467.65625, 21022.86914, 3303.83765]) ckpc/h.

The catalog stellar mass was previously recorded as (4.153311729\times10^{10}\ M_\odot/h), and the particle mass sum as (4.153311554\times10^{10}\ M_\odot/h), with relative difference approximately (4.22\times10^{-8}). These are historical audit notes; confirm the exact source fields and conversion before reuse.

## Historical derived products

Previously reported paths (existence, hashes, and provenance must be checked):

- `galfold/data/processed/TNG50-1_snap099_subhalo503987_canonical_v1.h5`
- `galfold/data/processed/TNG50-1_snap099_subhalo503987_CIC_fields_v1.h5`

Previously reported CIC grid summaries:

| Grid | Resolution | Half-width | Retained stellar mass fraction |
|---|---:|---:|---:|
| CORE | (128^3) | (5R_{half}) | 0.963422842 |
| EXTENDED | (256^3) | (50R_{half}) | 0.999314935 |

Previously reported mass-conservation errors were at floating-point roundoff scale. Do not repeat this as a current claim until the relevant manifest and validation output have been inspected.

## Historical shape-diagnostic context

Earlier iterative ellipsoidal-shape diagnostics used apertures ([1,2,5,10,20,50]R_{half}). Reported axis ratios varied substantially with aperture, and near-degenerate principal-axis orientations were flagged around some apertures. A prior review specifically warned that particle-count equality is weaker than full particle-mask equality as a convergence criterion. Reinspect the actual implementation and output files; do not infer that the warning has already been fixed.

## Runtime context

Previously reported TNG Lab environment:
- Python 3.11.4 (conda-forge)
- Simulation root: `/home/tnguser/sims.TNG/TNG50-1`
- Project data/output area: `/home/tnguser/galfold`
- Separate code checkout: `/home/tnguser/galfold-code` (reported, verify)

The simulation data tree is read-only. A previous filesystem display showed a large shared filesystem with high utilization; this does not establish the user's personal quota or safe write capacity. Check actual quota/capacity before writing.

## Repository context

GitHub repository: `mtabedi1390-design/GALFOLD`  
Default branch: `main`

The following branches were visible when this snapshot was authored:
- `main`
- `phase-0.3/ellipsoidal-comparison`
- `phase-0.3.3/audit-repair`
- `docs/agent-operating-contract-v1`

Historical repository review described an initial Jupyter notebook and a sparse codebase. The live repository may have changed. Inventory the tree before implementation.

## Immediate priorities

1. Verify the repository tree and current status of each phase branch.
2. Determine which scientific code and diagnostics are implemented, tested, or merely present as notebook output.
3. Audit shape-convergence logic, especially exact mask stability and eigenvector degeneracy handling.
4. Establish a clean, modular package/test layout only after understanding the existing implementation.
5. Keep large simulation products and generated artifacts outside Git; version only code, small manifests, and essential documentation.

## State update rules

When a verified fact changes, update this file and include:
- date/time UTC;
- evidence path or command;
- old value and new value;
- whether the change is measured, derived, or inferred;
- agent/commit responsible.

Never overwrite a historical value without explaining why it changed.
