# GALFOLD Phase 0.3 — TNG Lab production runbook

**Purpose:** Execute the corrected ellipsoidal-estimator comparison against the canonical TNG50-1, snapshot 99, subhalo 503987 stellar-particle HDF5 file.

**Important:** GitHub Actions has passed 24/24 synthetic tests. This is the separate real-data validation step. Run it inside authorized TNG JupyterLab where the simulation data are mounted. Do not upload the canonical HDF5 file to GitHub.

## 1. Expected environment and inputs

- Git code checkout: `/home/tnguser/galfold-code`
- Data/project area: `/home/tnguser/galfold`
- Python: TNG Lab environment (recorded environment: Python 3.11.4)
- Input (read-only): `data/processed/TNG50-1_snap099_subhalo503987_canonical_v1.h5`
- Expected stellar particles: `1,073,719`
- Expected physical stellar mass: approximately `6.131254e10 Msun`
- Canonical physical Rhalf: `3.2259019244058598 kpc`
- Aperture factors: `[1, 2, 5, 10, 20, 50]`

## 2. Synchronize and validate code

Use the exact-SHA controller in [TNG Lab GitHub Bridge](TNG_LAB_GITHUB_BRIDGE.md). It requires a successful full CI run for the exact `main` commit, checks the separate code checkout for local modifications, and checks out that exact SHA. Do not manually pull an unverified commit and run it against the canonical input.

The bridge runs the complete repository test suite before production. Synthetic test success is not scientific validation on canonical TNG data.

## 3. Verify the input before running

```bash
python - <<'PY'
from pathlib import Path
import h5py
import numpy as np

p = Path("/home/tnguser/galfold/data/processed/TNG50-1_snap099_subhalo503987_canonical_v1.h5")
if not p.is_file():
    raise FileNotFoundError(p)

with h5py.File(p, "r") as f:
    for key in ("Coordinates_physical_kpc", "Masses_Msun"):
        if key not in f:
            raise KeyError(f"Missing required dataset: {key}")
    xyz = f["Coordinates_physical_kpc"]
    mass = f["Masses_Msun"]
    assert xyz.shape == (1_073_719, 3), xyz.shape
    assert mass.shape == (1_073_719,), mass.shape
    total = float(np.sum(mass[:], dtype=np.float64))
    rel = abs(total - 6.131254e10) / 6.131254e10
    assert rel <= 1e-3, (total, rel)
    print("INPUT CONTRACT PASS")
    print("coordinates:", xyz.shape, xyz.dtype)
    print("masses:", mass.shape, mass.dtype)
    print("stellar mass [Msun]:", f"{total:.9e}")
    print("relative mass discrepancy:", f"{rel:.3e}")
PY
```

The HDF5 is opened read-only; this check does not modify the source.

## 4. Execute only after explicit user approval

After the exact-SHA CI, the full local test suite, and input/provenance checks pass, obtain explicit approval for the canonical production run.

## 5. Run the estimator comparison

The output directory is timestamped so earlier diagnostics are never overwritten.

```bash
cd /home/tnguser/galfold-code
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="/home/tnguser/galfold/results/diagnostics/phase_0_3_ellipsoidal_comparison_${STAMP}"

python scripts/analysis/compare_ellipsoidal_estimators.py \
  --input /home/tnguser/galfold/data/processed/TNG50-1_snap099_subhalo503987_canonical_v1.h5 \
  --output-dir "$OUT" \
  --rhalf-kpc 3.2259019244058598

echo "RESULT_DIRECTORY=$OUT"
find "$OUT" -maxdepth 1 -type f -printf '%f (%s bytes)\n' | sort
```

The CLI always uses production mode (`run_gate=True`). It first runs Variant A for all six canonical apertures. Variants B/C run only if the full Variant A reproduction gate passes.

## 6. Expected artifacts

On a successful gate and completed run:

- `ellipsoidal_comparison_summary.csv` — 18 rows (6 apertures × 3 variants)
- `ellipsoidal_comparison_iterations.csv` — per-iteration diagnostics
- `ellipsoidal_comparison_gate.json` — explicit reproduction-gate outcome
- `ellipsoidal_comparison_metadata.json` — input SHA-256 and runtime configuration
- `ellipsoidal_comparison_report.md` — human-readable results

If the gate fails, the process exits non-zero and writes Variant A results plus failure diagnostics. Do not bypass the gate or relabel a failed run as successful. Preserve the output directory for audit.

## 7. What to report back

Return the full terminal output, printed `RESULT_DIRECTORY`, `ellipsoidal_comparison_gate.json`, the summary CSV, and metadata JSON. Do not send the HDF5 file.

Do not select a preferred estimator until the Variant A gate passes and Variants B/C have been compared on the same canonical input.