# GALFOLD notebook audit — 8 December 2026

## Scope and preservation

Audited the tracked `Untitled.ipynb` on `main` through the GitHub API.
The notebook contains 21 code cells; 20 have execution counts. Its current
GitHub blob SHA is `0cd3eb112d5a8142e67b505276f80d1755c1e784`.

**The notebook was not modified.** It is the historical research record and
contains outputs from earlier Kaggle/TNG Lab sessions. The current canonical
dataset and estimator work must not be conflated with stale notebook outputs.

## Recorded execution failures

| Cell (zero-based) | Recorded failure | Root cause visible in source | Required correction |
|---:|---|---|---|
| 1 | `AssertionError` | Expects the obsolete Kaggle file `/kaggle/working/galfold/data/processed/galfold_TNG50_snap99_503987_multiscale_v0.3.h5`. | Replace with a separately maintained, environment-aware loader for the current canonical v1 HDF5 / CIC products; never silently substitute a missing file. |
| 2 | `AssertionError` | Empty code cell retains a stale error output from an earlier execution. | Clear stale output and leave it empty or remove it in a future cleaned notebook copy. |
| 10 | `SyntaxError` | Incomplete loop header: `for angle in:`. | Define an explicit sequence of diffraction-spike angles or remove this non-physical cosmetic effect. |
| 17 | `NameError` | Iterates over `radii` without defining it in the cell or establishing it in a deterministic preceding cell. | Define the aperture array explicitly from the canonical Rhalf and document units. |
| 18 | `SyntaxError` | Shell script is placed in a Python code cell without `%%bash` or notebook shell prefixes. | Convert to a Bash cell or use a Python subprocess-based audit script. |

## Additional scientific/reproducibility findings

1. **Coordinate units in cell 10:** IllustrisTNG particle coordinates are stored in comoving `ckpc/h`. At snapshot 99 (`z ≈ 0`), a physical-kpc visualization must convert the centered coordinates using the simulation Hubble parameter (`h = 0.6774`); the existing plot labels the axes kpc without that conversion.
2. **Synthetic light versus telescope data:** `GFM_StellarPhotometrics` applied directly to star particles can produce a simulation-based stellar-light visualization. It is not a JWST observation and does not by itself include radiative transfer through dust, instrument throughput, PSF, detector sampling, or observational noise. The figure title and caption must say simulation-based visualization, not imply a JWST image.
3. **Old file contract:** Cell 1 expects a v0.3 multi-scale file, whereas the current canonical products are `TNG50-1_snap099_subhalo503987_canonical_v1.h5` and `TNG50-1_snap099_subhalo503987_CIC_fields_v1.h5`. These are different schemas and should not be loaded through a guessed compatibility path.
4. **Execution-order fragility:** The notebook mixes environment discovery, data extraction, analysis, plotting, and shell/Git inspection. A successful execution count is not proof of a clean top-to-bottom run; several cells depend on variables and files created in earlier sessions.

## Recommended next action

Create a new, reproducible TNG Lab notebook (do not overwrite `Untitled.ipynb`)
that:
- locates and validates the canonical v1 HDF5 and CIC products;
- records simulation identity, snapshot, subhalo, units, Hubble parameter, input hashes, and package versions;
- defines all apertures and configuration in one deterministic setup cell;
- imports the tested Phase 0.3 estimator module from the development branch;
- runs the Variant A reproduction gate before B/C;
- writes results to a new, timestamped diagnostics directory without modifying source data;
- labels simulation renderings and observational mock images correctly.

## What this audit does not establish

This is a source/output audit of the saved notebook. It does not establish that
all 21 cells currently fail, nor that any of the old numerical outputs are
invalid. The five failures above are the five error outputs actually stored in
the tracked notebook. No fresh TNG Lab execution was performed during this
audit.
