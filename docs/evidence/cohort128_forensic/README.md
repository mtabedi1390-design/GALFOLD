# Cohort-128 forensic audit — training-readiness verdict

**Verdict: `NOT READY`.**

The dataset itself survives scrutiny: every reported count, checksum, population
split and correlation reproduces from the committed evidence, and an independent
re-acquisition of twelve galaxies re-derived the raw physics from source bytes with
zero discrepancies. What blocks readiness is not the cohort — it is the pipeline
that would consume it, plus one test that never executes.

The three decisive reasons, each backed by a machine-checked predicate in
`readiness_scorecard.json`:

1. **The existing loader changes the science (Gate F).** `src/galfold/dr2.py:build_example`
   builds its mass target from **all** PartType4 particles — the wind population
   included — while the audited reference separates genuine stars (`SFT>0`) from wind
   (`SFT<=0`). It also derives the view orientation from an **oracle camera**
   reconstructed from the particles' own angular momentum, not from the frozen
   operational transform `[[-1,0],[0,1]]`. Training on it would not be training on
   the reference this cohort validated.
2. **The audited split is not the split that would be used (Gate E).** The loader
   calls `assign_splits(seed=2026)` and re-selects its own cohort; it never reads
   `split.json` (seed 2027, tercile-stratified, sha256 `cb7cd759…`). The leakage
   guarantees proven here do not carry into the pipeline.
3. **The only end-to-end leakage test never runs (Gate G).**
   `tests/test_leakage_control.py::test_model_input_manifest_excludes_every_target_map`
   skips whenever `/workspace/galfold-data/...` is absent, which is always in CI. A
   skipped contract test is not a passing one.

None of these is a data-integrity failure, and none requires re-acquiring anything.
They require a decision about which semantics training will use, and a loader that
implements the audited ones.

## What was verified, and how

Two independent routes were used. Neither imports the producer's summariser.

**Route 1 — recomputation from committed evidence** (`scripts/audit/cohort128_forensic.py`).
Every headline statistic is re-derived from `manifest.jsonl`, `galaxies/*.json`,
`selection.json` and `split.json`, including an independent re-derivation of the
split membership hash. This proves the summary is reproducible and internally
consistent; it cannot prove the records are true, because the summary came from the
same records.

**Route 2 — bounded re-acquisition from source bytes**
(`scripts/audit/cohort128_reacquire.py`, CI run `52086072852`). Twelve galaxies were
chosen deterministically (seed `20261227`), four from each partition —
train `198188, 486919, 577719, 628949`; val `496186, 541218, 596660, 645295`;
test `39, 96794, 519720, 642220` — spanning all three terciles. Each was downloaded
sequentially, re-derived with audit code, and deleted after its evidence and
checksums were recorded.

| Re-acquisition check | Result |
|---|---|
| archive sha256 and byte count match the record | **12 / 12** |
| 50/50 band×view×dust cells present, 800×800, no CTYPE | **12 / 12** |
| API subhalo identity and snapshot (id, snap=99) | **12 / 12** |
| genuine-star and wind counts reproduce exactly | **12 / 12** (mass difference 0.0) |
| catalogue reconciliation against the **API**, not the record | median **0.582 ppm**, max **3.179 ppm** |
| wind mass vs API `windmass` | ratio median **1.004** |
| periodic wrapping within half the box (API `SubhaloPos`) | **12 / 12** |
| particle IDs unique | **12 / 12** |
| x-mirror dominant over direct orientation | **12 / 12 galaxies, 60 / 60 view comparisons** |
| median correlation of the independent projection | **0.997152** |

The projection is audited with a CIC implementation written for this mission and
tested over all eight dihedral readings, so the frozen x-mirror is recovered without
reusing the producer's projection code. Its correlation is slightly below the
producer's 0.999993 because this audit deposits directly onto 80×80 rather than
800×800 and block-averaging; the *orientation decision* — the part the contract
claims — is unchanged.

## Cohort reconciliation

| Quantity | Reported | Independently verified |
|---|---:|---:|
| Candidates / selected | 128 | 128 (from 1154 catalogue rows, 1144 after exclusions) |
| Attempted | 128 | 128 |
| Distinct validated | 128 | 128 |
| Duplicate validated ids | 0 | 0 |
| Incomplete or failed | 0 | 0 |
| Total attempts | 163 | 163 |
| Retried attempts | 35 | 35 (all retries of selected galaxies; none substituted) |
| Reserved camera-audit galaxies in cohort | 0 | 0 (all ten present in the catalogue) |
| Distinct archive checksums | 128 | 128 |
| Band×view×dust completeness | 128/128 cells | 3200/3200 attenuated, 3200/3200 dust-free |
| Split membership sha256 | `cb7cd759…` | **identical, re-derived from seed + selection** |
| Selection ids | — | **identical**, reproduced from a re-fetched catalogue (sha256 `fcf0b596…` matches) |

Physical reference: 110 263 350 genuine-star and 2 185 wind particles (wind present
in 40 galaxies), catalogue residual median 0.5814 ppm / max 4.7914 ppm from exact
masses, retention inside 80 kpc 0.99746/0.99750/0.99745/0.99761/0.99761 (O1–O5),
worst conservation residual 8.43e-5, no renormalisation — the ≈0.25 % outside the
aperture is reported, not hidden.

Cross-pipeline: x-mirror 0.999993 median versus direct 0.9416/0.9376/0.9263/0.9335/
0.9335, 128/128 wins in every view, mass ratio 1.000012–1.000017, and the declared
1e4 pc² pixel area is applied exactly once in all 640 comparisons. This is
within-ecosystem consistency between two products of the same simulation, **not**
observational validation, and `geometry_verified` remains `false`.

## Discrepancies found

1. **Selection policy text is inaccurate.** `_interior_positions` anchors at both
   tercile endpoints (`round(i·(n−1)/(want−1))`), so 6 galaxies sit exactly at
   fraction 0.0 or 1.0, and no seed enters the algorithm. The recorded policy said
   "interior quantiles" and that the seed breaks rounding ties. Behaviour is
   intentional (wider coverage) and was **not** changed, because the acquired cohort
   depends on it; the docstring and policy string are corrected for future runs and
   a test pins the real behaviour.
2. **The contract file's `schema` string still reads `galfold.r2_camera_contract/v4`
   while `version` is `v6`.** Cosmetic, but a provenance string that disagrees with
   its own version invites a wrong assumption later.
3. **22 members per archive remain unclassified** by the producer's classifier
   (2816 classes over 128 galaxies). They are not intensity and not stellar mass, so
   they cannot leak into model inputs, but they are unaccounted.
4. **Two failed dispatches are recorded, not hidden.** `52085250626` failed because
   the audit script demanded the credential before a public step; `52085492559`
   failed because the audit code mixed array lengths and read the origin from the
   wrong source. Both were defects in this audit's own tooling, fixed with tests.

## Readiness scorecard

| Gate | Status | Decisive evidence |
|---|---|---|
| A — provenance and identity | **PASS** | 128 unique ids, snapshot 99 everywhere, 128 distinct archives, selection reproduced from a re-fetched catalogue, 12/12 archive sha256 re-verified from raw bytes |
| B — physical reference validity | **PASS** | genuine/wind reproduce exactly from raw bytes, header-derived units in all 128, ppm reconciliation against the API, wrap verified 12/12, retention/conservation documented |
| C — DR2 integrity | **PASS** | 3200/3200 cells both treatments, 800×800, `MJy/sr` vs `Msun/pc2` kept apart, zero malformed, no zero-filling, 12/12 archives re-classified raw |
| D — geometry and interpretation | **PASS** | frozen `[[-1,0],[0,1]]` preserved, `geometry_verified=false`, projection losses disabled, x-mirror 128/128 plus 60/60 independent |
| E — split integrity and leakage prevention | **FAIL** | split itself is perfect (128 exactly once, sha matches, audit galaxies absent), but the training path re-splits with seed 2026 and never reads `split.json` |
| F — training-interface validity | **FAIL** | target includes wind particles, camera is an oracle from particle angular momentum, images are log self-normalised, no tensors are delivered |
| G — reproducibility and test coverage | **FAIL** | statistics reproducible and defects regression-tested, but `test_leakage_control`'s end-to-end leak test skips unconditionally |

`UNVERIFIED` is treated as not-a-pass; here no gate is left unverified, three fail.

## Limitations of this audit

- 116 of 128 galaxies are attested only by their recorded digests. Only the twelve
  sampled galaxies were re-derived from raw bytes. The sample is stratified and
  covers all partitions and terciles, but it is a sample.
- DR2 carries no WCS, so the 0.1 kpc/pixel and 80 kpc field remain the frozen
  convention, not a measured calibration. Every record states this.
- Terciles are defined on catalogue stellar mass only; 20 galaxies have SFR = 0 and
  the cohort's gas/SFR/size composition is not stratified.
- No claim is made that the 3D distribution is uniquely reconstructible, that the
  camera geometry is verified, or that simulation-internal agreement is
  observational validation.

## Tests and CI

- Local, final state: **516 passed, 17 skipped, 0 failed** (`test_audit.json`).
  Skips, exactly: 15 torch (13 modules plus two in `test_spatial_bottleneck_probe`),
  all covered by the CI job "PyTorch GCBP-U tests"; 1 keyring (optional `model-mesh`
  extra); and **1 mandatory leak test that skips in every environment**.
- `52024698889` @ `ea65187` — dispatch, success, matrix 3.10/3.11/3.12 + torch extra.
- `52021148278` @ `7b1cf17` — dispatch, success, included the Cohort-128 acquisition
  job; `7b1cf17..ea65187` differs by two evidence files only.
- `52086072852` @ `8b73b7a` — dispatch, success, 12/12 re-acquisition.
- Two intermediate forensic dispatches failed and are listed with their causes.

## Next scientifically justified action

One bounded mission, no training: make the loader speak the audited language, or
declare a different one explicitly. Concretely — (a) filter `SFT>0` in the mass
target and report wind separately, (b) take view orientation from the frozen
transform rather than the angular-momentum frame, (c) consume `split.json` instead
of re-splitting, (d) either make the leak test runnable without a local data mount
or replace it with a check over archive member names, and (e) emit the tensors
(documented shapes, dtypes, units, normalisation derived from the training partition
only) as a versioned artefact. When those five exist and are tested, the same
scorecard can be re-run; gates E, F and G are the only ones standing between this
cohort and a `READY` verdict.
