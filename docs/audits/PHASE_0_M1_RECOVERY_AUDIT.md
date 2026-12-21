# M1 Phase 0 — Recovery and audit of the previous session's work

**Date:** 18 December 2026
**Base:** `main` @ `91664561adf4ad3547d905126945586e132e080b`
**Status:** complete

This report records what was recovered from the previous session, what was
independently re-tested, what had to be corrected, and what may safely be used
going forward. It does not claim that `main` contains any of this work.

---

## 1. Verified baseline

| Item | Value | Evidence |
|---|---|---|
| Default branch | `main` @ `9166456` | `git rev-parse`, `git ls-remote` |
| Remote branches | 10, none containing the Phase 0.3.4 work | `git ls-remote --heads origin` |
| CI on `main` | green, 53 tests (3 Python versions) | run 49771079850, recorded in the previous handoff |
| Session credential | **read-only**; `git push` and `POST /git/refs` both 403 | `curl` + `git push` |

The previous session's push failure is confirmed and still in force. No branch
or pull request from that session exists on the remote. Everything below is
local only.

## 2. Recovered artifacts

All were found intact in the working tree.

| Artifact | Identity | SHA-256 |
|---|---|---|
| Branch / commit | `phase-0.3.4/canonical-comparison` @ `30cbe4d` | — |
| Portable patch | `/tmp/galfold-phase-0.3.4.patch` | `ddee5a79e1455c33ea7f321a77321fb409cc513b1cf03aa091d5a8147b22a451` |
| Reconstructed canonical input | `/tmp/canon_api/canonical_v1_from_api.h5` | `ba4141cb5359dc6e23de39a5aa463150a050a98e6646d45d53b6983cf28121a5` |
| Input provenance | `/tmp/canon_api/provenance.json` | `efc489c7848959e5f79731440b976f29ac6daac5aedcd23960ac9e88231426cd` |
| Canonical A/B/C outputs | `/tmp/canon_api/run1/` (5 files) | — |
| Test suite | 93 passing at `30cbe4d` | re-run in this session |

The 93-test claim is therefore verified, not merely reported.

## 3. Audit findings

### 3.1 Provenance of the six-decimal gate reference — **verified**

The concern was that a 1e-6 tolerance implies a reference known to 1e-6, and
the per-aperture print lines in the notebook show only four decimals. The
six-decimal values do appear in the notebook, in the `display(summary.round(6))`
table of cell 13:

```
        R_kpc  Rhalf        N     mass_Msun  q_b_over_a  s_c_over_a
0    3.225902    1.0   575540  3.238150e+10    0.454728    0.320712
1    6.451804    2.0   835705  4.740994e+10    0.654349    0.242951
2   16.129510    5.0  1026534  5.851485e+10    0.959102    0.323840
3   32.259019   10.0  1048448  5.983537e+10    0.961870    0.422024
4   64.518038   20.0  1062599  6.066840e+10    0.670145    0.372519
5  161.295096   50.0  1072638  6.125086e+10    0.804787    0.401956
```

**Verdict:** the gate reference is observed data, not a reconstruction of it.
The revision from 5e-5 to 1e-6 is justified by the recorded precision.

### 3.2 Variant A against the historical algorithm — **verified**

`tests/test_ellipsoidal_estimators.py::legacy_cell13_shape` was compared line by
line against `Untitled.ipynb` cell 13. The loop, the volume-equivalent
semi-major axis, the mass-weighted centroid and covariance, the eigenvalue
ordering, the right-handedness fix, and the `delta < tol and N == previous_N`
stopping rule are identical. The only differences are cosmetic (unused
`b`/`c` locals, parameterised constants). Twelve parametrized cases pin the
production implementation to it.

### 3.3 Membership differences between variants — **corrected**

The previous report stated that recentring moved "at most 54 of ~10^6
particles", inferred from the difference in particle *counts*. That inference is
invalid: a count difference is a lower bound on the symmetric difference of
the masks. Measured directly (`scripts/audits/audit_phase_0_3_4_claims.py`):

| R/R_half | N_A | N_A − N_C | A xor C | A xor B |
|---|---|---|---|---|
| 1 | 575,540 | −26 | **652** | 0 |
| 2 | 835,705 | +23 | **867** | 0 |
| 5 | 1,026,534 | −16 | 68 | 0 |
| 10 | 1,048,448 | −1 | 9 | 0 |
| 20 | 1,062,599 | −54 | 74 | 0 |
| 50 | 1,072,638 | 0 | 0 | 0 |

At 1 R_half the masks disagree on 652 particles while the counts differ by 26:
the earlier statement understated the membership change by a factor of ~25.
Variant B, by contrast, returns a mask *identical* to Variant A at every
aperture, which is a stronger statement than the "Δ = 0.0" previously reported
for the axis ratios.

The estimator now exposes its terminal mask so this comparison is possible at
all; previously the mask was computed and discarded.

### 3.4 Input identity — **downgraded**

The previous report claimed the reconstruction "establishes that the particle
set is the canonical one". That is stronger than the evidence. What is actually
established:

| Test | Result |
|---|---|
| Particle count, wind particles | identical |
| Σ mass, 1e10 M☉/h | `4.153311554065965`, identical to all printed digits |
| Particle R_half | `3.225964997376438` kpc, difference 0.0 |
| Enclosed mass, all six apertures | reproduces the notebook to ≤1.3e-7 relative |
| Variant A N, iterations, b/a, c/a | gate passed at 1e-6 |
| **Particle-level identity via `ParticleIDs`** | **not demonstrated** |

The enclosed-mass test is membership-sensitive and is the strongest evidence
available, but it is still an aggregate. `ParticleIDs` was not requested in the
cutout and the canonical file's identifiers are not reachable from here, so
particle-level identity is unverified. **Claims of bit-identity should be read
as "identical under every audited invariant", nothing stronger.** The next
authorised data access should request `ParticleIDs` and record them in the
manifest to close this gap.

### 3.5 Orientation uncertainty — **measured, previous estimate pessimistic**

The previous report extrapolated an axis-direction error of "a few degrees"
from a synthetic run at 10^5 particles. Measured directly on the canonical
galaxy by bootstrap resampling (25 resamples, Variant A, seed 20261218):

| R/R_half | b/a | sd(b/a) | mean axis angle | p95 axis angle |
|---|---|---|---|---|
| 1 | 0.45473 | 1.44e-3 | 0.21° | 0.47° |
| 5 | 0.95910 | 1.62e-3 | 0.79° | 1.99° |
| 20 | 0.67015 | 5.11e-3 | 0.27° | 0.48° |

Axis directions are determined to ~0.2–0.8° (mean) and ≤2° at 95 %, even where
b/a ≈ 0.96. The extrapolation was pessimistic by about a factor of three.

Two caveats. Bootstrap scatter measures particle-sampling variability only; it
does not include systematic error from the shared ellipsoidal model. And the
sampling floor on b/a (1.4e-3 to 5.1e-3) is three orders of magnitude above the
1e-6 gate tolerance, which confirms the gate is a determinism check and must
never be read as a statistical agreement test.

### 3.6 Synthetic reference experiments — **valid, with one documented flaw**

The Hernquist/triaxial construction was checked against its analytic
expectation. The constant-*m* shell property does hold (test
`test_constant_shell_of_triaxial_cloud_has_the_analytic_axis_ratios`). One flaw
was found and documented during the original work: the untruncated Hernquist
second moment diverges, so the covariance of a full cloud is dominated by a few
tail particles and is not a usable reference. The experiment uses only
constant-*m* subsets, and the limitation is stated in the report.

### 3.7 Claims that were already appropriately hedged

- "Three estimators agreeing does not make the ellipsoid correct" — retained.
- The aperture dependence being a property of the object — supported, and now
  additionally supported by `|A xor B| = 0`.
- The distinction between intrinsic mass projection and telescope imaging —
  retained throughout.

## 4. Data access status

The previous session obtained the canonical particle data from the public TNG
cutout API using an API key. **That key was exposed in a conversation
transcript and is treated as compromised.** It has not been used in this
session.

All TNG file endpoints require authentication. Verified in this session without
any credential:

```
GET /api/TNG50-1/files/skirt_atlas2/   -> 403 Failed session auth (and no API-Key sent)
GET /api/TNG50-1/files/skirt_atlas/    -> 403 Failed session auth (and no API-Key sent)
```

Consequently the TNG50-SKIRT Atlas DR2 products — which Phase 1 requires — are
**not obtainable in this session**. No substitute or mirror was located, and no
unauthenticated route was assumed to exist.

The authoritative DR2 specification (from the public TNG data documentation,
section 7) records: TNG50-1 at z=0 only; the 1,154-subhalo sample with
M⋆ > 10^9.8 M☉; 18 UV–NIR broadband filters plus sub-mm coverage in DR2; 100 pc
resolution; 160 kpc field of view; **five observing positions**; dust-obscured,
dust-free and physical-property products; one `.tar.gz` per subhalo
(10 MB – 2 GB) at
`/api/TNG50-1/snapshots/99/subhalos/<id>/skirt/skirt_atlas2.tar.gz`;
Baes et al. (2024, DR1) and Baes et al. (2026, DR2) as the citations.

## 5. Security closure

| Action | Status |
|---|---|
| Credential used in this session | No |
| Local copy `~/.tng_api_key` | **removed** |
| `TNG_API_KEY` in the session environment | **unset** |
| Key present in any file under `~` or the repo | none found |
| Key present in any commit (`git log -S`) | none |
| Replacement credential requested | No |

Rotation remains the account owner's responsibility and has not been confirmed.
Until it is, treat the exposed key as live and compromised.

## 6. What may safely be used

**Safe, with the stated caveats:**

- The canonical A/B/C comparison results in
  `docs/PHASE_0_3_4_CANONICAL_RESULTS.md`, as amended.
- Variant A reproduces the historical baseline; the gate is a determinism check.
- Variant B is mask-identical to Variant A on this galaxy.
- Variant C changes b/a by ≤2.5e-3 and membership by ≤867 particles.
- The aperture dependence of b/a, and the bootstrap uncertainties in §3.5.

**Not to be used as stated, corrected above:**

- "bit-identical" / "particle-identical" for the reconstructed input.
- "at most 54 particles moved" between Variants A and C.
- "a few degrees" of orientation error at the canonical particle count.

**Not usable at all yet:**

- Anything requiring DR2 images. Phase 1's gate cannot be evaluated until
  authorised access exists.
