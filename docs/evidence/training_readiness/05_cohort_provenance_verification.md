# 05 — Cohort-128 and provenance verification

Schema: `galfold.training_readiness.cohort_verification/v1`
Artifacts: `split_verification.json`, `provenance_verification.json`, `metadata_exposure.json`
(produced by `scripts/audit/training_readiness.py`), plus the committed loader evidence under
`docs/evidence/cohort128_loader/` and `docs/evidence/cohort128/`.

## 1. The split, recomputed from the committed file

| Check | Result |
| --- | --- |
| Schema | `galfold.cohort128.split/v1` |
| Seed | **2027** |
| Total | **128** (`requested_count` 128) |
| Counts | train **89**, val **21**, test **18** |
| Fractions | 0.70 / 0.15 / 0.15 (realised 0.695 / 0.164 / 0.141 by integer cut) |
| Membership SHA-256 declared | `cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe` |
| Membership SHA-256 **recomputed here** from the id lists | `cb7cd759ca94d61d3ad6dd5fb15409f53550c3423a64f586bd3f0c67287ffdbe` |
| Disjoint partitions | yes (three distinct id sets, 128 unique ids) |
| Duplicate galaxy | none |
| Reserved camera-audit ids present | none of the 10 (`63871, 63891, 184935, 208816, 208818, 418335, 544697, 582137, 601997, 610988`) |
| Assignment unit | galaxy — "a galaxy carries all of its views, bands and products" |
| Training performed under this split | `false` (field in the committed record) |

11 of 11 checks pass. The hash is recomputed, not merely compared to the constant.

## 2. No cross-partition galaxy, no image-level split

| Check | Result |
| --- | --- |
| Galaxies in the loader evidence | 128, complete for all three partitions (89/21/18) |
| Partition in the particle audit vs the split file | agrees on 128/128 |
| Partition in the tensor validation vs the split file | agrees on 128/128 |
| Same delivered image file in two partitions | **none** — all 25 member hashes per galaxy were indexed and every hash maps to exactly one partition |
| Duplicate target tensor (`tensor_sha256`) | **none** |
| Views per galaxy | 5 on every galaxy (640 view tensors) |
| Target shape / dtype | 64³ float32 on every galaxy |

Because the assignment unit is the galaxy and membership is disjoint, no view of a test galaxy
can appear in training. The image-hash check is the independent confirmation: it does not trust
the split file at all.

## 3. Provenance completeness

| Check | Result |
| --- | --- |
| `dataset_manifest.split_membership_sha256` | equals the contract constant |
| `archive_sha256` on every galaxy | 128/128 |
| `split_membership_sha256` inside every per-galaxy `provenance` | 128/128 |
| `inputs_by_view[*][*].sha256` | present for all 25 cells of all 128 galaxies |
| `target_contract` per galaxy | `cohort128-target/fov80-n64/v2` on 128/128 |
| `view_contract` | `cohort128-views/published-los-v1` |
| `data_contract` | `cohort128-data/v2` |
| Normalisation | `cohort128-preproc/asinh-robust/v1`, fitted on train only (doc 02, E) |
| Build failures | none (`failures: []`) |
| In-domain mass in the particle audit vs the stored target checksum | agrees to < 1e-6 relative on 128/128 |

17 of 17 checks pass.

## 4. No silent regeneration

* Every per-galaxy record carries the contract versions it was built under, and the builder
  refuses to reuse an artifact built under a different data or target contract
  (`build_canonical_tensors.main` compares both versions before skipping an existing file).
* The target contract version `v2` is the one the loader validated; the mission-3 view contract
  bump was **metadata only** (`v1`→`v2` in the view contract), explicitly not a tensor change.
* This mission ran no builder, wrote no tensor, and mutated no file under `docs/evidence/cohort128*`.
  The only new artifacts are under `docs/evidence/training_readiness/` plus the adapter and its
  tests.

## 5. Metadata exposure: what a sample can tell you about itself

Required by the contract (§6 list) versus what `TensorSample.metadata` / the `.npz` `meta` key
actually exposes. The exposed column was established by executing `tensorise_particles` on a
synthetic particle set (which reproduces the exact key set of `target_diagnostics` and
`populations`) and by reading `build_galaxy` + `save_galaxy` (which define the record and the
keys stripped before storage).

| Required | Exposed as | Status |
| --- | --- | --- |
| galaxy id | `galaxy_id` | present |
| split | `partition` (`train`/`val`/`test`) | present |
| genuine mass | `populations.genuine_mass_msun` | present |
| in-domain mass | `target_diagnostics.in_domain_mass_msun` | present |
| out-of-domain mass | `target_diagnostics.out_of_domain_mass_msun` | present |
| out-of-domain fraction | `target_diagnostics.out_of_domain_fraction` | present |
| grid spec | `target_diagnostics.voxel_kpc`, `voxel_volume_kpc3`, `axis_order` | **partial** — the 64³ extent is implied only by the array shape |
| view-contract version | `provenance.view_contract` | present |
| preprocessing version | — | **missing** — recorded once in `dataset_manifest.normalization_version` and `normalization.json`, never per galaxy |
| provenance hashes | `provenance.archive_sha256`, `tensor_sha256`, `provenance.inputs_by_view[*].sha256`, `provenance.split_membership_sha256` | present |

Additional exposed fields worth naming: `snapshot`, `populations.n_particles_total`,
`n_genuine`, `n_wind`, `genuine_mass_msun`, `wind_mass_msun`,
`target_diagnostics.n_particles_in_domain` / `n_particles_out_of_domain`,
`deposited_mass_msun`, `deposition_residual_msun`, `relative_conservation_residual`,
`boundary_rule`, `renormalised`, `provenance.target_source`, `target_unit`, `data_contract`,
`archive_sha256`, and `images`/`member_audit` provenance.

**Gaps (reported, not invented):**

* **G1 — preprocessing version is not per sample.** A saved checkpoint cannot state, from a
  sample alone, which normalisation produced its input. Mitigation: `CanonicalDataset` fails
  closed unless `dataset_manifest.normalization_version` and the split hash match the
  contract, so the version is enforced globally even though it is not attached per galaxy.
  Severity: low. Action: record the manifest hash in the checkpoint (doc 07), not a rebuild.
* **G2 — the voxel count is implied, not declared.** `voxel_kpc` and `voxel_volume_kpc3` are
  per galaxy; `n_vox` is not. A consumer must trust the array shape, which the adapter checks.
  Severity: low. Action: none in Version 1 beyond the adapter's shape assertion.

Neither gap blocks a Version-1 run; both are recorded so that a future checkpoint cannot claim
more provenance than it has.

## 6. Verdict

**PASS.** Cohort-128 is exactly the contracted object: 128 galaxies, 89/21/18, seed 2027,
membership hash recomputed and equal, disjoint galaxy-level assignment, no shared image across
partitions, full provenance on every member, no regeneration, and two small metadata gaps that
are declared and mitigated rather than assumed away.
