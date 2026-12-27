# 05 — Pipeline integration: one reader, two contracts, no fork

The mission-5 pipeline is extended, not replaced. `GCBPUModel`, the adapter principles, the
training engine, the objective, the scheduler and the checkpoint machinery are untouched.
What changed is how a dataset announces *which* science it belongs to.

## 1. The problem with the old reader

`CanonicalDataset` compared the manifest against module-level constants:
`SPLIT_SHA256`, `EXPECTED_COUNTS`, `DATA_CONTRACT_VERSION`. That is correct for exactly one
dataset. Handing it a Full-DR2 manifest would have failed on the split checksum, and
"fixing" that by editing the constants would have silently redefined Cohort-128 — the one
thing the mission forbids.

## 2. `DatasetContract` (new, `galfold.cohort_contract`)

```python
@dataclass(frozen=True)
class DatasetContract:
    name: str                       # "cohort128" | "full_dr2"
    split_sha256: str
    expected_counts: Dict[str, int]
    data_contract_version: str
    split_schema: str
    target: TargetContract = TARGET_CONTRACT
    reserved: Tuple[int, ...] = RESERVED_SUBHALO_IDS
```

`COHORT128_CONTRACT` reproduces the old constants exactly, and is the default for every
existing call site: `CanonicalDataset(root)` behaves as before, byte for byte.
`FullDR2Dataset(root, split_path)` derives its contract **from the split file it was given**
(`full_dr2_contract`), so the hash is never written into code — a split cannot be
rubber-stamped, only verified.

`load_contract_split` accepts both partition shapes (the flat ID list of Full-DR2 and the
Cohort-128 record shape with `n` / `subhalo_ids` / `tercile_composition`), because a reader
that only understands the new shape would have broken the old contract.

Refusals, all tested in both directions: wrong split schema, wrong membership hash, wrong
partition counts, duplicate membership, a reserved ID inside a split, wrong data-contract
version, wrong target domain, a normalisation fitted for another split.

## 3. Provenance now says which dataset it is

`build_provenance` gained `dataset` and `dataset_contract`, and reads the data-contract
version from the dataset. `"dataset"` was added to `CONTRACT_KEYS`, so a Full-DR2 checkpoint
and a Cohort-128 checkpoint **cannot** be resumed into each other: the mismatch test that
already guarded split/target/model contracts now also guards dataset identity. Cohort-128
checkpoints keep working (their provenance gains a `dataset: "cohort128"` line, which is
informative, not a contract change).

## 4. Normalisation belongs to its split

`fit_normalization` now takes `source_split_sha256` and `fit_partitions`, and the orchestrator
passes the Full-DR2 membership hash. This was a real defect found by the first dispatch: the
Full-DR2 artifact carried the Cohort-128 hash and the reader correctly refused it. The
protection is unchanged — a preprocessing artifact is only accepted for the split it was
fitted on — but it can now be *satisfied* by a second dataset.

## 5. What was deliberately not touched

* `GCBPUModel` architecture, `image_channels`, `out_vox = 64`, `lambda_proj = 0`.
* `v1_objective` (shape + λ_M mass term) and the single supervised uncertainty.
* `Trainer`, `EarlyStopping`, `lr_scale`, checkpoint format, refusal semantics.
* Cohort-128 evidence, split file, tensors, readiness scorecard.
* The physical contract: 80 kpc, 64³, 1.25 kpc/voxel, 100×100 images, 5 views × 5 bands,
  natural-log mass.

## 6. Tests

`tests/test_full_dr2.py` — 31 tests: catalogue identity and parsing, host-field resolution
and fallback, reserved protection, split determinism/seeds/leakage/terciles, hash
recomputability and non-collision with Cohort-128, gap reporting, mass reconciliation,
dataset reading under the new contract, refusal of a Cohort-128 manifest, refusal of a
Full-DR2 split by the Cohort-128 loader, provenance identity, the offline CLI, the workflow
sentinel routing, and the real-data verification harness.

Suites are unchanged elsewhere: 640 passed / 21 skipped without torch, 921 passed /
4 skipped with torch (before the two verify tests were added; 31 Full-DR2 tests pass with
torch installed).
