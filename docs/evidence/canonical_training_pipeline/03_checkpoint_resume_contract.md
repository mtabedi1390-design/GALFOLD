# 03 — Checkpoint and resume contract

Schema: `galfold.canonical_training.checkpoint/v1`
Code: `save_checkpoint`, `load_checkpoint`, `Trainer.save/load` in `galfold.canonical_training`

## 1. What a checkpoint contains

| Block | Contents |
| --- | --- |
| `schema` | `galfold.canonical_training.checkpoint/v1` |
| `provenance` | split membership SHA-256, dataset fingerprint (manifest file bytes, else manifest-dict hash) **and its source**, preprocessing version and its source split, data/view/target contract versions, target extent/voxel count/unit, model config, adapter source hash, mass convention, repository SHA, UTC timestamp |
| `model` | config dict and full `state_dict` |
| `parameter_checksum` | SHA-256 over sorted `(name, dtype, shape, bytes)` of the state dict |
| `optimizer` / `scheduler` | full state dicts |
| `rng` | torch, NumPy and Python RNG states |
| `trainer` | counters (`epoch`, `update`, `micro_batches`, `optimizer_steps`, `scheduler_steps`), early-stopping state, history, train config |

## 2. Atomicity

The payload is written to `<name>.tmp` and moved onto the real name with `os.replace`. A
failure mid-write leaves the previous checkpoint intact and no partial file behind; the
temporary file is removed in a `finally` block. Tested by monkeypatching `torch.save` to
raise (`test_checkpoint_write_is_atomic`).

## 3. What makes a checkpoint loadable

Refused with `CheckpointMismatch` when any contract-critical field differs from the
current environment:

* `split_membership_sha256`
* `dataset_fingerprint` (dataset manifest bytes)
* `normalization_version`
* `data_contract`, `view_contract`, `target_contract`
* `adapter_sha256`
* `model_config`

Also refused:

* an unknown schema string;
* a missing file;
* a **parameter checksum that does not match the loaded weights** (corruption or
  tampering), checked after `load_state_dict`.

Recorded but **not** blocking: a different `repo_sha`. Code may legitimately move on while
the scientific contract is unchanged; the mismatch is returned in `warnings` so a reviewer
sees it, and the run can still resume. This is the one field where "reject" would be
obviously wrong — reloading after a documentation commit is not a scientific change.

## 4. Resume semantics

`Trainer.fit(resume_from=path)`:

1. validates the checkpoint against the provenance computed *now*;
2. restores model, optimizer and scheduler state and the RNG streams;
3. restores counters, early-stopping state and history;
4. continues from `counters["epoch"]` with the same deterministic order function, so the
   remaining epochs see the same galaxy ordering a fresh run would have produced.

`Trainer.load(path)` is the same check without the loop, used by tooling.

## 5. Evidence from this mission

`verification.json` → `checkpoint`:

* written at the V1 configuration, **656 922 bytes**;
* reloaded into a *fresh* model whose checksum differed beforehand;
* `round_trip_ok: true` — the reloaded checksum equals the trained model's checksum;
* `warnings: []`;
* counters restored exactly from the run (`epoch`, `update`, `micro_batches`,
  `optimizer_steps`, `scheduler_steps`);
* a deliberately mismatched split hash raises
  `checkpoint does not describe the current scientific contract: split_membership_sha256`.

Tests: `test_checkpoint_roundtrip_restores_weights_counters_and_rng`,
`test_checkpoint_rejects_a_different_scientific_contract`,
`test_checkpoint_rejects_a_different_model_configuration`,
`test_checkpoint_rejects_tampered_or_mismatched_weights`,
`test_checkpoint_write_is_atomic`, `test_checkpoint_records_provenance_fields`.

## 6. Known limits

* `torch.load(..., weights_only=False)` is used because the payload contains NumPy and
  Python RNG states. That means a checkpoint is a pickle and must be treated as trusted
  input: only load checkpoints this pipeline wrote.
* Checkpoints are **not** committed to the repository (AGENTS.md §7). They live in the run
  directory and are identified by checksum and provenance in the run summary.
* The parameter checksum protects against corruption and accidental weight substitution,
  not against a deliberate adversary who rewrites both weights and checksum.
