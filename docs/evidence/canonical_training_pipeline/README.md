# Canonical training pipeline — evidence package (Mission 5)

**Verdict: `IMPLEMENTED — AWAITING OWNER-AUTHORIZED SMOKE RUN`.**
Machine-readable: [`readiness.json`](readiness.json), [`verification.json`](verification.json).
No optimiser step was executed, no GPU was used, no dataset was regenerated, and the test
partition was never read.

| File | Contents |
| --- | --- |
| [`01_pipeline_architecture.md`](01_pipeline_architecture.md) | The path Dataset → adapter → batching → model → objective → validation → checkpoint, batching semantics, and the uncertainty decision (one supervised sigma) |
| [`02_training_evaluation_config.md`](02_training_evaluation_config.md) | Pinned model configuration, provisional optimiser settings, the prepared smoke command, evaluation protocol and baselines |
| [`03_checkpoint_resume_contract.md`](03_checkpoint_resume_contract.md) | Checkpoint payload, atomicity, what is rejected on load and what only warns, resume semantics |
| [`04_adversarial_findings.md`](04_adversarial_findings.md) | 18 findings, including the two AdamW steps a draft test executed by accident and how it was fixed |
| [`05_verification_results.md`](05_verification_results.md) | What ran, parameter-integrity checksums, loop mechanics, test counts, and what the results do not show |
| `verification.json` | The machine-readable run: forward/backward, loop counters, checkpoint round trip, refusals, integrity |
| `readiness.json` | 12 readiness checks, all true; open conditions |

## Code

| Path | Role |
| --- | --- |
| `src/galfold/canonical_training.py` | the pipeline: batcher, objective, trainer, checkpointing, evaluation, baselines, controls |
| `scripts/train/canonical_pilot.py` | CLI: `--check-only`, `--dry-run`, or an authorised run |
| `scripts/audit/pipeline_verification.py` | the reproducible verification that produced `verification.json` |
| `tests/test_canonical_training.py` | 41 tests, no optimiser step |
| `src/galfold/gcbpu.py` | uncertainty surface only: `uncertainty_outputs`, `uncertainty_width`, `total_mass_log_sigma` |

## Reproduce

```bash
python scripts/audit/pipeline_verification.py --out docs/evidence/canonical_training_pipeline
python -m pytest tests/test_canonical_training.py -q
```

## Prepared but not executed

```bash
python scripts/train/canonical_pilot.py --dataset /path/to/cohort128_tensors \
    --out /tmp/canonical_smoke --preset smoke --authorize-optimizer-steps
```

Two training galaxies, batch 1, accumulation 2, 20 updates, CPU. It is the smallest run
that exercises the loop end to end, and it requires the owner's authorisation.
