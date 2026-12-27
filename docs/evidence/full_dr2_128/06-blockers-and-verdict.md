# 06 — Stop conditions, blockers and verdict

## Verdict

**`BLOCKED — DATA, SCIENTIFIC OR COMPUTATIONAL REQUIREMENTS NOT MET`**

Zero cohort-scale 128³ training was performed. What *was* performed, on genuine data, is a
complete 128³ contract implementation and a passed two-galaxy, twenty-update smoke run.

## Stop conditions that fired

| Stop condition (from the mission) | Status | Evidence |
| --- | --- | --- |
| incomplete acquisition | **FIRED** — 3 of 1144 members have 128³ products (0.26 %) | `coverage.json`, `readiness.json` (`products_complete: false`) |
| 128³ forward/backward failure on GPU | **not a failure, but no GPU exists** on the configured runner; Phase 4 acceptance is therefore unmet | `smoke_report.json → hardware`, this file |
| upsampled target | not fired — `upsampling_used: false`, L1 6.7 % between grids | `03` |
| failed mass accounting | not fired — residuals ≤ 2.0e-15, catalogue ≤ 2.2 ppm | `02` |
| split / reserved violations | not fired — sha256 `bf9db1ad…253c8`, 10 reserved excluded, `host_leakage: 0` | `split.json`, `coverage.json` |
| provenance / resume failure | not fired — reload and provenance match, cross-contract refused | `05` |
| implicit Cohort-128 selection | not fired — contract comes from the dataset manifest and refuses substitution | `04` |

According to the mission's own rules, "do not train while incomplete" and "a 30-galaxy subset is
not an acceptable substitute", so the incomplete acquisition alone forbids the full-cohort run.

## Blocker 1 — the data (the decisive one)

1144 members × ≈963 MB ≈ **546 GB**, ≈85 CPU-hours of downloads plus assembly, 6–8 dispatches of
the 90-minute budgeted workflow job. Mission 6 measured 963 MB and ≈4.5 min per galaxy for 64³;
the 128³ target adds 6–8 MB per galaxy, so the cost is essentially unchanged — but so is the
budget. Finishing it is a scheduling decision (how many dispatches the owner wants to spend),
not a code problem. The acquisition is resumable and every completed galaxy is verified against
its checksums, so it can be continued exactly where this package stops.

Two real acquisition hazards surfaced and are recorded rather than hidden:

- the TNG server intermittently returns **HTTP 504** on large products (galaxy 1 on one
  resolution audit, galaxy 229933 on one acquisition); retries succeed;
- the 90-minute per-dispatch budget is consumed by roughly 20 galaxies, so a 1144-member run
  must be spread over several dispatches by design.

## Blocker 2 — no GPU on the configured runner

Phase 4 requires "on the configured GPU runner (no TPU)" a real 128³ forward+backward, finite
loss/gradients, all parameters receiving gradients, peak memory and step time, checkpoint
create/reload, and no silent CPU fallback. The configured runner is `ubuntu-latest`: 4 CPUs, no
CUDA device, `torch.cuda.is_available() == False`. Every requirement except the GPU-specific
memory/time numbers was met on CPU (14/14 verification checks, 48 parameter tensors with
gradients, 30.85 s forward+backward, 8 130 MB peak RSS, checkpoint round-trip). The GPU numbers
do not exist because the hardware does not exist.

Meeting Phase 4 needs one of:

1. a GPU runner label in this repository's workflow (owner decision; the execution-safety rules
   require explicit authorisation of new compute), or
2. an owner-authorised equivalent GPU host running the same script
   (`scripts/audit/full_dr2_smoke.py` is device-agnostic: `--device cuda`).

## Blocker 3 — no full-cohort training (consequence of 1 and 2)

Phase 6 (845 Train / 154 Val / 145 Test, early stopping on validation, full histories, separate
mass and shape diagnostics, sealed Test partition) requires both the 1144-member dataset and
compute that does not exist here. Projected CPU cost for a 200-epoch run at the measured 63.6 s
per update is ≈2 990 CPU-hours; no GPU projection is possible without a GPU measurement.

## What is genuinely finished

- **Phase 2 — done.** A separate, versioned 128³ contract generated from raw PartType-4
  particles; 3 genuine products; mass accounting at machine precision; resolution audit on two
  galaxies with the pixel-scale statement; the 64³ artifacts untouched.
- **Phase 3 — done.** Explicit contract selection, versioned 128³ model config, cross-contract
  refusal in both directions, provenance that pins dataset/target/split/normalisation/model
  config, 64³ checkpoints refused by the 128³ model, model family and objective unchanged
  (`lambda_proj = 0`, Msun-per-voxel sum).
- **Phase 5 — done.** The authorised two-galaxy, twenty-update smoke run passed every acceptance
  criterion on real data (see `05`).
- **Phase 4 — partially done, honestly labelled.** Everything measurable on CPU was measured; the
  GPU-specific requirements are unmet because there is no GPU.
- **Phase 1 — 0.26 % done.** Resumable, verified, disclosed per galaxy.
- **Phase 6, 7 — not started** (7's evidence package is this directory, for what exists).

## Test and evidence integrity

- `950 passed, 4 skipped` with torch; `654 passed, 33 skipped` without torch.
- 21 dedicated mission-7 tests in `tests/test_full_dr2_128.py`.
- No 128³ tensors, checkpoints or images are committed to Git; they live in the CI artifact
  `full-dr2-128-tensors` (14-day retention) and `/tmp` on the runner.
- The `test` partition was never read; its 145 members remain sealed pending separate
  authorisation.

## Next steps, in order

1. Acquire the remaining 1141 members (6–8 dispatches of `cohort_count=dr2x:<n>` after raising
   the per-dispatch galaxy limit, or a dedicated acquisition loop).
2. Add a GPU runner (owner authorisation) and re-run
   `scripts/audit/full_dr2_smoke.py --device cuda --authorize-optimizer-steps`, then record
   128³ GPU peak memory and step time.
3. Run Phase 6 with the full split, checkpoint every 50 updates, early stopping on Val, and a
   sealed Test partition.
4. Only then is a `FULL DR2 128³ TRAINING COMPLETED` verdict in reach.
