# GNL-XL Extended Training Campaign — Design & Runbook (2026-12-25)

This documents the campaign configuration decisions BEFORE the runs, with
their justification, so every choice is auditable. All results quoted in
this file come from `runs/*/run_summary.json`, `runs/*/history.jsonl` and
`eval/*/evaluation.json` produced by the prior session (2026-12-23) and
verified on disk at session start.

## 0. Session starting state (verified)

- Sandbox: 2 CPU cores, 3.9 GB RAM, no GPU, torch 2.16.0+cpu installed.
- Checkpoints on disk: baseline / S / M / L / L_bkl005 / XL (+loss pilots),
  including `runs/L/best_val.pt` (13,528,387 params, epoch 38, val TV
  0.3200) and `runs/XL/best_val.pt` (24,819,443 params, epoch 12, val TV
  0.3902). XL's `last.pt` is absent (run ended without it).
- Dataset: manifest `acquisition.jsonl` (636 galaxies, 445/95/96 disjoint,
  verified again this session) + 105/636 npz on disk; 531 re-downloaded
  this session via the TNG API with per-galaxy verification
  (n_particles_in and mass_in_grid match the manifest to <1e-9 relative;
  npz bytes differ from the originals by float32 accumulation-order noise,
  `sha_match=False`, documented in `manifest/restore_log.json`).
- Known code caveat: `tng/dataset.py` and `models/gnl_cvae3d.py` are the
  post-recycle REBUILDS. Strict state-dict load reproduces both parameter
  inventories exactly (verified this session). The rebuilt forward path
  includes the empirically calibrated `PHI_SCALE = 0.615`; this affects
  re-evaluations of OLD checkpoints (quantified this session, see report),
  but is baked into any newly trained model self-consistently.

## 1. Why XL looked worse than L (diagnosis from artifacts)

- XL trained 12 epochs / 2,277 s wall; L trained 40 epochs / 3,353 s wall.
  XL's val TV was still monotonically improving at epoch 12
  (0.4045 -> 0.3902, epochs 2-12) and its mass error was still falling
  (0.362 -> 0.096). XL was simply undertrained relative to L.
- Gradient norms per module (eval/XL_diag/diagnostics.json, epoch 12):
  encoder.phi 12.3, encoder.view 10.3, mass_head 8.6 vs decoder ~0.8-2.1 —
  the encoder receives much hotter gradients than the decoder, motivating
  an LR probe (Section 3).
- Inference cost: 0.895 s/galaxy for 8 draws (0.89 s of it in the decoder).

## 2. Measured environment facts (this session)

- One XL train step (batch 8): 2.64 s -> ~160 s/epoch incl. eval (55
  steps + eval every 2 epochs). bf16 autocast: same 2.64 s (no CPU speedup)
  -> **fp32 used**, documented decision; no mixed precision claim.
- Full 400-epoch budget would need ~17-18 h — beyond one session's wall
  clock. The staged protocol below is designed for checkpointed resumability;
  any partial completion is reported honestly.

## 3. Hyperparameter investigation (probes before the campaign)

Controlled 8-epoch probes of the XL variant on the FULL restored 445-galaxy
train split, both under the campaign schedule (400-epoch cosine horizon,
5-epoch LR warmup, min_lr_frac 0.05, KL warmup matched to L's absolute 10
epochs => frac 0.025):

| probe | lr    | hypothesis                                            |
|-------|-------|-------------------------------------------------------|
| A     | 3e-4  | previous XL default (baseline replication)             |
| B     | 1.5e-4| halved LR: encoder gradients >10 suggest too-hot LR    |

Selection rule: lower validation TV at epoch 8, with stability (NaN skips,
grad norms) as tie-breaker. The winning probe is resumed (from its last.pt)
as the main campaign; the loser's history.jsonl is preserved as the
negative control. All other hyperparameters held at the L-flagship values
(batch 8, wd 1e-4, beta_kl 0.01, w_spatial 1, w_mass 1, w_proj 0.5,
view dropout 0.1, grad clip 5.0) — justified by the previous session's
loss-weight pilot (4 configurations on M) and KL ablation; nothing is
changed simultaneously with the LR probe.

## 4. Main XL campaign (mandate Section 2)

- Trainer: `scripts/train_campaign.py --variant XL --epochs 400
  --stage-marks 40,100,200,400 --patience-evals 10` (early stopping =
  20 epochs without val-TV improvement; best_val.pt never discarded;
  last.pt resumable; stage snapshots at 40/100/200/400).
- Schedule: 5-epoch LR warmup, cosine to 5% of peak over the 400-epoch
  horizon. Stage gates (40/100/200/400) are analysis checkpoints; the run
  may stop earlier by early stopping (mandate-compliant) or by session
  wall-clock, in which case the resumable state + history are delivered.
- Logging (every eval epoch, JSONL): train total/spatial NLL/mass Huber/
  KL/projection MSE, val TV (+median/std), val mass rel/dex error, MAE,
  RMSE, Pearson, mass conservation, prob-sum, projection MSE, coverage68/
  95, sample diversity, voxel sample std, lr, grad norm, epoch seconds,
  wall seconds, RSS memory, NaN skips.

## 5. Fair comparison protocol (mandate Section 6)

- **L-retrain control**: L retrained from scratch under the rebuilt code
  with the ORIGINAL L protocol (40 epochs, cosine-to-zero over 40 epochs,
  no warmup, eval 4 samples, patience 8) — validates the rebuilt pipeline
  against L's recorded val TV 0.3200 and gives a same-code L reference.
- Equal-epochs comparison: XL at epoch 40 (stage snapshot) vs L at 40
  epochs (original + retrain). Schedule-shape difference disclosed (XL's
  400-horizon keeps LR high at ep 40; L's cosine terminated at ep 40).
- Equal-compute comparison: val TV vs cumulative wall-time (L total
  3,353 s vs XL at the same wall-clock point).
- Test-split evaluation (mandate Section 7) of the FINAL selected models
  only: `evaluate_v2.py` (TV, mass errors, MAE/RMSE, Pearson, projections,
  coverage, diversity + binned generalization), robustness via
  `run_robustness.py` (missing views, 5/10/30% noise, PSF, combined), and
  fresh architecture diagnostics. The 96-galaxy test split is read only
  once, after selection; no test-driven decisions.

## 6. Deliverables

- `runs/XL_campaign/` (history, best/stage/last checkpoints, configs),
  `runs/XL_probeA|B/`, `runs/L_retrain/`
- `eval/XL_campaign/`, `eval/L_retrain/`, `eval/XL_rob/`,
  `eval/XL_campaign_diag/`, `eval/campaign_figs/`
- PDF report + machine-readable results + this runbook in
  `download/GALFOLD_GNLXL_CAMPAIGN/` at session end.
