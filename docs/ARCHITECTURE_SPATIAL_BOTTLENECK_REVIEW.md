# Architecture Review: Spatial-Bottleneck Question (M1.7)

**Date:** 2026-12-21
**Question:** does the current convolutional decoder
(`MultiviewCVAE3D`, D-014) scale to 32³ and 64³ output voxels within
Tesla T4 memory/compute limits, or is the architecture spatially
bottlenecked?
**Evidence artifact:** `outputs/m1_7_spatial_bottleneck/evidence.json`
(gitignored run output; regenerate with the command in §4).

Evidence classes are strictly separated: §1 is EXECUTED measurement,
§2 is ANALYTIC ESTIMATE with stated assumptions, §3 is design commentary,
§4 is the recommendation. **No reconstruction-quality claim is made
anywhere in this document** — quality at 32³/64³ has not been measured.

## 1. EXECUTED evidence — local CPU measurements

Probe: `scripts/analysis/m1_7_spatial_bottleneck_probes.py`
(`tests/test_spatial_bottleneck_probe.py` guards it in CI).
Configuration: defaults (`decoder_coarse=8`, `decoder_base=8`,
`latent=16`, `feat_dim=64`), batch 2, K=3 views, 64×64 images, synthetic
inputs, forward + backward + one Adam step per resolution.

| out_vox | params | step time (s, CPU) | peak RSS (MiB, CPU) | losses/grads finite |
|---|---|---|---|---|
| 16 | 392,914 | 0.035 | 722 | ✅ passed |
| 32 | 394,650 | 0.074 | 736 | ✅ passed |
| 64 | 396,386 | 0.535 | 838 | ✅ passed |

Observed facts:

- One training step completes at all three resolutions with finite losses
  and gradients (measured, CPU).
- Step time grows ~15× from 16³ to 64³ on CPU (conv cost scales with
  voxel count; sub-second even at 64³ locally).
- Parameter count grows only by one small Conv3d stage per doubling
  (+1,736 params; <1 % total): **the decoder's capacity is essentially
  fixed while the output space grows 64×** (4,096 → 262,144 voxels).
- Peak process RSS stays below 0.9 GiB locally (CPU; framework overhead
  included).

## 2. ESTIMATED — analytic T4 budget (formulas, not measurements)

Formulas derive from the module's tensor shapes (see script docstring);
constants: NVIDIA Tesla T4 public specs — 16 GB GDDR6, 320 GB/s,
8.1 TFLOPS FP32. Stated assumptions: training step ≈ 3× forward FLOPs;
TPUT efficiency 40 % of peak FP32 (assumption, never measured on T4);
Adam = 16 B/param; activations = input+output retained per Conv3d stage.

| out_vox | activations+optimizer (GiB) | fits T4 with 2× headroom | step FLOPs | est. T4 step (s, FP32 @ 40 %) |
|---|---|---|---|---|
| 16 | 0.007 | ✅ | 2.70×10⁸ | <0.001 |
| 32 | 0.012 | ✅ | 9.53×10⁸ | <0.001 |
| 64 | 0.046 | ✅ | 6.42×10⁹ | ~0.002 |

Estimates scale linearly in batch size (property of the formulas): even at
batch 32, 64³ training state ≈ 1.5 GiB — far below the 16 GB budget.
The dominant memory terms are not the decoder at all; they would be data
targets (64³ clean volumes) and any wider-channel variant.

## 3. Design commentary (reasoning, not measurement)

1. **Memory/compute are not the binding constraint** at 64³ for the
   current fixed-width decoder (8 channels throughout). The T4 budgets in
   §2 have 1–2 orders of magnitude of headroom.
2. **Capacity is the plausible bottleneck.** All spatial detail must pass
   through a coarse 8³×8 feature volume (4,096 numbers → 262,144 output
   numbers at 64³, a 64× expansion) produced by a linear layer from the
   80-dim (z, φ) input, then refined by *nearest*-upsample + 3×3×3 conv
   stages. Nearest upsampling adds no learned high-frequency content;
   whether the fixed 8-channel width can represent fine structure at 64³
   is a **quality question that this probe deliberately does not answer**
   (no training data, no quality metric here).
3. **Data-side cost likely dominates**: generating/depositing clean 64³
   targets and 64³-resolution observations costs far more than the model
   step (§2), and was not measured in this mission.

## 4. Recommendation (clearly separated from evidence above)

*Based on §1–§3, not on any executed quality experiment:*

1. **Do not treat T4 memory/compute as a blocker for 64³** — the measured
   step completes on CPU in 0.54 s and the analytic T4 budget has >300×
   headroom at batch 2. Feasibility is supported; **quality is open**.
2. **Keep 32³ as the default** (`MultiviewConfig.out_vox`) until a quality
   experiment compares 32³ vs 64³ on identical data — resolution doubling
   is cheap on hardware but unproven scientifically.
3. **If capacity proves limiting**, the scaling knob is `decoder_base`
   (8 → 16/32), which multiplies decoder activations/compute by 4–16× —
   still within the §2 budgets. `decoder_coarse` (8) and the nearest
   upsampling path are the structural knobs for high-frequency fidelity
   and would need an A/B experiment.
4. **Run the 32³-vs-64³ quality comparison as its own task** with real or
   synthetic matched datasets and the M1.6 evaluation metrics
   (TV / mass / projection on held-out systems) — not as part of the
   Kaggle smoke runner.

## 5. Reproduction

```bash
PYTHONPATH=src python scripts/analysis/m1_7_spatial_bottleneck_probes.py \
  --out outputs/m1_7_spatial_bottleneck
pytest tests/test_spatial_bottleneck_probe.py -q
```
