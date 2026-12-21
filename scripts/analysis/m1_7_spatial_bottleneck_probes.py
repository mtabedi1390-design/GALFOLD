"""M1.7 spatial-bottleneck probes: conv-decoder scaling at 16^3/32^3/64^3.

Answers the architecture question "does the current conv decoder scale to
64^3 output voxels within Tesla T4 memory/compute limits?" with two clearly
separated evidence classes:

* MEASURED (this machine, CPU): instantiate ``MultiviewCVAE3D`` at each
  resolution, run forward + backward + one Adam step on synthetic inputs,
  record wall time, peak RSS, parameter counts, and loss finiteness.
* ESTIMATED (analytic, formulas from the module structure): per-stage
  activation bytes, training FLOPs per step, and a comparison against
  public NVIDIA Tesla T4 specifications (16 GB GDDR6, 320 GB/s, 8.1 TFLOPS
  FP32). Efficiency factors are stated assumptions, never measurements.

No quality claim is made: this probe measures feasibility (memory/time),
not reconstruction quality at higher resolution.

Usage:
    python scripts/analysis/m1_7_spatial_bottleneck_probes.py --out DIR
    python scripts/analysis/m1_7_spatial_bottleneck_probes.py --single 64
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Public NVIDIA Tesla T4 specifications (datasheet values, not measured here).
T4 = {
    "memory_gb": 16.0,
    "bandwidth_gbs": 320.0,
    "fp32_tflops": 8.1,
    "source": "NVIDIA Tesla T4 public datasheet specifications",
}
# Stated assumptions (never presented as measurements).
ASSUMPTIONS = {
    "t4_mpf_efficiency": 0.40,
    "t4_mpf_efficiency_note": (
        "fraction of peak FP32 delivered by a small-batch 3D-conv training "
        "step; assumption, not a measurement on T4"
    ),
    "activation_accounting": (
        "per Conv3d stage: input + output tensors retained for backward "
        "(2 x B x C x R^3 x 4 bytes), plus logits/softmax tensors; "
        "analytic estimate from tensor shapes"
    ),
    "adam_state_bytes_per_param": 16,
    "adam_state_note": "fp32 weight + gradient + 2 Adam moments = 16 B/param",
    "step_flops_factor": 3.0,
    "step_flops_note": "fwd + bwd(~2x fwd) + optimizer, analytic rule of thumb",
}


def _model_config(out_vox: int):
    from galfold.models.multiview_cvae3d import MultiviewConfig

    return MultiviewConfig(
        out_vox=out_vox, decoder_coarse=8, decoder_base=8,
        latent=16, feat_dim=64, summary_n=2, seed=0,
    ).validate()


def run_single(out_vox: int, batch: int = 2, views: int = 3,
               image_hw: int = 64) -> Dict[str, Any]:
    """MEASURED: one forward/backward/Adam step at the given resolution."""
    import torch

    from galfold.models.multiview_cvae3d import (
        MultiviewCVAE3D, training_objective,
    )

    torch.manual_seed(0)
    cfg = _model_config(out_vox)
    model = MultiviewCVAE3D(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    images = torch.randn(batch, views, 1, image_hw, image_hw)
    view_mask = torch.ones(batch, views)
    v = out_vox ** 3
    target_frac = torch.softmax(torch.randn(batch, v), dim=-1)
    target_summary = torch.randn(batch, cfg.summary_n ** 3)
    log_mass_true = torch.randn(batch)

    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    components, _ = training_objective(
        model, images, view_mask, target_frac, target_summary, log_mass_true,
        w_spatial=1.0, w_mass=1.0, beta_kl=0.01, w_proj=0.0,
    )
    t_fwd = time.perf_counter() - t0
    t1 = time.perf_counter()
    components["total"].backward()
    t_bwd = time.perf_counter() - t1
    t2 = time.perf_counter()
    opt.step()
    t_step = time.perf_counter() - t2

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    grads_finite = all(
        p.grad is None or torch.isfinite(p.grad).all().item()
        for p in model.parameters()
    )
    params_finite = all(
        torch.isfinite(p).all().item() for p in model.parameters()
    )
    losses = {k: float(v_.detach()) for k, v_ in components.items()}
    ok = grads_finite and params_finite and all(
        k == "projection_mse" or val == val  # NaN check
        for k, val in losses.items()
    ) and losses["total"] == losses["total"]
    return {
        "evidence_class": "MEASURED",
        "device": "cpu",
        "out_vox": out_vox,
        "batch": batch,
        "views": views,
        "image_hw": image_hw,
        "params": n_params,
        "param_mib": n_params * 4 / (1024 ** 2),
        "fwd_seconds": round(t_fwd, 4),
        "bwd_seconds": round(t_bwd, 4),
        "optim_seconds": round(t_step, 4),
        "step_seconds": round(t_fwd + t_bwd + t_step, 4),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "grads_finite": grads_finite,
        "params_finite": params_finite,
        "losses": losses,
        "passed": bool(ok),
    }


def analytic_row(out_vox: int, batch: int = 2, views: int = 3,
                 image_hw: int = 64) -> Dict[str, Any]:
    """ESTIMATED: activation bytes and FLOPs from tensor shapes."""
    from galfold.models.multiview_cvae3d import MultiviewCVAE3D

    cfg = _model_config(out_vox)
    model = MultiviewCVAE3D(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    r = out_vox
    coarse = cfg.decoder_coarse
    base = cfg.decoder_base
    feat = cfg.feat_dim
    latent = cfg.latent

    # Decoder stage shapes: start (base, coarse^3), double res until out_vox.
    stage_rows = []
    res = coarse
    saved_bytes = 0
    stage_flops = 0.0
    while res < r:
        # Upsample output + Conv3d input/output retained for backward.
        tensors = 2 * batch * base * (2 * res) ** 3 * 4  # bytes, fp32
        flops = 2.0 * batch * (base * base * 27) * (2 * res) ** 3
        stage_rows.append({
            "resolution": 2 * res,
            "channels": base,
            "retained_bytes": int(tensors),
            "conv_flops": flops,
        })
        saved_bytes += tensors
        stage_flops += flops
        res *= 2
    # dec_in linear + logits/softmax at full resolution.
    dec_in_bytes = batch * base * coarse ** 3 * 4 * 2  # input+output
    logits_bytes = batch * r ** 3 * 4 * 2               # logits + prob
    dec_in_flops = 2.0 * batch * (latent + feat) * (base * coarse ** 3)
    logits_flops = 2.0 * batch * (base * 1) * r ** 3
    softmax_flops = 5.0 * batch * r ** 3
    # Encoder: two stride-2 convs over K views (small, constant in R).
    h = image_hw // 2
    enc_flops = (
        2.0 * batch * views * (1 * 32 * 9) * h * h
        + 2.0 * batch * views * (32 * 64 * 9) * (h // 2) ** 2
    )
    enc_bytes = batch * views * 64 * (h // 2) ** 2 * 4 * 2

    fwd_flops = stage_flops + dec_in_flops + logits_flops + softmax_flops + enc_flops
    step_flops = fwd_flops * ASSUMPTIONS["step_flops_factor"]
    train_act_bytes = int(saved_bytes + dec_in_bytes + logits_bytes + enc_bytes)

    opt_bytes = n_params * ASSUMPTIONS["adam_state_bytes_per_param"]
    train_total_bytes = train_act_bytes + opt_bytes
    t4_bytes = T4["memory_gb"] * (1024 ** 3)
    efficiency = ASSUMPTIONS["t4_mpf_efficiency"]
    step_seconds_fp32 = step_flops / (T4["fp32_tflops"] * 1e12 * efficiency)

    return {
        "evidence_class": "ESTIMATED",
        "out_vox": r,
        "params": n_params,
        "decoder_stage_table": stage_rows,
        "train_activation_bytes": train_act_bytes,
        "optimizer_state_bytes": opt_bytes,
        "train_total_bytes": train_total_bytes,
        "t4_memory_bytes": int(t4_bytes),
        "fits_t4_memory_with_2x_headroom": train_total_bytes * 2 < t4_bytes,
        "fwd_flops": fwd_flops,
        "step_flops": step_flops,
        "t4_step_seconds_fp32_at_stated_efficiency": round(step_seconds_fp32, 3),
        "assumption_keys": sorted(ASSUMPTIONS),
    }


def run_all(out_dir: Path) -> Dict[str, Any]:
    resolutions = [16, 32, 64]
    measured = []
    for r in resolutions:
        print(f"[probe] measured run at out_vox={r} ...", file=sys.stderr)
        row = run_single(r)
        assert row["passed"], f"measured probe failed at {r}: {row}"
        measured.append(row)
        print(
            f"  step={row['step_seconds']}s peak_rss={row['peak_rss_mb']}MB "
            f"params={row['params']}",
            file=sys.stderr,
        )
    estimates = [analytic_row(r) for r in resolutions]

    # Capacity observation (params are measured; the ratio is arithmetic):
    capacity = []
    for m, e in zip(measured, estimates):
        r = m["out_vox"]
        capacity.append({
            "out_vox": r,
            "voxel_count": r ** 3,
            "params_at_resolution": e["params"],
            "coarse_volume_numbers": 8 * 8 ** 3,
            "output_numbers": r ** 3,
            "expansion_ratio_output_over_coarse": round(
                (r ** 3) / (8 * 8 ** 3), 3
            ),
        })

    evidence = {
        "probe": "m1_7_spatial_bottleneck",
        "model": "galfold.models.multiview_cvae3d.MultiviewCVAE3D",
        "measured_cpu": measured,
        "estimated_t4": estimates,
        "capacity_observations": capacity,
        "t4_specifications": T4,
        "assumptions": ASSUMPTIONS,
        "scope_note": (
            "feasibility only; no reconstruction-quality claim at 32^3/64^3"
        ),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )

    print("\nMEASURED (local CPU):")
    print(f"{'R':>4} {'params':>10} {'step s':>8} {'peak MiB':>9} {'passed':>7}")
    for m in measured:
        print(f"{m['out_vox']:>4} {m['params']:>10} {m['step_seconds']:>8} "
              f"{m['peak_rss_mb']:>9} {str(m['passed']):>7}")
    print("\nESTIMATED (analytic, T4 budget):")
    print(f"{'R':>4} {'act+opt GiB':>12} {'fits2x':>7} {'step FLOPs':>12} "
          f"{'T4 s (est)':>11}")
    for e in estimates:
        gib = e["train_total_bytes"] / (1024 ** 3)
        print(f"{e['out_vox']:>4} {gib:>12.3f} "
              f"{str(e['fits_t4_memory_with_2x_headroom']):>7} "
              f"{e['step_flops']:>12.3e} "
              f"{e['t4_step_seconds_fp32_at_stated_efficiency']:>11}")
    print(f"\nEvidence written to {out_dir / 'evidence.json'}")
    return evidence


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path("outputs/m1_7_spatial_bottleneck"))
    parser.add_argument("--single", type=int, default=None,
                        help="run one measured probe at this out_vox")
    args = parser.parse_args(argv)

    if args.single is not None:
        row = run_single(args.single)
        print(json.dumps(row, indent=2))
        return 0 if row["passed"] else 1
    run_all(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
