"""Functional GPU/CPU smoke test for the existing GALFOLD model path.

Exercises the REAL project code — ``MultiviewCVAE3D`` and
``training_objective`` — on a tiny synthetic batch: forward, loss,
backward, one Adam update, finiteness and device checks, and memory
accounting. This is a device/pipeline verification, not a model-quality
experiment: nothing here is evidence about reconstruction accuracy.

The single-step loop calls the existing ``training_objective`` directly
(it is the project's training loss); no alternative training path is
introduced. Results are machine-readable JSON with configuration and
environment metadata.

Usage:
    python -m galfold.smoke --device auto --out gpu_smoke.json
Exit codes: 0 passed, 1 failed, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

SMOKE_CONFIG: Dict[str, Any] = {
    "out_vox": 16,
    "decoder_coarse": 4,
    "latent": 8,
    "feat_dim": 16,
    "encoder_channels": [8, 16],
    "decoder_base": 4,
    "head_hidden": 32,
    "summary_n": 2,
    "seed": 0,
}
DATASET_KWARGS: Dict[str, Any] = {
    "n_systems": 6,
    "D": 16,
    "seed": 0,
    "noise_frac": 0.05,
}


def _resolve_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested but torch.cuda.is_available() is False"
        )
    return device


def run_functional_smoke(
    device: str = "auto", seed: int = 0, require_cuda: bool = False
) -> Dict[str, Any]:
    """Run the functional smoke test; always returns a result dict."""
    started = time.time()
    result: Dict[str, Any] = {
        "test": "galfold_functional_smoke",
        "requested_device": device,
        "require_cuda": require_cuda,
        "passed": False,
        "reasons": [],
        "smoke_config": dict(SMOKE_CONFIG),
        "dataset": dict(DATASET_KWARGS),
    }
    try:
        import torch

        from galfold.evaluation import prepare_tensors
        from galfold.models.multiview_cvae3d import (
            MultiviewCVAE3D,
            MultiviewConfig,
            training_objective,
        )
        from galfold.synthetic import build_dataset, split_ids

        result["environment"] = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda_build": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_count": __import__("os").cpu_count(),
        }

        dev = _resolve_device(device)
        result["device"] = str(dev)
        if require_cuda and dev.type != "cuda":
            result["reasons"].append("CUDA was required but not selected")
            return result

        torch.manual_seed(seed)
        cfg = MultiviewConfig.from_dict(SMOKE_CONFIG)
        model = MultiviewCVAE3D(cfg).to(dev)
        result["parameter_count"] = sum(p.numel() for p in model.parameters())
        wrong_device = [
            n for n, p in model.named_parameters() if p.device.type != dev.type
        ]
        if wrong_device:
            result["reasons"].append(
                f"parameters not on {dev.type}: {wrong_device[:5]}"
            )
            return result

        dataset = build_dataset(**DATASET_KWARGS)
        splits = split_ids(dataset["system_ids"], seed=1)
        tensors = prepare_tensors(
            dataset, {"smoke": splits["train"]}, dtype=torch.float32
        )
        batch = {k: v.to(dev) for k, v in tensors["smoke"].items()}

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)

        t0 = time.time()
        components, _ = training_objective(
            model,
            batch["images"],
            batch["view_mask"],
            batch["target_frac"],
            batch["target_summary"],
            batch["log_mass_true"],
            w_spatial=1.0,
            w_mass=1.0,
            beta_kl=0.01,
            w_proj=0.5,
            clean_views=batch["clean_views"],
        )
        total = components["total"]
        if not torch.isfinite(total):
            result["reasons"].append("objective total is not finite")
            return result
        for key, value in components.items():
            if not torch.isfinite(value):
                result["reasons"].append(f"component {key} is not finite")
                return result

        total.backward()
        grad_nonfinite = [
            n for n, p in model.named_parameters()
            if p.grad is None or not torch.isfinite(p.grad).all()
        ]
        if grad_nonfinite:
            result["reasons"].append(
                f"non-finite or missing gradients: {grad_nonfinite[:5]}"
            )
            return result

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.step()
        after_bad = [
            n for n, p in model.named_parameters()
            if not torch.isfinite(p).all() or p.device.type != dev.type
        ]
        if after_bad:
            result["reasons"].append(
                f"parameters non-finite or misplaced after step: {after_bad[:5]}"
            )
            return result
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.time() - t0

        result["loss_components"] = {
            k: float(v.detach()) for k, v in components.items()
        }
        result["optimizer"] = "Adam(lr=1e-3), one update"
        result["step_wall_time_s"] = round(elapsed, 4)

        if dev.type == "cuda":
            result["gpu"] = {
                "name": torch.cuda.get_device_name(dev),
                "capability": list(torch.cuda.get_device_capability(dev)),
                "total_memory_gib": round(
                    torch.cuda.get_device_properties(dev).total_memory
                    / (1024 ** 3), 2
                ),
                "peak_allocated_mib": round(
                    torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 2
                ),
                "peak_reserved_mib": round(
                    torch.cuda.max_memory_reserved(dev) / (1024 ** 2), 2
                ),
            }
        else:
            result["gpu"] = None
            if require_cuda:
                result["reasons"].append("CUDA required but ran on CPU")
                return result

        result["passed"] = True
        return result
    except Exception as exc:  # noqa: BLE001 - smoke must capture everything
        result["reasons"].append(f"{type(exc).__name__}: {exc}")
        return result
    finally:
        result["wall_time_s"] = round(time.time() - started, 3)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto",
                        choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--require-cuda", action="store_true",
                        help="Fail instead of falling back when CUDA is absent")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the JSON result to this path")
    args = parser.parse_args(argv)

    result = run_functional_smoke(
        device=args.device, seed=args.seed, require_cuda=args.require_cuda
    )
    text = json.dumps(result, indent=2, default=str)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
