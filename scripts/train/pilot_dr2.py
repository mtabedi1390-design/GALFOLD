"""Bounded first real-data GCBP-U pilot on DR2 + TNG50 PartType4.

Scope, stated before any number is produced
-------------------------------------------
* Inputs are DR2 SKIRT *intensity* maps (MJy/sr), log-scaled and self-normalised.
  They are never described as, or converted into, mass surface density.
* Targets are TNG50-1 snapshot-99 PartType4 stellar masses, voxelised into a
  32^3 grid centred on the stellar centroid.
* ``gcbp_objective`` is called with ``observed_mass_images=None``: the projection
  term is *not* trained against intensity, because that would silently equate
  intensity with mass. Projection consistency is instead *measured* after
  training as a rank/linear correlation between the model's projected mass and
  the observed intensity under the reconstructed camera, and reported as a
  correlation under an assumption, never as a calibrated residual.
* Splits are the galaxy-level splits from the cohort manifest. A galaxy appears
  in exactly one split; no view is ever treated as an independent system.
* This is a single-seed pilot on a handful of galaxies. No population claim is
  supportable from it, and none is made.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from galfold.dr2 import build_example  # noqa: E402
from galfold.gcbpu import (  # noqa: E402
    CameraView,
    GCBPUConfig,
    GCBPUModel,
    gcbp_objective,
    project_mass,
    shape_loss,
)


def load_examples(manifest: Dict, cohort_dir: Path, image_size: int, n_vox: int) -> Dict[str, Dict]:
    examples: Dict[str, Dict] = {}
    for sid in manifest["acquired"]["subhalo_ids"]:
        key = str(sid)
        galaxy = manifest["galaxies"][key]
        atlas = cohort_dir / key / Path(galaxy["products"]["atlas"]["path"]).name
        cutout = cohort_dir / key / Path(galaxy["products"]["cutout"]["path"]).name
        try:
            example = build_example(atlas, cutout, image_size=image_size, n_vox=n_vox,
                                    box_radius_factor=5.0)
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            print(f"skip {sid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        example["total_mass"] = float(galaxy["verification"]["cutout"]["mass_sum_code"])
        examples[key] = example
    return examples


def to_tensors(example: Dict, views: List[str]) -> Dict[str, torch.Tensor]:
    images = torch.tensor(
        np.stack([example["images"][view] for view in views], axis=0)[None, :, None, :, :],
        dtype=torch.float32,
    )
    volume = torch.tensor(example["volume"], dtype=torch.float64)
    prob = volume / volume.sum()
    cameras = [
        CameraView(
            rotation=tuple(tuple(float(x) for x in row) for row in example["rotation"][view]),
            fov=1.0,
            image_size=example["images"][view].shape[0],
        )
        for view in views
    ]
    n = example["volume"].shape[0]
    return {
        "images": images,
        # The model emits prob as (B, 1, D, D, D); shape_loss requires equal shapes.
        "target_prob": prob.to(torch.float32).reshape(1, 1, n, n, n),
        "target_log_mass": torch.tensor([math.log10(example["total_mass"])], dtype=torch.float32),
        "cameras": cameras,
        "volume": volume,
    }


def evaluate(model, examples, views, split_ids, split_name, baseline_log_mass=None) -> Dict[str, float]:
    if not split_ids:
        return {"n_systems": 0}
    model.eval()
    mass_errors, projection_r, projection_r_control, shape_tv = [], [], [], []
    baseline_errors = []
    with torch.no_grad():
        for sid in split_ids:
            batch = to_tensors(examples[sid], views)
            outputs = model(batch["images"], batch["cameras"])
            pred_mass = 10.0 ** float(outputs["log_mass"][0])
            true_mass = float(10.0 ** batch["target_log_mass"][0])
            mass_errors.append(abs(math.log10(pred_mass / true_mass)))
            shape_tv.append(float(shape_loss(outputs["prob"], batch["target_prob"])))
            prob_volume = outputs["prob"].double()  # (1, 1, D, D, D), as project_mass requires
            correlations = []
            for index, camera in enumerate(batch["cameras"]):
                projected = project_mass(prob_volume.double(), camera)["image"].cpu().numpy().ravel()
                observed = batch["images"][0, index, 0].cpu().numpy().ravel()
                if projected.std() > 0 and observed.std() > 0:
                    correlations.append(float(np.corrcoef(projected, observed)[0, 1]))
            if correlations:
                projection_r.append(float(np.mean(correlations)))
            # Shuffled-image control: the same projected mass against a rolled
            # image. If the real correlation is not clearly above this control,
            # it is only picking up the shared central concentration.
            control = []
            for index, camera in enumerate(batch["cameras"]):
                projected = project_mass(prob_volume, camera)["image"].cpu().numpy().ravel()
                observed = np.roll(batch["images"][0, index, 0].cpu().numpy().ravel(),
                                   projected.size // 3)
                if projected.std() > 0 and observed.std() > 0:
                    control.append(float(np.corrcoef(projected, observed)[0, 1]))
            if control:
                projection_r_control.append(float(np.mean(control)))
            if baseline_log_mass is not None:
                baseline_errors.append(abs(float(batch["target_log_mass"][0]) - baseline_log_mass))
    return {
        "n_systems": len(split_ids),
        "median_abs_log10_mass_error": float(np.median(mass_errors)),
        "mean_abs_log10_mass_error": float(np.mean(mass_errors)),
        "mass_error_dex_per_system": {sid: err for sid, err in zip(split_ids, mass_errors)},
        "mean_shape_tv": float(np.mean(shape_tv)),
        "mean_projection_correlation": float(np.mean(projection_r)) if projection_r else None,
        "mean_projection_correlation_shuffled_control": (
            float(np.mean(projection_r_control)) if projection_r_control else None
        ),
        "median_abs_log10_mass_error_constant_baseline": (
            float(np.median(baseline_errors)) if baseline_errors else None
        ),
        "split": split_name,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Bounded real-data GCBP-U pilot")
    parser.add_argument("--cohort", type=Path, default=Path("cohort"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--vox", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(False)

    manifest = json.loads((args.cohort / "cohort_manifest.json").read_text())
    if manifest.get("status") or not manifest.get("acquired"):
        print(f"cohort manifest is not usable: {manifest.get('status')}", file=sys.stderr)
        return 3
    splits = manifest["splits"]
    examples = load_examples(manifest, args.cohort, args.image_size, args.vox)
    if not examples:
        print("no example could be built", file=sys.stderr)
        return 3

    views = ["FO", "EO"]
    # Manifest splits are integers; example keys are strings. Normalise once.
    usable = [str(sid) for sid in splits["train"] if str(sid) in examples]
    val = [str(sid) for sid in splits["validation"] if str(sid) in examples]
    test = [str(sid) for sid in splits["test"] if str(sid) in examples]
    if not usable:
        print("no trainable galaxy after ingestion", file=sys.stderr)
        return 3

    config = GCBPUConfig(out_vox=args.vox, image_size=args.image_size, lambda_mass=1.0, lambda_proj=0.5)
    model = GCBPUModel(config)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)

    started = time.time()
    history = []
    model.train()
    for step in range(1, args.steps + 1):
        sid = usable[(step - 1) % len(usable)]
        batch = to_tensors(examples[sid], views)
        outputs = model(batch["images"], batch["cameras"])
        # observed_mass_images is deliberately None: DR2 gives intensity, not mass.
        losses = gcbp_objective(
            outputs,
            target_prob=batch["target_prob"],
            target_log_mass=batch["target_log_mass"],
            observed_mass_images=None,
            cameras=batch["cameras"],
            config=config,
        )
        optimiser.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step % 50 == 0 or step == 1:
            record = {"step": step, "total": float(losses["total"]), "shape": float(losses["shape"]),
                      "mass": float(losses["mass"]), "system": int(sid)}
            history.append(record)
            print(f"step {step:4d} total {record['total']:.4f} shape {record['shape']:.4f} "
                  f"mass {record['mass']:.4f} system {sid}")

    baseline_log_mass = float(
        np.mean([math.log10(examples[sid]["total_mass"]) for sid in usable])
    )

    results = {
        "schema": "galfold.pilot_dr2_results/v1",
        "config": config.to_dict(),
        "training": {
            "steps": args.steps,
            "learning_rate": args.lr,
            "seed": args.seed,
            "optimiser": "Adam",
            "seconds": round(time.time() - started, 2),
            "projection_term_active": False,
            "projection_term_note": (
                "observed_mass_images=None: DR2 products are intensity (MJy/sr), and "
                "training the mass-projection term against intensity would equate the two"
            ),
            "history": history,
        },
        "splits": {"train": usable, "validation": val, "test": test, "policy": "galaxy-level"},
        "ingestion": {
            sid: {
                "n_particles": examples[sid]["n_particles"],
                "mass_in_box_fraction": examples[sid]["mass_in_box_fraction"],
                "box_side_code": examples[sid]["box_side"],
                "r90_code": examples[sid]["r90"],
                "bands": examples[sid]["bands"],
                "views": list(examples[sid]["images"]),
            }
            for sid in examples
        },
        "camera_assumption": (
            "FITS headers carry no WCS or camera matrix. FO looks along the total stellar "
            "angular-momentum direction from PartType4 masses/coordinates/velocities; EO looks "
            "along the in-plane principal axis. Projection consistency is therefore a "
            "correlation under an assumption, not a calibrated residual."
        ),
        "evaluation": {
            "train": evaluate(model, examples, views, usable, "train", baseline_log_mass),
            "validation": evaluate(model, examples, views, val, "validation", baseline_log_mass),
            "test": evaluate(model, examples, views, test, "test", baseline_log_mass),
        },
        "science_gate": {},
        "limits": (
            f"Single-seed pilot on {len(examples)} galaxies. Not a population result; no "
            "generalisation claim is made. Intensities are inputs, never masses."
        ),
    }

    # A mass-recovery claim is only meaningful if the model beats predicting the
    # training mean. Record that comparison instead of leaving it to the reader.
    gate = {"baseline_log10_mass_train_mean": baseline_log_mass}
    for split in ("train", "validation", "test"):
        metrics = results["evaluation"][split]
        if not metrics.get("n_systems") or metrics.get("median_abs_log10_mass_error_constant_baseline") is None:
            continue
        gate[f"{split}_model_beats_constant_baseline"] = bool(
            metrics["median_abs_log10_mass_error"] < metrics["median_abs_log10_mass_error_constant_baseline"]
        )
    gate["mass_recovery_demonstrated"] = bool(
        gate.get("validation_model_beats_constant_baseline")
        and gate.get("test_model_beats_constant_baseline")
    )
    gate["projection_correlation_above_shuffled_control"] = None
    val_metrics = results["evaluation"].get("validation") or {}
    if val_metrics.get("mean_projection_correlation") is not None and val_metrics.get(
        "mean_projection_correlation_shuffled_control"
    ) is not None:
        gate["projection_correlation_above_shuffled_control"] = bool(
            val_metrics["mean_projection_correlation"]
            > val_metrics["mean_projection_correlation_shuffled_control"] + 0.05
        )
    results["science_gate"] = gate

    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "gcbpu_pilot.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config.to_dict(),
            "splits": results["splits"],
            "seed": args.seed,
            "steps": args.steps,
        },
        checkpoint,
    )
    (args.out / "pilot_results.json").write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"checkpoint: {checkpoint}")
    for split in ("train", "validation", "test"):
        metrics = results["evaluation"][split]
        if metrics["n_systems"]:
            print(f"{split}: n={metrics['n_systems']} median_mass_err="
                  f"{metrics['median_abs_log10_mass_error']:.3f} dex shape_tv={metrics['mean_shape_tv']:.4f} "
                  f"proj_r={metrics['mean_projection_correlation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
