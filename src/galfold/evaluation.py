"""Evaluation with mandatory separation of inference modes.

Two evaluation modes exist and must never be conflated (docs/M1_6_MODEL_AUDIT.md,
Q3; the standing rule that posterior-based results are never reported as
image-only performance):

- ``prior_only``: images -> features -> z ~ p(z|images) -> decode. The
  deployable path. Uses no target information whatsoever.
- ``posterior_assisted``: additionally consumes a target-derived coarse
  summary (q(z|images, summary)). A training-time diagnostic only; its
  outputs are labelled ``uses_target_summary=True``.

Metrics follow docs/science/METRICS.md where applicable: distributional TV
between predicted and true normalised mass, total-mass relative error,
projection consistency against clean intrinsic projections, and sample
spread (descriptive only — no calibration claim without a calibration
experiment, verification gate 6).

All functions require torch; import this module only in torch environments.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

try:
    import torch
    from torch import Tensor
except ImportError as exc:  # pragma: no cover - exercised without torch
    raise ImportError(
        "galfold.evaluation requires torch; install with "
        "`pip install galfold[torch]`"
    ) from exc

from galfold.forward import project_volume, projection_relative_mse
from galfold.models.multiview_cvae3d import MultiviewCVAE3D
from galfold.synthetic import input_features, target_summary

__all__ = [
    "prepare_tensors",
    "tv_distance",
    "evaluate_systems",
    "mean_predictor_baseline",
    "evaluate_null_space",
]


# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------
def prepare_tensors(
    dataset: Dict[str, np.ndarray],
    splits: Dict[str, np.ndarray],
    i0: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Dict[str, "Tensor"]]:
    """Convert a synthetic dataset to torch tensors, split-indexed.

    Features use the fixed-scale ``log1p(I/i0)`` transform (absolute signal
    scale preserved). The posterior summary is computed here but stored
    under its own key so it can never silently enter a prior path.
    """
    images = input_features(dataset["images"], i0=i0)  # (N,K,D,D)
    tensors: Dict[str, Dict[str, Tensor]] = {}
    for name, ids in splits.items():
        ids = np.asarray(ids, dtype=np.int64)
        frac = dataset["frac"][ids]
        tensors[name] = {
            "images": torch.as_tensor(
                images[ids][:, :, None, :, :], dtype=dtype
            ),  # (n,K,1,D,D)
            "view_mask": torch.ones(len(ids), images.shape[1], dtype=dtype),
            "target_frac": torch.as_tensor(frac, dtype=dtype),
            "target_summary": torch.as_tensor(
                target_summary(frac, n=2), dtype=dtype
            ),
            "log_mass_true": torch.as_tensor(
                dataset["log_mass"][ids], dtype=dtype
            ),
            "clean_views": torch.as_tensor(
                dataset["clean_views"][ids], dtype=dtype
            ),
            "system_ids": torch.as_tensor(ids, dtype=torch.int64),
        }
    return tensors


def tv_distance(pred_frac: "Tensor", true_frac: "Tensor") -> "Tensor":
    """Total variation between normalised volume distributions.

    Both inputs are flat (B, V) probability vectors; returns per-sample TV
    (B,). TV = 0.5 * sum_v |p - q|.
    """
    return 0.5 * (pred_frac - true_frac).abs().sum(dim=-1)


# --------------------------------------------------------------------------
# core evaluation
# --------------------------------------------------------------------------
def evaluate_systems(
    model: MultiviewCVAE3D,
    tensors: Dict[str, "Tensor"],
    mode: str = "prior_only",
    n_samples: int = 8,
    seed: int = 1234,
    system_ids: Optional[Sequence[int]] = None,
) -> Dict:
    """Evaluate on a prepared split. ``mode`` is part of the returned record.

    Returns a dict with ``mode``, ``uses_target_summary``, ``n_systems``,
    and ``metrics``: ``tv``, ``mass_rel_err``, ``projection_mse``,
    ``sample_diversity_tv``, ``voxel_sample_std``.
    """
    if mode not in ("prior_only", "posterior_assisted"):
        raise ValueError(f"unknown mode {mode!r}")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    model.eval()
    device = next(model.parameters()).device
    ids = (np.arange(len(tensors["target_frac"])) if system_ids is None
           else np.asarray(system_ids, dtype=np.int64))
    idx = torch.as_tensor(ids, dtype=torch.int64, device=device)

    images = tensors["images"].index_select(0, idx).to(device)
    mask = tensors["view_mask"].index_select(0, idx).to(device)
    frac = tensors["target_frac"].index_select(0, idx).to(device)
    summary = tensors["target_summary"].index_select(0, idx).to(device)
    log_mass_true = tensors["log_mass_true"].index_select(0, idx).to(device)
    clean = tensors["clean_views"].index_select(0, idx).to(device)

    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        phi = model.encode_views(images, mask)
        if mode == "prior_only":
            _, prob, log_mass = model.sample_prior(
                phi, n_samples=n_samples, generator=gen
            )  # (S,B,V)
            uses_summary = False
        else:
            _, prob_s, log_mass_s = model.posterior_sample(
                phi, summary, generator=gen
            )
            # repeat across samples for a comparable metric shape; only one
            # posterior draw is taken (the summary already pins the mode).
            prob = prob_s.unsqueeze(0).repeat(n_samples, 1, 1)
            log_mass = log_mass_s.unsqueeze(0).repeat(n_samples, 1, 1)
            uses_summary = True

        s, b, v = prob.shape
        d = model.config.out_vox
        # projection consistency in MASS units: predicted total mass times
        # normalised shape, vs clean intrinsic projections of the target
        mass_pred = torch.exp(log_mass.reshape(s, b))
        vol = (prob * mass_pred.reshape(s, b, 1)).reshape(s * b, d, d, d)
        tv_per = tv_distance(prob.view(s * b, v),
                             frac.unsqueeze(0).repeat(s, 1, 1).reshape(s * b, v))
        tv_per = tv_per.view(s, b)
        mass_true = torch.exp(log_mass_true)
        mass_err = ((mass_pred - mass_true.unsqueeze(0)).abs()
                    / mass_true.unsqueeze(0))
        proj_res = []
        for axis_i, axis in enumerate(("x", "y", "z")):
            pred_proj = project_volume(vol, axis=axis).view(s, b, d, d)
            tgt = clean[:, axis_i].unsqueeze(0)
            proj_res.append(projection_relative_mse(
                pred_proj.reshape(-1, d, d), tgt.expand(s, -1, -1, -1
                ).reshape(-1, d, d)
            ))
        proj_mse = torch.stack(proj_res).mean()
        if s > 1:
            pair_tv = []
            for i in range(s):
                for j in range(i + 1, s):
                    pair_tv.append(tv_distance(prob[i], prob[j]))
            diversity = torch.stack(pair_tv).mean()
        else:
            diversity = torch.zeros((), device=device)
        voxel_std = prob.std(dim=0, unbiased=False).mean()

    metrics = {
        "tv": float(tv_per.mean()),
        "tv_per_system": [float(x) for x in tv_per.mean(dim=0)],
        "mass_rel_err": float(mass_err.mean()),
        "projection_mse": float(proj_mse),
        "sample_diversity_tv": float(diversity),
        "voxel_sample_std": float(voxel_std),
    }
    return {
        "mode": mode,
        "uses_target_summary": uses_summary,
        "n_systems": int(b),
        "n_samples": int(s),
        "metrics": metrics,
    }


def mean_predictor_baseline(
    train_tensors: Dict[str, "Tensor"],
    eval_tensors: Dict[str, "Tensor"],
) -> Dict:
    """Trivial baseline: predict the train-set mean volume and mean log-mass.

    Required by docs/science/METRICS.md (compare against trivial
    mean/template predictors). Uses no images at all.
    """
    mean_frac = train_tensors["target_frac"].mean(dim=0, keepdim=True)
    mean_log_mass = train_tensors["log_mass_true"].mean()
    frac = eval_tensors["target_frac"]
    log_mass_true = eval_tensors["log_mass_true"]
    clean = eval_tensors["clean_views"]
    with torch.no_grad():
        tv = tv_distance(mean_frac.expand_as(frac), frac).mean()
        mass_err = (torch.exp(mean_log_mass) - torch.exp(log_mass_true)).abs() \
            / torch.exp(log_mass_true)
        d = int(round(frac.shape[-1] ** (1.0 / 3.0)))
        vol = (mean_frac.expand_as(frac) * torch.exp(mean_log_mass)
               ).view(-1, d, d, d)
        proj_res = []
        for axis_i, axis in enumerate(("x", "y", "z")):
            pred_proj = project_volume(vol, axis=axis)
            proj_res.append(projection_relative_mse(
                pred_proj, clean[:, axis_i]
            ))
    return {
        "mode": "mean_predictor",
        "uses_target_summary": False,
        "n_systems": int(frac.shape[0]),
        "metrics": {
            "tv": float(tv),
            "mass_rel_err": float(mass_err.mean()),
            "projection_mse": float(torch.stack(proj_res).mean()),
            "sample_diversity_tv": 0.0,
            "voxel_sample_std": 0.0,
        },
    }


# --------------------------------------------------------------------------
# non-identifiability (null-space) demonstration
# --------------------------------------------------------------------------
def evaluate_null_space(
    model: MultiviewCVAE3D,
    tensors: Dict[str, "Tensor"],
    axis: str = "z",
    seed: int = 77,
    max_systems: int = 8,
) -> Dict:
    """Exact projection-null-space test (audit Q8 / verification gate 3).

    For each system, permute the target volume's slices along ``axis``.
    The line-of-sight integral along that axis is mathematically invariant
    (asserted to float tolerance), yet the 3D target changes by
    ``tv_perm``. Any image-only predictor therefore has worst-case error at
    least ``tv_perm / 2`` on this pair (triangle inequality). The record
    reports the model's actual prior-only errors on both members beside
    that floor — an empirical bound on irreducible ambiguity, NOT a model
    failure and NOT a calibration claim.
    """
    axis_i = {"x": 0, "y": 1, "z": 2}[axis]
    model.eval()
    device = next(model.parameters()).device
    n = min(len(tensors["target_frac"]), max_systems)
    rng = np.random.default_rng(seed)
    records = []
    with torch.no_grad():
        for i in range(n):
            frac1 = tensors["target_frac"][i]
            d = model.config.out_vox
            # Invariance of the projection under slice permutation is exact
            # in real arithmetic; measured in float64 so float32 summation
            # order rounding does not masquerade as a physical residual.
            vol1 = frac1.view(d, d, d).cpu().numpy().astype(np.float64)
            perm = rng.permutation(d)
            vol2 = vol1.take(perm, axis=axis_i)
            proj1 = vol1.sum(axis=axis_i)
            proj2 = vol2.sum(axis=axis_i)
            max_proj_diff = float(np.abs(proj1 - proj2).max())
            frac2 = torch.as_tensor(vol2.reshape(-1), dtype=frac1.dtype)

            images = tensors["images"][i:i + 1].to(device)
            mask = tensors["view_mask"][i:i + 1].to(device)
            gen = torch.Generator().manual_seed(seed + i)
            phi = model.encode_views(images, mask)
            _, prob, _ = model.sample_prior(phi, n_samples=4, generator=gen)
            pred = prob.mean(dim=0).cpu()  # (1, V) mean predictor over draws

            tv_floor = float(tv_distance(
                frac1.unsqueeze(0), frac2.unsqueeze(0)
            ).item()) / 2.0
            err1 = float(tv_distance(pred, frac1.unsqueeze(0)).item())
            err2 = float(tv_distance(pred, frac2.unsqueeze(0)).item())
            records.append({
                "system_index": i,
                "projection_max_abs_diff": max_proj_diff,
                "tv_between_pair_members": tv_floor * 2.0,
                "irreducible_error_floor": tv_floor,
                "model_tv_on_member1": err1,
                "model_tv_on_member2": err2,
                "model_max_tv": max(err1, err2),
            })
    return {
        "axis": axis,
        "n_systems": n,
        "note": ("permuting slices along the LOS leaves the projection "
                 "exactly invariant; floor = TV(pair)/2 is a lower bound "
                 "on worst-case error for ANY image-only predictor"),
        "records": records,
        "max_projection_invariance_error": max(
            r["projection_max_abs_diff"] for r in records
        ),
        "mean_irreducible_floor": float(np.mean(
            [r["irreducible_error_floor"] for r in records]
        )),
        "mean_model_max_tv": float(np.mean(
            [r["model_max_tv"] for r in records]
        )),
    }
