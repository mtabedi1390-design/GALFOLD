"""Evaluation for GALFOLD-R1, per refinement iteration.

The question R1 has to answer is whether the *3D reconstruction* improves,
not whether its projections fit better. A projection residual can always be
driven down by moving mass along the line of sight, which is precisely the
degeneracy R1 is meant to test rather than exploit. Every record here
therefore reports 3D quantities (TV, radial consistency) beside the
projection quantities, and the projection term is reported against the
**clean intrinsic projections** so it stays comparable with M1.6's
``evaluate_systems``.

Deployable inference only: the prior path, no target summary.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import Tensor

from galfold.evaluation import tv_distance
from galfold.models.iprr import IPRRModel
from galfold.refine import MultiViewOperator

__all__ = [
    "radial_cumulative_profile",
    "enclosed_mass_l1",
    "half_mass_radius",
    "evaluate_r1",
]


def _cell_radii(out_vox: int, length: float = 10.0) -> Tensor:
    cell = length / out_vox
    centers = (torch.arange(out_vox, dtype=torch.float64) + 0.5) * cell - 0.5 * length
    xx, yy, zz = torch.meshgrid(centers, centers, centers, indexing="ij")
    return torch.sqrt(xx ** 2 + yy ** 2 + zz ** 2)


def radial_cumulative_profile(
    volume: Tensor, out_vox: Optional[int] = None, n_bins: Optional[int] = None,
    length: float = 10.0,
) -> Tensor:
    """Cumulative enclosed-mass fraction as a function of radius.

    ``volume`` is ``(B, D, D, D)`` mass (any unit) or ``(D, D, D)``. Returns
    ``(B, n_bins)`` increasing profiles; the last bin is the total mass, so
    comparing profiles compares where the mass sits, independently of scale.
    """
    if volume.dim() == 3:
        volume = volume.unsqueeze(0)
    if volume.dim() != 4:
        raise ValueError(f"volume must be (B, D, D, D), got {tuple(volume.shape)}")
    d = volume.shape[-1]
    if out_vox is not None and d != out_vox:
        raise ValueError(f"volume side {d} != out_vox {out_vox}")
    if n_bins is None:
        n_bins = d
    radii = _cell_radii(d, length=length).to(volume.dtype).reshape(1, -1)
    masses = volume.reshape(volume.shape[0], -1).clamp_min(0.0)
    max_r = float(radii.max())
    edges = torch.linspace(0.0, max_r * 1.0001, n_bins + 1, dtype=volume.dtype)
    bins = torch.bucketize(radii.expand(masses.shape[0], -1), edges) - 1
    bins = bins.clamp(0, n_bins - 1)  # (B, V)
    per_bin = torch.zeros(
        masses.shape[0], n_bins, dtype=volume.dtype, device=volume.device
    )
    per_bin.scatter_add_(1, bins, masses)
    cumulative = torch.cumsum(per_bin, dim=1)
    total = cumulative[:, -1:].clamp_min(1e-30)
    return cumulative / total


def enclosed_mass_l1(pred_volume: Tensor, true_volume: Tensor) -> Tensor:
    """Mean absolute difference between normalised enclosed-mass profiles."""
    p = radial_cumulative_profile(pred_volume)
    t = radial_cumulative_profile(true_volume)
    return (p - t).abs().mean(dim=1)


def half_mass_radius(volume: Tensor, n_bins: int = 64) -> Tensor:
    """Radius enclosing half the mass, in the same length units as the grid."""
    if volume.dim() == 3:
        volume = volume.unsqueeze(0)
    d = volume.shape[-1]
    n_bins = min(n_bins, 2 * d)
    profile = radial_cumulative_profile(volume, n_bins=n_bins)
    radii = torch.linspace(0.0, float(_cell_radii(d).max()), n_bins + 1,
                           dtype=volume.dtype)[1:]
    idx = torch.searchsorted(profile, torch.full_like(profile[:, :1], 0.5))
    idx = idx.clamp(1, n_bins - 1)
    lo = radii[idx - 1]
    hi = radii[idx]
    span = (profile.gather(1, idx) - profile.gather(1, idx - 1)).clamp_min(1e-12)
    frac = (0.5 - profile.gather(1, idx - 1)) / span
    return lo + frac * (hi - lo)


def _family_means(values: Sequence[float], families: Sequence[str]) -> Dict[str, float]:
    grouped: Dict[str, List[float]] = {}
    for value, family in zip(values, families):
        grouped.setdefault(family, []).append(float(value))
    return {k: sum(v) / len(v) for k, v in sorted(grouped.items())}


def evaluate_r1(
    model: IPRRModel,
    tensors: Dict[str, Any],
    operator: MultiViewOperator,
    *,
    sigmas: Optional[Tensor] = None,
    view_mask: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
    families: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Per-iteration metrics for one split, prior-only (deployable) inference.

    ``generator=None`` uses the prior mean: a deterministic reconstruction,
    so a comparison between variants is not dominated by sampling noise.
    """
    device = next(model.refiner.parameters()).device
    images = tensors["images"].to(device)
    observed = tensors["observed"].to(device)
    mask = tensors["view_mask"].to(device) if view_mask is None else view_mask.to(device)
    target_frac = tensors["target_frac"].to(device)
    clean = tensors["clean_views"].to(device)
    log_mass_true = tensors["log_mass_true"].to(device)
    if sigmas is None:
        sigmas = tensors.get("sigmas")
    if sigmas is not None:
        sigmas = torch.as_tensor(sigmas, dtype=images.dtype).to(device)

    model.eval()
    with torch.no_grad():
        state = model.initial_state(images, mask, generator=generator)
        result = model.refine(
            state, observed, operator, sigmas, mask, keep_states=True
        )
        d = model.out_vox
        mass = result["mass"]
        true_volume = target_frac.view(-1, d, d, d) * torch.exp(log_mass_true).view(-1, 1, 1, 1)
        iterations: List[Dict[str, Any]] = []
        tv_initial: Optional[Tensor] = None
        for step, prob in enumerate(result["prob_history"]):
            volume = model.volumes(prob, mass)
            tv = tv_distance(prob, target_frac)
            if step == 0:
                tv_initial = tv
            clean_mse = []
            for k, axis in enumerate(operator.axes):
                from galfold.forward import project_volume

                predicted = project_volume(volume, axis=axis)
                num = ((predicted - clean[:, k]) ** 2).mean(dim=(-2, -1))
                den = (clean[:, k] ** 2).mean(dim=(-2, -1)) + 1e-12
                clean_mse.append(num / den)
            clean_mse_t = torch.stack(clean_mse, dim=1)
            present = mask.reshape(mask.shape[0], -1)
            per_system_clean = (clean_mse_t * present).sum(dim=1) / present.sum(dim=1)
            radii_err = (
                half_mass_radius(volume) - half_mass_radius(true_volume)
            ).abs() / half_mass_radius(true_volume).clamp_min(1e-12)
            records = {
                "iteration": step,
                "tv_mean": float(tv.mean()),
                "projection_mse_clean_mean": float(per_system_clean.mean()),
                "observation_loss": float(
                    operator.observation_loss(volume, observed, sigmas, view_mask=mask)
                ),
                "enclosed_mass_l1_mean": float(
                    enclosed_mass_l1(volume, true_volume).mean()
                ),
                "half_mass_radius_rel_err_mean": float(radii_err.mean()),
            }
            if families is not None:
                records["tv_by_family"] = _family_means(tv.tolist(), list(families))
                records["projection_by_family"] = _family_means(
                    per_system_clean.tolist(), list(families)
                )
            iterations.append(records)
        mass_rel_err = (
            (mass - torch.exp(log_mass_true)).abs() / torch.exp(log_mass_true)
        )
        return {
            "mode": "prior_only",
            "uses_target_summary": False,
            "deterministic": generator is None,
            "n_systems": int(images.shape[0]),
            "iterations": iterations,
            "final": iterations[-1],
            "initial": iterations[0],
            "delta_tv": iterations[-1]["tv_mean"] - iterations[0]["tv_mean"],
            "mass_rel_err_mean": float(mass_rel_err.mean()),
            "mass_rel_err_per_system": [float(x) for x in mass_rel_err],
            "mass_note": (
                "total mass comes from the frozen initialiser and is identical "
                "across iterations; R1 refines spatial distribution only"
            ),
            # Final iteration, and iteration 0 (the baseline reconstruction):
            # the experiment compares them per system.
            "tv_per_system": [float(x) for x in tv],
            "tv_per_system_initial": [float(x) for x in tv_initial],
            "refiner_records": result["records"],
            "refiner_update_mass_fraction": [
                float(x.mean()) for x in result["update_history"][1:]
            ],
        }
