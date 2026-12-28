"""GeoLift-HVAE-PR evaluation metrics (mode-labelled, per-galaxy).

Metrics (all on the mass modality; intrinsic mass never compared with
optical intensity):

- ``tv``: total-variation distance between normalized predicted and
  target 3D fields (0 = identical, 1 = disjoint);
- ``mass_rel_err``: |sum(pred) - sum(target)| / sum(target);
- ``view_rel_mse``: relative MSE of projected maps per view (mean over
  views);
- ``profile_mae``: mean absolute error of normalized 3D radial mass
  profiles (16 log-spaced bins);
- ``coverage_2sigma``: fraction of cells where |pred - target| falls
  within the predicted 2-sigma uncertainty interval (calibration probe);
- ``conservation_err``: max hierarchy conservation error (should be ~0).

Outputs a per-galaxy table plus aggregate means; results are labelled
with the execution mode and evidence class by the caller.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch


def tv_distance(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.clamp(min=0); t = target.clamp(min=0)
    p = p / (p.sum() + 1e-12); t = t / (t.sum() + 1e-12)
    return float(0.5 * (p - t).abs().sum())


def mass_rel_err(pred: torch.Tensor, target: torch.Tensor) -> float:
    ps, ts = pred.sum(), target.sum()
    return float((ps - ts).abs() / (ts + 1e-30))


def view_rel_mse(pred_maps: torch.Tensor, obs_maps: torch.Tensor) -> float:
    num = (pred_maps - obs_maps).pow(2).mean(dim=(-2, -1))
    den = obs_maps.pow(2).mean(dim=(-2, -1)) + 1e-30
    return float((num / den).mean())


def radial_profile(vol: torch.Tensor, bins: int = 16,
                   half_extent: float = 16.13) -> torch.Tensor:
    G = vol.shape[-1]
    lin = torch.linspace(-half_extent + half_extent / G, half_extent - half_extent / G, G)
    z, y, x = torch.meshgrid(lin, lin, lin, indexing="ij")
    r = torch.sqrt(x ** 2 + y ** 2 + z ** 2)
    edges = torch.linspace(0, half_extent * np.sqrt(3), bins + 1)
    prof = torch.zeros(bins)
    v = vol.clamp(min=0)
    w = v.sum()
    for b in range(bins):
        m = (r >= edges[b]) & (r < edges[b + 1])
        prof[b] = v[m].sum() / (w + 1e-12)
    return prof


def profile_mae(pred_vol: torch.Tensor, tgt_vol: torch.Tensor, bins: int = 16,
                half_extent: float = 16.13) -> float:
    return float((radial_profile(pred_vol, bins, half_extent) -
                   radial_profile(tgt_vol, bins, half_extent)).abs().mean())


def coverage_2sigma(pred_frac: torch.Tensor, tgt_frac: torch.Tensor,
                     logvar: torch.Tensor) -> float:
    """Fraction of cells within the predicted 2-sigma interval (probe)."""
    sigma = torch.exp(0.5 * logvar).clamp(min=1e-6)
    err = (pred_frac - tgt_frac).abs()
    return float((err <= 2 * sigma).float().mean())


def evaluate_galaxy(model_out: dict, batch: dict, cfg, half_extent: float = 16.13) -> Dict[str, float]:
    vol_pred = model_out["volume"].detach()
    vol_tgt = batch["volume"]
    pred_frac = vol_pred.clamp(min=0)
    pred_frac = pred_frac / (pred_frac.sum(dim=(-3, -2, -1), keepdim=True) + 1e-12)
    tgt_frac = vol_tgt.clamp(min=0)
    tgt_frac = tgt_frac / (tgt_frac.sum(dim=(-3, -2, -1), keepdim=True) + 1e-12)
    lv = model_out["field"]["logvar_density"].detach()
    n_cells = pred_frac.reshape(pred_frac.shape[0], -1).shape[1]
    if lv.shape[1] != n_cells:
        lv = torch.nn.functional.interpolate(
            lv.reshape(lv.shape[0], 1, -1), size=n_cells,
            mode="linear").reshape(lv.shape[0], -1)
    return {
        "tv": tv_distance(vol_pred, vol_tgt),
        "mass_rel_err": mass_rel_err(vol_pred, vol_tgt),
        "view_rel_mse": view_rel_mse(model_out["maps"].detach(),
                                      batch["views_mass"]),
        "profile_mae": profile_mae(vol_pred, vol_tgt, half_extent=half_extent),
        "coverage_2sigma": coverage_2sigma(
            pred_frac.reshape(pred_frac.shape[0], -1),
            tgt_frac.reshape(tgt_frac.shape[0], -1), lv),
        "conservation_err": float(model_out["conservation_error"]),
    }


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    agg = {f"mean_{k}": float(np.mean([r[k] for r in rows])) for k in keys}
    agg["n_galaxies"] = len(rows)
    return agg


def evaluate_dataset(model, loader, device: str = "cpu",
                     half_extent: float = 16.13, max_galaxies: int = 0) -> dict:
    model.eval()
    rows: List[dict] = []
    ids: List[int] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            out = model.infer_student(images, observed=batch["views_mass"].to(device))
            for b in range(images.shape[0]):
                sub = {k: (v[b:b + 1] if torch.is_tensor(v) and v.shape[0] == images.shape[0] else v)
                        for k, v in out.items()}
                sub_batch = {k: (v[b:b + 1] if torch.is_tensor(v) and v.shape[0] == images.shape[0] else v)
                              for k, v in batch.items()}
                rows.append(evaluate_galaxy(sub, sub_batch, None, half_extent))
                ids.append(int(batch["subhalo_id"][b]))
                if max_galaxies and len(rows) >= max_galaxies:
                    break
            if max_galaxies and len(rows) >= max_galaxies:
                break
    return {"per_galaxy": rows, "aggregate": aggregate(rows), "ids": ids}
