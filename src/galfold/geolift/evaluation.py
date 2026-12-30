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
    """Normalized radial mass profile.

    Accepts a single ``(G, G, G)`` volume or a batched ``(B, G, G, G)``
    tensor; returns ``(bins,)`` or ``(B, bins)`` respectively.
    """
    G = vol.shape[-1]
    lin = torch.linspace(-half_extent + half_extent / G, half_extent - half_extent / G, G)
    z, y, x = torch.meshgrid(lin, lin, lin, indexing="ij")
    r = torch.sqrt(x ** 2 + y ** 2 + z ** 2)
    edges = torch.linspace(0, half_extent * np.sqrt(3), bins + 1)
    single = vol.dim() == 3
    vols = vol.unsqueeze(0) if single else vol.reshape(-1, G, G, G)
    prof = torch.zeros(vols.shape[0], bins)
    for i in range(vols.shape[0]):
        v = vols[i].clamp(min=0)
        w = v.sum()
        for b in range(bins):
            m = (r >= edges[b]) & (r < edges[b + 1])
            prof[i, b] = v[m].sum() / (w + 1e-12)
    return prof[0] if single else prof


def profile_mae(pred_vol: torch.Tensor, tgt_vol: torch.Tensor, bins: int = 16,
                half_extent: float = 16.13) -> float:
    pp = radial_profile(pred_vol, bins, half_extent)
    pt = radial_profile(tgt_vol, bins, half_extent)
    return float((pp - pt).abs().mean())


def resize_volume(vol: torch.Tensor, out_grid: int) -> torch.Tensor:
    """Resize a (B or 1, G, G, G) mass volume to ``out_grid`` cells/axis
    mass-conservingly: "area" down-sampling (block means) scaled back by
    the cell-count ratio, or trilinear up-sampling renormalized to the
    input total. Input grids that already match are returned unchanged.
    """
    G = vol.shape[-1]
    if G == out_grid:
        return vol
    single = vol.dim() == 3
    v = vol.unsqueeze(0) if single else vol          # (B, G, G, G)
    v5 = v.unsqueeze(1)                              # (B, 1, G, G, G)
    if out_grid < G:
        out = torch.nn.functional.interpolate(
            v5, size=(out_grid,) * 3, mode="area") * (G / out_grid) ** 3
    else:
        out = torch.nn.functional.interpolate(
            v5, size=(out_grid,) * 3, mode="trilinear", align_corners=False)
        out = out * (v.sum(dim=(-3, -2, -1), keepdim=True) /
                     (out.squeeze(1).sum(dim=(-3, -2, -1), keepdim=True) + 1e-30))
    out = out.squeeze(1)                              # (B, g, g, g)
    return out[0] if single else out


def resize_maps(maps: torch.Tensor, out_hw: int) -> torch.Tensor:
    """Mass-conserving resize of (B or V, H, W) surface-mass maps (2-D)."""
    H = maps.shape[-2]
    if H == out_hw:
        return maps
    squeezed = maps.dim() == 2
    m = maps.unsqueeze(0) if squeezed else maps
    if out_hw < H:
        out = torch.nn.functional.interpolate(
            m, size=(out_hw, out_hw), mode="area") * (H / out_hw) ** 2
    else:
        out = torch.nn.functional.interpolate(
            m, size=(out_hw, out_hw), mode="bilinear", align_corners=False)
        out = out * (m.sum(dim=(-2, -1), keepdim=True) /
                     (out.sum(dim=(-2, -1), keepdim=True) + 1e-30))
    return out[0] if squeezed else out


def coverage_2sigma(pred_frac: torch.Tensor, tgt_frac: torch.Tensor,
                     logvar: torch.Tensor) -> float:
    """Fraction of cells within the predicted 2-sigma interval (probe)."""
    sigma = torch.exp(0.5 * logvar).clamp(min=1e-6)
    err = (pred_frac - tgt_frac).abs()
    return float((err <= 2 * sigma).float().mean())


def evaluate_galaxy(model_out: dict, batch: dict, cfg, half_extent: float = 16.13) -> Dict[str, float]:
    vol_pred = model_out["volume"].detach()
    # targets/observations may live on the dataset grid (e.g. 32^3); bring
    # them to the model's decode grid mass-conservingly before comparing
    vol_tgt = resize_volume(batch["volume"].detach(), vol_pred.shape[-1])
    views_obs = resize_maps(batch["views_mass"].detach(),
                             model_out["maps"].shape[-1])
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
        "view_rel_mse": view_rel_mse(model_out["maps"].detach(), views_obs),
        "profile_mae": profile_mae(vol_pred, vol_tgt, half_extent=half_extent),
        "coverage_2sigma": coverage_2sigma(
            pred_frac.reshape(pred_frac.shape[0], -1),
            tgt_frac.reshape(tgt_frac.shape[0], -1), lv),
        "conservation_err": float(model_out["conservation_error"]),
    }


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    agg = {f"mean_{k}": float(np.mean([r[k] for r in rows])) for k in keys}
    agg["n_galaxies"] = len(rows)
    return agg


# =============================================================================
# v2 additions: calibration, baselines, ablations, adaptive-field report
# =============================================================================
def calibration_report(pred_frac: torch.Tensor, tgt_frac: torch.Tensor, logvar: torch.Tensor,
                       n_bins: int = 10) -> dict:
    """Uncertainty calibration of the per-cell Gaussian (normalised densities).

    * ``coverage_{1,2,3}sigma``: empirical fraction of cells within k sigma
      (nominal 0.6827 / 0.9545 / 0.9973 under a Gaussian);
    * ``ece``: expected calibration error of the sigma-binned coverage curve
      (|empirical - nominal| mass-weighted over bins of predicted sigma);
    * ``sigma_ratio``: RMS(standardised residual); 1.0 = calibrated spread.
    """
    err = (pred_frac - tgt_frac).abs()
    sig = torch.exp(0.5 * logvar).clamp(min=1e-12)
    z = ((pred_frac - tgt_frac) / sig)
    out = {f"coverage_{k}sigma": float((err <= k * sig).float().mean()) for k in (1, 2, 3)}
    out["sigma_ratio"] = float(z.pow(2).mean().sqrt())
    # sigma-binned coverage at 1 sigma
    q = torch.quantile(sig.reshape(-1), torch.linspace(0, 1, n_bins + 1, device=sig.device))
    ece, wsum = 0.0, 0.0
    for b in range(n_bins):
        m = (sig >= q[b]) & (sig < q[b + 1] if b < n_bins - 1 else sig <= q[b + 1])
        if m.any():
            cov = float((err[m] <= sig[m]).float().mean())
            w = float(m.float().sum())
            ece += w * abs(cov - 0.6827); wsum += w
    out["ece"] = ece / max(wsum, 1.0)
    return out


def projection_average_baseline(views: torch.Tensor, grid: int) -> torch.Tensor:
    """Geometric baseline: distribute each view's surface mass uniformly along its LOS.

    For the npz axis views this is the exact inverse for slab-like distributions
    and the strongest geometry-only null model: voxel(i,j,k) = mean over
    views of views[v][pixel] / grid.
    """
    single = views.dim() == 3
    v = views.unsqueeze(0) if single else views                 # (B, V, H, W)
    B, V, H, W = v.shape
    if H != grid:
        v = resize_maps(v.reshape(B * V, H, W), grid).reshape(B, V, grid, grid)
    m0 = v[:, 0].reshape(B, 1, grid, grid).expand(B, grid, grid, grid)   # sum axis 0 -> (j, k)
    m1 = v[:, 1].reshape(B, grid, 1, grid).expand(B, grid, grid, grid)   # sum axis 1 -> (i, k)
    m2 = v[:, 2].reshape(B, grid, grid, 1).expand(B, grid, grid, grid)   # sum axis 2 -> (i, j)
    out = (m0 + m1 + m2) / (3.0 * grid)
    return out[0] if single else out


def mean_field_baseline(volumes: torch.Tensor, grid: int) -> torch.Tensor:
    """Population-mean normalised volume (training set) broadcast to the grid."""
    mean = volumes.mean(dim=0)
    mean = mean / mean.sum().clamp(min=1e-30)
    if mean.shape[-1] != grid:
        mean = resize_volume(mean, grid)
        mean = mean / mean.sum().clamp(min=1e-30)
    return mean


def evaluate_baselines(batch: dict, grid: int, train_volumes: Optional[torch.Tensor] = None) -> dict:
    rows = {}
    vol = batch["volume"]
    tgt = resize_volume(vol, grid).clamp(min=0)
    pa = projection_average_baseline(batch["views_mass"], grid)
    rows["projection_average_tv"] = float(np.mean([tv_distance(pa[b], tgt[b]) for b in range(tgt.shape[0])]))
    rows["projection_average_mass_rel_err"] = float(np.mean([mass_rel_err(pa[b], tgt[b]) for b in range(tgt.shape[0])]))
    if train_volumes is not None:
        mf = mean_field_baseline(train_volumes, grid)
        rows["mean_field_tv"] = float(np.mean([tv_distance(mf, tgt[b]) for b in range(tgt.shape[0])]))
    return rows


@torch.no_grad()
def ablation_report(model, batch: dict, device: str = "cpu", half_extent: float = 16.13) -> dict:
    """View-count and recycling ablations on one batch (STUDENT mode)."""
    images = batch["images"].to(device); observed = batch["views_mass"].to(device)
    bases = batch.get("view_bases"); bases = bases.to(device) if bases is not None else None
    grid = model.target_grid
    tgt = resize_volume(batch["volume"].to(device), grid).clamp(min=0)
    out = {}
    V = images.shape[1]
    for k in range(1, V + 1):
        vm = torch.zeros(images.shape[0], V, device=device); vm[:, :k] = 1.0
        o = model.infer_student(images, view_mask=vm, view_bases=bases, observed=observed)
        out[f"views_{k}_tv"] = float(np.mean([tv_distance(o["volume"][b], tgt[b]) for b in range(tgt.shape[0])]))
    iters = model.recycling.iterations
    for K in {0, 1, iters}:
        model.recycling.iterations = K
        o = model.infer_student(images, view_bases=bases, observed=observed)
        out[f"recycling_{K}_tv"] = float(np.mean([tv_distance(o["volume"][b], tgt[b]) for b in range(tgt.shape[0])]))
    model.recycling.iterations = iters
    o = model.infer_student(images, view_bases=bases, observed=observed, refine_adaptive=True)
    fields = o["adaptive"]
    out["adaptive_cells_mean"] = float(np.mean([f.stats()["cells"] for f in fields]))
    out["adaptive_max_level_mean"] = float(np.mean([f.stats()["max_level"] for f in fields]))
    out["adaptive_conservation_err_max"] = float(np.max([f.conservation_error() for f in fields]))
    # sparse field agrees with the dense decoded field at the base level
    dens = []
    for b, f in enumerate(fields):
        vol_dense = o["volume"][b].detach().cpu().numpy()
        leaf = f.is_leaf
        lv = f.level[leaf]
        base_level = int(min(lv))
        # deposit sparse leaves back onto the base grid: must reproduce the dense field
        back = f.extract_subvolume(((-f.half_extent,) * 3, (f.half_extent,) * 3), level=base_level)
        G = back.shape[0]
        dens.append(float(np.abs(back - vol_dense).sum() / max(np.abs(vol_dense).sum(), 1e-30)))
    out["adaptive_base_roundtrip_rel_err"] = float(np.max(dens))
    return out


def evaluate_dataset(model, loader, device: str = "cpu", half_extent: float = 16.13,
                     max_galaxies: int = 0, with_ablation: bool = False, train_volumes=None) -> dict:
    """Held-out evaluation in STUDENT mode: per-galaxy rows + aggregate + baselines/ablations."""
    from .data import batch_collate  # noqa
    model.eval()
    rows, ids = [], []
    ablation = {}
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            bases = batch.get("view_bases"); bases = bases.to(device) if bases is not None else None
            out = model.infer_student(images, observed=batch["views_mass"].to(device), view_bases=bases)
            for b in range(images.shape[0]):
                sub = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == images.shape[0] else v)
                       for k, v in out.items() if k != "adaptive"}
                sub["field"] = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 1 and v.shape[0] == images.shape[0] else v)
                                for k, v in out["field"].items()}  # per-galaxy field tensors
                sub_batch = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == images.shape[0] else v)
                             for k, v in batch.items()}
                row = evaluate_galaxy(sub, sub_batch, None, half_extent)
                pf = normalized(sub["volume"]); tf = normalized(resize_volume(sub_batch["volume"].to(device), sub["volume"].shape[-1]))
                lv = sub["field"]["logvar_density"]
                if lv.shape[-1] != pf.reshape(1, -1).shape[1]:
                    lv = torch.nn.functional.interpolate(lv.reshape(1, 1, -1), size=pf.reshape(1, -1).shape[1], mode="linear").reshape(1, -1)
                row.update({f"cal_{k}": v for k, v in calibration_report(pf.reshape(1, -1), tf.reshape(1, -1), lv).items()})
                row["subhalo_id"] = int(batch["subhalo_id"][b]); row["data_tier"] = str(batch.get("data_tier", [""] * images.shape[0])[b])
                parts_b = batch.get("particles")
                if parts_b is not None and b < len(parts_b):
                    meta = getattr(parts_b[b], "meta", {}) or {}
                    row["mass_fraction_in_box"] = meta.get("mass_fraction_in_box")
                    row["genuine_stars"] = int(getattr(parts_b[b], "n_stars", 0))
                rows.append(row); ids.append(int(batch["subhalo_id"][b]))
                if max_galaxies and len(rows) >= max_galaxies:
                    break
            if with_ablation:
                for k, v in evaluate_baselines(batch, model.target_grid, train_volumes).items():
                    ablation.setdefault(k, []).append(v)
                for k, v in ablation_report(model, batch, device, half_extent).items():
                    ablation.setdefault(k, []).append(v)
            if max_galaxies and len(rows) >= max_galaxies:
                break
    result = {"per_galaxy": rows, "aggregate": aggregate(rows), "ids": ids}
    result["outliers"] = outlier_summary(rows)
    if not rows:
        result["note"] = "no galaxies in this split: nothing was evaluated"
    if ablation:
        result["baselines_and_ablations"] = {k: float(np.mean(v)) for k, v in ablation.items()}
    return result


def outlier_summary(rows: list, k: int = 5) -> dict:
    """Worst/best galaxies by TV distance (failure analysis) and enclosed-mass statistics."""
    if not rows:
        return {}
    tv = np.array([r.get("tv", np.nan) for r in rows], np.float64)
    order = np.argsort(tv)
    worst = [{"id": int(rows[i].get("subhalo_id", -1)), "tv": float(tv[i]),
              "mass_rel_err": float(rows[i].get("mass_rel_err", np.nan)),
              "mass_fraction_in_box": rows[i].get("mass_fraction_in_box")} for i in order[::-1][:k]]
    best = [{"id": int(rows[i].get("subhalo_id", -1)), "tv": float(tv[i])} for i in order[:k]]
    fr = np.array([r.get("mass_fraction_in_box", np.nan) for r in rows], np.float64)
    return {"worst_tv": worst, "best_tv": best,
            "enclosed_mass_fraction": ({"n": int(np.isfinite(fr).sum()), "min": float(np.nanmin(fr)),
                                        "median": float(np.nanmedian(fr)), "max": float(np.nanmax(fr))}
                                       if np.isfinite(fr).any() else {})}


def normalized(v: torch.Tensor) -> torch.Tensor:
    v = v.clamp(min=0)
    return v / v.sum(dim=(-3, -2, -1), keepdim=True).clamp(min=1e-30)
