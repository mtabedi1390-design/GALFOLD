"""Reproducible training pipeline for GALFOLD-NEXT (mission Phase 5).

Features: AdamW; configurable architecture/batch; fixed seeds everywhere
(torch, numpy, python random); cosine LR schedule; KL warmup; per-system
view dropout; global-norm gradient clipping and monitoring; early stopping
on the deployable validation metric (prior-only TV — never the test set);
checkpointing (best-validation + resumable last); JSONL training logs;
overfitting detection via the train/val gap.

The test split is never touched here (see galfold_next.tng.dataset and
evaluation.py: test arrays are only read by evaluate.py).
"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .losses import (kl_divergence, mass_huber, projection_loss,
                     spatial_nll)
from .models.gnl_cvae3d import GNLMultiviewCVAE3D
from .tng.dataset import GalaxyDataset


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    epochs: int = 40
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    beta_kl: float = 0.01
    kl_warmup_frac: float = 0.25        # of total steps
    w_spatial: float = 1.0
    w_mass: float = 1.0
    w_proj: float = 0.5
    view_dropout_p: float = 0.1
    grad_clip: float = 5.0
    scheduler: str = "cosine"            # "none" | "cosine"
    eval_every_epochs: int = 2
    eval_samples: int = 4
    early_stop_patience: int = 6        # in evaluation points
    log_every_steps: int = 50
    device: str = "cpu"

    def validate(self) -> "TrainConfig":
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs/batch_size must be >= 1")
        if not 0.0 <= self.view_dropout_p < 1.0:
            raise ValueError("view_dropout_p in [0,1)")
        if self.scheduler not in ("none", "cosine"):
            raise ValueError("scheduler must be none|cosine")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


def environment_metadata() -> Dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": str(os.cpu_count() or 0),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "mixed_precision": "not used (CPU float32; documented decision)",
    }


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 31))
    torch.manual_seed(seed)


def build_tensors(ds: GalaxyDataset, split: str) -> Dict[str, torch.Tensor]:
    idx = ds.split_indices(split)
    feats = ds.feature_views()[idx]
    return {
        "images": torch.as_tensor(feats[:, :, None, :, :],
                                  dtype=torch.float32),  # (n,K,1,32,32)
        "view_mask": torch.ones(len(idx), feats.shape[1]),
        "target_frac": torch.as_tensor(ds.frac[idx]),
        "target_summary": torch.as_tensor(ds.target_summary[idx]),
        "log_mass_true": torch.as_tensor(ds.log_mass[idx]),
        "clean_views": torch.as_tensor(ds.views[idx]),   # Msun/pixel
        "galaxy_ids": torch.as_tensor(list(map(int, idx))),
    }


def training_objective(model, batch, cfg: TrainConfig, beta: float):
    """One differentiable ELBO-style step on a batch dict."""
    images, mask = batch["images"], batch["view_mask"]
    frac = batch["target_frac"]
    summary = batch["target_summary"]
    log_mass_true = batch["log_mass_true"]
    clean = batch["clean_views"]

    phi = model.encode_views(images, mask)
    mu_q, lv_q = model.posterior(phi, summary)
    mu_p, lv_p = model.prior(phi)
    eps = torch.randn_like(mu_q)
    z = mu_q + torch.exp(0.5 * lv_q) * eps
    prob, log_mass = model.decode(phi, z)

    loss_spatial = spatial_nll(prob, frac)
    loss_mass = mass_huber(log_mass, log_mass_true, delta=0.5)
    loss_kl = kl_divergence(mu_q, lv_q, mu_p, lv_p)
    total = cfg.w_spatial * loss_spatial + cfg.w_mass * loss_mass \
        + beta * loss_kl
    comps = {"spatial_nll": float(loss_spatial.detach()),
             "mass_huber": float(loss_mass.detach()),
             "kl": float(loss_kl.detach()),
             "beta_kl": beta}
    if cfg.w_proj:
        loss_proj = projection_loss(prob, log_mass, clean,
                                     model.config.out_vox)
        total = total + cfg.w_proj * loss_proj
        comps["projection_mse"] = float(loss_proj.detach())
    comps["total"] = float(total.detach())
    return total, comps


def _val_metrics(model, val_t, n_samples: int, seed: int) -> Dict[str, float]:
    """Deployable prior-only validation metrics (never test)."""
    from .evaluation import evaluate_split
    return evaluate_split(model, val_t, n_samples=n_samples, seed=seed)


def train_model(model: GNLMultiviewCVAE3D, ds: GalaxyDataset,
                cfg: TrainConfig, out_dir: Path,
                model_label: str = "model",
                resume: bool = True) -> Dict:
    cfg = cfg.validate()
    out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(cfg.seed)
    device = torch.device(cfg.device)
    model = model.to(device)

    train_t = build_tensors(ds, "train")
    val_t = build_tensors(ds, "validation")
    n_train = len(train_t["target_frac"])
    steps_per_epoch = max(1, n_train // cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
             if cfg.scheduler == "cosine" else None)
    batch_rng = np.random.default_rng(cfg.seed + 7)
    drop_gen = torch.Generator().manual_seed(cfg.seed + 11)

    start_epoch, history, best_val, patience_left = 1, [], float("inf"), \
        cfg.early_stop_patience
    last_ckpt = out_dir / "last.pt"
    if resume and last_ckpt.exists():
        state = torch.load(last_ckpt, map_location="cpu",
                            weights_only=False)
        model.load_state_dict(state["model_state"])
        opt.load_state_dict(state["optimizer_state"])
        if sched is not None and state.get("scheduler_state"):
            sched.load_state_dict(state["scheduler_state"])
        start_epoch = state["epoch"] + 1
        history = state["history"]
        best_val = state["best_val_tv"]
        patience_left = state["patience_left"]
        batch_rng = np.random.default_rng(state["rng_seed"] + start_epoch)
        print(f"resumed from epoch {state['epoch']} "
              f"(best val TV {best_val:.4f})", flush=True)

    t0 = time.time()
    log_path = out_dir / "history.jsonl"
    stop = False
    nan_skips = 0
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        order = batch_rng.permutation(n_train)
        epoch_comps: List[dict] = []
        for s in range(steps_per_epoch):
            step = (epoch - 1) * steps_per_epoch + s + 1
            beta = cfg.beta_kl * min(1.0, step /
                                     max(1, int(cfg.kl_warmup_frac * total_steps)))
            idx = torch.as_tensor(order[s * cfg.batch_size:
                                        (s + 1) * cfg.batch_size])
            batch = {k: v.index_select(0, idx) for k, v in train_t.items()}
            mask = batch["view_mask"].clone()
            if cfg.view_dropout_p > 0:
                drop = torch.rand(mask.shape, generator=drop_gen) \
                    < cfg.view_dropout_p
                mask = mask * (~drop).float()
                empty = mask.sum(dim=1) < 1
                if empty.any():  # keep >= 1 view
                    mask[empty] = batch["view_mask"][empty]
            batch["view_mask"] = mask
            batch.pop("galaxy_ids")

            opt.zero_grad(set_to_none=True)
            total, comps = training_objective(model, batch, cfg, beta)
            if not torch.isfinite(total):
                # defensive: skip a non-finite step instead of poisoning
                # the weights (logged; a persistent counter would abort)
                nan_skips += 1
                if nan_skips <= 10:
                    print(f"[warn] non-finite loss at step {step}; "
                          f"skipped (total skips so far: {nan_skips})",
                          flush=True)
                continue
            total.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip))
            opt.step()
            if sched is not None:
                sched.step()
            comps.update({"epoch": epoch, "step": step, "grad_norm": gn})
            epoch_comps.append(comps)

        if epoch % cfg.eval_every_epochs == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                vm = _val_metrics(model, val_t, cfg.eval_samples,
                                  cfg.seed + 1000 + epoch)
            mean_comps = {k: float(np.mean([c[k] for c in epoch_comps]))
                          for k in ("spatial_nll", "mass_huber", "kl",
                                    "grad_norm")}
            if "projection_mse" in epoch_comps[0]:
                mean_comps["projection_mse"] = float(np.mean(
                    [c["projection_mse"] for c in epoch_comps]))
            rec = {"epoch": epoch, "split": "val"}
            rec.update({f"train_{k}": v for k, v in mean_comps.items()})
            rec.update(vm)
            history.append(rec)
            with open(log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"[{model_label}] epoch {epoch}/{cfg.epochs} "
                  f"val_TV={vm['tv']:.4f} val_mass={vm['mass_rel_err']:.4f} "
                  f"train_nll={mean_comps['spatial_nll']:.3f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
            if vm["tv"] < best_val - 1e-4:
                best_val = vm["tv"]
                patience_left = cfg.early_stop_patience
                torch.save({
                    "model_state": model.state_dict(),
                    "model_config": model.config.to_dict(),
                    "train_config": cfg.to_dict(),
                    "epoch": epoch, "val_tv": vm["tv"],
                    "model_label": model_label,
                    "param_count": sum(p.numel() for p in
                                       model.parameters()),
                    "dataset_identity": ds.identity_hash(),
                    "environment": environment_metadata(),
                }, out_dir / "best_val.pt")
            else:
                patience_left -= 1
                if patience_left <= 0:
                    print(f"[{model_label}] early stop at epoch {epoch} "
                          f"(best val TV {best_val:.4f})", flush=True)
                    stop = True

        torch.save({
            "model_state": model.state_dict(),
            "model_config": model.config.to_dict(),
            "train_config": cfg.to_dict(),
            "optimizer_state": opt.state_dict(),
            "scheduler_state": sched.state_dict() if sched else None,
            "epoch": epoch, "history": history,
            "best_val_tv": best_val, "patience_left": patience_left,
            "rng_seed": cfg.seed + 7,
            "model_label": model_label,
            "dataset_identity": ds.identity_hash(),
            "environment": environment_metadata(),
        }, last_ckpt)
        if stop:
            break

    return {"history": history, "best_val_tv": best_val,
            "out_dir": str(out_dir)}
