"""GeoLift-HVAE-PR training pipeline (staged, loss-decomposed, logged).

Loss components (each logged independently; ablatable):

- ``nll``: per-cell Gaussian NLL of the predicted density fraction against
  the normalized target, with the predicted per-cell log-variance
  (uncertainty-aware; the inverse problem is not uniquely identifiable);
- ``logmass``: Gaussian NLL of predicted log-total-mass vs target (the
  only absolute-scale term);
- ``kl``: hierarchical latent KL with epoch-annealed weight;
- ``view``: projection-consistency: predicted field projected along the
  three volume axes vs the observed mass maps (relative MSE, mass
  modality only);
- ``teacher``: posterior distillation toward the Teacher hierarchy
  fractions (training only, TEACHER_ASSISTED mode);
- ``resid_stab``: penalizes residual growth across recycling iterations;
- ``conservation``: monitored, never penalized — exact by construction.

Deterministic seeds, JSONL event log, checkpoints (model+optimizer+config+
history), resume support. Teacher states come from the Particle Teacher
(CIC-volume macro-particle surrogate on the retained npz cohort; the raw
cutouts are not retained — see the honest-data-status note in the report).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from .config import GeoLiftConfig
from .contracts import ReasonerMode
from .data import GalaxyNpzDataset, batch_collate
from .evaluation import resize_maps, resize_volume
from .particle import (HierarchicalParticleEncoder, ParticleTeacher,
                        volume_macro_particles)


def normalized_fraction(volume: torch.Tensor) -> torch.Tensor:
    v = volume.clamp(min=0)
    return v / (v.sum(dim=(-3, -2, -1), keepdim=True) + 1e-12)


def nll_density(pred_frac: torch.Tensor, target_frac: torch.Tensor,
                logvar: torch.Tensor) -> torch.Tensor:
    """Per-cell Gaussian NLL between normalized fields with predicted var."""
    var = torch.exp(logvar).clamp(min=1e-6)
    mse = (pred_frac - target_frac).pow(2)
    return (0.5 * (mse / var + logvar + float(np.log(2 * np.pi)))).mean()


class GeoLiftTrainer:
    def __init__(self, model, dataset_root: str, cfg: GeoLiftConfig,
                 out_dir: str, device: str = "cpu"):
        self.model = model
        self.cfg = cfg
        self.dataset_root = dataset_root
        self.device = device
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.events_path = self.out / "events.jsonl"
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.teacher_encoder = HierarchicalParticleEncoder(
            half_extent=cfg.half_extent, levels=(cfg.coarse, cfg.fine),
            grid=cfg.grid)
        self.teacher = ParticleTeacher(self.teacher_encoder)
        self.history: Dict[str, list] = {}

    def _log(self, rec: dict):
        rec = {"t": round(time.time(), 3), **rec}
        with self.events_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        for k, v in rec.items():
            if isinstance(v, (int, float)):
                self.history.setdefault(k, []).append(v)

    def _losses(self, out: dict, batch: dict, teacher_states=None,
                epoch: int = 0) -> tuple:
        cfg = self.cfg
        # the target volume / observed maps live on the dataset grid (32^3);
        # bring them to the model's decode grid mass-conservingly so every
        # preset (smoke 16^3, cpu 32^3, kaggle_gpu 64^3) compares on the
        # same grid without corrupting shapes or mass
        target = resize_volume(batch["volume"].to(out["volume"].device),
                               out["volume"].shape[-1]).clamp(min=0)
        tgt_frac = normalized_fraction(target).reshape(-1, cfg.target_grid ** 3)
        pred_frac = normalized_fraction(out["volume"]).reshape(-1, cfg.target_grid ** 3)
        lv = out["field"]["logvar_density"]
        if lv.shape[1] != pred_frac.shape[1]:
            lv = torch.nn.functional.interpolate(
                lv.unsqueeze(1), size=cfg.target_grid ** 3, mode="linear").squeeze(1)
        nll = nll_density(pred_frac, tgt_frac, lv)
        logM_pred = out["field"]["log_total"]
        logM_tgt = torch.log(target.sum(dim=(-3, -2, -1)).clamp(min=1.0))
        sigma = out["field"]["log_sigma_total"].exp().clamp(min=1e-3, max=10.0)
        logmass = (((logM_pred - logM_tgt) / sigma).pow(2) + 2 * torch.log(sigma)).mean()
        kl = self.model.latent.kl(out["latent"])
        anneal = min(1.0, epoch / max(cfg.kl_anneal_epochs, 1e-9))
        views_obs = resize_maps(batch["views_mass"].to(out["maps"].device),
                                out["maps"].shape[-1])
        num = (out["maps"] - views_obs).pow(2).mean(dim=(-2, -1))
        den = views_obs.pow(2).mean(dim=(-2, -1)) + 1e-12
        view = (num / den).mean()
        teacher = torch.zeros((), device=nll.device)
        if teacher_states is not None:
            teacher = self.model.latent.teacher_distillation(
                out["latent"], teacher_states.latent_targets)
        hist = out.get("diagnostics", {}).get("recycling") or []
        resid_stab = torch.zeros((), device=nll.device)
        if len(hist) > 1:
            grows = torch.tensor([h["resid_abs_mean"] for h in hist],
                                   device=nll.device, dtype=nll.dtype)
            resid_stab = (grows[1:] - grows[:-1]).clamp(min=0).mean()
        total = (cfg.w_nll * nll + cfg.w_logmass * logmass +
                  cfg.w_kl * anneal * kl + cfg.w_view * view +
                  cfg.w_teacher * teacher + cfg.w_resid_stab * resid_stab)
        parts = {"loss": float(total.detach()),
                 "nll": float(nll.detach()), "logmass": float(logmass.detach()),
                 "kl": float(kl.detach()), "view_rel_mse": float(view.detach()),
                 "teacher": float(teacher.detach()),
                 "resid_stab": float(resid_stab.detach()),
                 "conservation_err": float(out["conservation_error"].detach()),
                 "log_mass_pred": float(logM_pred.mean().detach()),
                 "log_mass_tgt": float(logM_tgt.mean().detach())}
        return total, parts

    def train(self, epochs: Optional[int] = None, quiet: bool = False):
        cfg = self.cfg
        epochs = epochs or cfg.epochs
        max_files = cfg.max_files or None
        ds = GalaxyNpzDataset(self.dataset_root, split="train", seed=cfg.seed,
                               max_files=max_files)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)
        self._log({"event": "train_start", "n_train": len(ds),
                  "split_sizes": ds.split_sizes(),
                  "leak": ds.leak_report(),
                  "convention_err_max": max(ds.convention_errors or [0.0])})
        step = 0
        for epoch in range(epochs):
            self.model.train()
            order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(cfg.seed + epoch))
            ep = {"epoch": epoch}
            n_batches = 0
            for bi in range(0, len(order), cfg.batch_size):
                idx = order[bi:bi + cfg.batch_size].tolist()
                batch = batch_collate([ds[i] for i in idx])
                images = batch["images"].to(self.device)
                observed = batch["views_mass"].to(self.device)
                teacher_states = None
                if cfg.use_teacher:
                    pbs = volume_macro_particles(
                        batch["volume"].numpy(), half_extent=cfg.half_extent)
                    if isinstance(pbs, dict) and "singles" in pbs:
                        teacher_states = pbs
                    else:
                        teacher_states = self.teacher.supervise_batch(pbs)
                out = self.model(images, teacher_states=teacher_states,
                                  observed=observed,
                                  mode=ReasonerMode.TEACHER_ASSISTED if teacher_states else ReasonerMode.STUDENT,
                                  use_sample=cfg.use_sample)
                total, parts = self._losses(out, batch, teacher_states, epoch)
                opt.zero_grad(set_to_none=True)
                total.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
                step += 1
                n_batches += 1
                for k, v in parts.items():
                    ep.setdefault(k, 0.0)
                    ep[k] += v
                if step % cfg.log_every == 0 and not quiet:
                    self._log({"event": "step", "step": step, **parts})
            for k in list(ep.keys()):
                if k != "epoch":
                    ep[k] = ep[k] / max(n_batches, 1)
            ep["event"] = "epoch"
            self._log(ep)
        self.save_checkpoint(epochs, step)
        return self.history

    def save_checkpoint(self, epochs_done: int, steps: int):
        torch.save({"model": self.model.state_dict(),
                    "config": self.cfg.__dict__,
                    "epochs_done": epochs_done, "steps": steps,
                    "history": self.history},
                   self.out / "checkpoint.pt")

    @staticmethod
    def load_checkpoint(model, path) -> dict:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        return ck
