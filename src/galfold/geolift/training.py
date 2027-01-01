"""GeoLift-HVAE-PR training pipeline (v2): curriculum, validation, resume, AMP.

Curriculum (epoch-staged, all stages train the *integrated* model):

* ``teacher_assisted`` (epochs < ``teacher_epochs``): TEACHER_ASSISTED mode —
  the reasoner receives privileged Teacher Single/Pair states; losses:
  density NLL, log-mass NLL, hierarchical KL, projection consistency,
  hierarchy split NLL (teacher child fractions), latent distillation, and
  student-state distillation (a parallel STUDENT forward is pulled toward
  the teacher-assisted reasoner states — the Student *learns to stand
  alone* while still privileged);
* ``student`` (epochs < teacher_epochs + distill_epochs``): STUDENT mode with
  teacher *targets* only (labels, never inputs) + state distillation;
* ``refinement`` (later epochs): STUDENT mode, recycling stability active.

Every epoch runs a validation pass in STUDENT mode (no teacher, no HDF5)
and keeps the best checkpoint by validation TV distance. Checkpoints store
model / optimizer / scheduler / RNG / epoch / step / best metric and are
resumable. Mixed precision (fp16 autocast + GradScaler) is used on CUDA;
mass splits, softmax fractions, KL, NLL and all mass sums run in fp32
(autocast disabled inside the decoder).

Modality: projected surface mass in, intrinsic stellar mass density out —
never optical intensity.
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from .config import GeoLiftConfig
from .contracts import ReasonerMode
from .data import SyntheticNativePopulation, batch_collate, dataset_info
from .evaluation import calibration_report, resize_volume
from .recycling import resize_maps_mass_conserving
from .particle import HierarchicalParticleEncoder, ParticleTeacher, volume_macro_particles


def normalized_fraction(volume: torch.Tensor) -> torch.Tensor:
    v = volume.clamp(min=0)
    return v / (v.sum(dim=(-3, -2, -1), keepdim=True) + 1e-30)


def nll_density(pred_frac: torch.Tensor, target_frac: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL between normalised density fields under the predicted variance."""
    var = torch.exp(logvar).clamp(min=1e-10)
    mse = (pred_frac - target_frac).pow(2)
    return (0.5 * (mse / var + logvar + float(np.log(2 * np.pi)))).mean()


class GeoLiftTrainer:
    def __init__(self, model, cfg: GeoLiftConfig, out_dir: str, device: str = "cpu",
                 train_ds=None, val_ds=None, teacher_levels: Optional[dict] = None):
        self.model, self.cfg, self.device = model, cfg, device
        self.out = Path(out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.events_path = self.out / "events.jsonl"
        torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
        self.train_ds = train_ds
        self.val_ds = val_ds
        # hierarchy / refinement targets at every decoded split level plus the first
        # sparse level (the decoded grid itself), so the learned splits are supervised
        # wherever the particles resolve the level
        levels = tuple(sorted({cfg.coarse, cfg.fine, 2 * cfg.fine, int(cfg.target_grid)}))
        self.teacher = ParticleTeacher(HierarchicalParticleEncoder(
            half_extent=cfg.half_extent, levels=(cfg.coarse, cfg.fine), grid=cfg.grid,
            refinement_levels=tuple(teacher_levels or levels)))
        self.edges = model.edge_set()
        self.coords = model.cell_coords()
        self.history: Dict[str, list] = {}
        self.step = 0
        self.epoch = 0
        self.best = {"metric": float("inf"), "epoch": -1, "step": -1}
        self.opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        # Size the one-cycle schedule from the REAL number of optimiser steps
        # (epochs x steps per epoch). A placeholder total makes the run end
        # mid-warmup with the learning rate never annealed.
        steps_per_epoch = max(1, math.ceil(len(train_ds) / max(1, int(cfg.batch_size)))) if train_ds is not None else 1000
        self.steps_per_epoch = steps_per_epoch
        self.total_steps = max(1, int(cfg.epochs) * steps_per_epoch)
        self.sched = torch.optim.lr_scheduler.OneCycleLR(
            self.opt, max_lr=cfg.lr, total_steps=self.total_steps, pct_start=0.1) if cfg.one_cycle else None
        self.scaler = torch.amp.GradScaler("cuda", enabled=(device.startswith("cuda") and cfg.amp))
        self.use_cuda = device.startswith("cuda")
        self.amp = self.use_cuda and cfg.amp
        self._rng_state = None
        # recovery / integrity bookkeeping
        self.checkpoint_every_s = float(getattr(cfg, "checkpoint_every_s", 300))
        self._last_ckpt_t = time.time()
        self.checkpoint_saves = 0
        self.grad_nonfinite_skipped = 0
        self.grad_finite_steps = 0
        # batches of the CURRENT epoch already optimised when a periodic checkpoint
        # is written mid-epoch (0 at epoch boundaries); a resumed run continues the
        # interrupted epoch at exactly this offset instead of dropping its remainder
        self._epoch_batches_done = 0
        self._resume_batch_offset = 0
        self.resumed_mid_epoch = None
        self._group_nonfinite = False  # a non-finite micro-batch poisons its whole optimiser step
        self.dataset_manifest: Dict[str, object] = {}   # set by the CLI (tier, counts, manifest hash)
        self.run_metadata: Dict[str, object] = {}        # git commit, software versions, host
        self.resume_from: Optional[str] = None

    # ---- logging ------------------------------------------------------------------
    def _log(self, rec: dict):
        rec = {"t": round(time.time(), 3), **rec}
        with self.events_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        for k, v in rec.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                self.history.setdefault(k, []).append(v)

    # ---- teacher states ------------------------------------------------------------
    def _teacher_states(self, batch):
        cfg = self.cfg
        if "particles" in batch:
            return self.teacher.supervise_batch(list(batch["particles"]), edges=self.edges, cell_coords=self.coords)
        if "volume" in batch and cfg.surrogate_teacher:
            pbs = volume_macro_particles(batch["volume"].numpy(), cfg.half_extent)
            return self.teacher.supervise_batch(pbs, edges=self.edges, cell_coords=self.coords)
        return None

    def _model_kwargs(self, batch):
        kw = {"view_mask": batch.get("view_mask"), "band_ids": batch.get("band_ids"),
              "band_mask": batch.get("band_mask")}
        if "view_bases" in batch:
            kw["view_bases"] = batch["view_bases"]
        return kw

    # ---- losses ----------------------------------------------------------------------
    def _losses(self, out: dict, batch: dict, teacher_states, epoch: int, stage: str,
                teacher_singles: Optional[torch.Tensor] = None) -> tuple:
        cfg = self.cfg
        target = resize_volume_mass_conserving(batch["volume"].to(out["volume"].device), out["volume"].shape[-1]).clamp(min=0)
        tgt_frac = normalized_fraction(target)
        pred_frac = normalized_fraction(out["volume"])
        lv = out["field"]["logvar_density"]
        if lv.shape[-1] != pred_frac.reshape(pred_frac.shape[0], -1).shape[1]:
            lv = torch.nn.functional.interpolate(lv.unsqueeze(1), size=pred_frac.reshape(pred_frac.shape[0], -1).shape[1], mode="linear").squeeze(1)
        nll = nll_density(pred_frac.reshape(pred_frac.shape[0], -1), tgt_frac.reshape(tgt_frac.shape[0], -1), lv)
        logM_pred = out["field"]["log_total"]; log_sigma = out["field"]["log_sigma_total"]
        logM_tgt = torch.log(target.sum(dim=(-3, -2, -1)).clamp(min=1.0))
        sigma = log_sigma.exp().clamp(min=1e-3, max=10.0)
        logmass = (((logM_pred - logM_tgt) / sigma).pow(2) + 2 * torch.log(sigma)).mean()
        kl = self.model.latent.kl(out["latent"])
        anneal = min(1.0, epoch / max(cfg.kl_anneal_epochs, 1e-9))
        views_obs = resize_maps_mass_conserving(batch["views_mass"].to(out["maps"].device), out["maps"].shape[-1])
        vm = batch.get("view_mask")
        num = (out["maps"] - views_obs).pow(2).mean(dim=(-2, -1)); den = views_obs.pow(2).mean(dim=(-2, -1)) + 1e-12
        rel = num / den
        view = rel.mean()
        teacher = torch.zeros((), device=nll.device)
        hier = torch.zeros((), device=nll.device)
        if teacher_states is not None:
            teacher = self.model.latent.teacher_distillation(out["latent"], teacher_states.latent_targets)
            hier = self.model.supervised_split_levels(out, teacher_states, max_level=cfg.max_supervised_split_level)
        distill = torch.zeros((), device=nll.device)
        if teacher_singles is not None:
            distill = (out["reasoner_singles"] - teacher_singles.detach()).pow(2).mean()
        refiner = torch.zeros((), device=nll.device); gate = torch.zeros((), device=nll.device)
        if teacher_states is not None and "refinement_targets" in dir(teacher_states):
            rs = self.model.refiner_supervision(out, teacher_states)
            refiner, gate = rs["split_nll"], rs["gate_bce"]
        hist = self.model.diagnostics.get("recycling") or []
        resid_stab = torch.zeros((), device=nll.device)
        if len(hist) > 1 and stage == "refinement":
            grows = torch.tensor([h["resid_abs_mean"] for h in hist], device=nll.device, dtype=nll.dtype)
            resid_stab = (grows[1:] - grows[:-1]).clamp(min=0).mean()
        total = (cfg.w_nll * nll + cfg.w_logmass * logmass + cfg.w_kl * anneal * kl +
                 cfg.w_view * view + cfg.w_teacher * teacher + cfg.w_hier * hier +
                 cfg.w_distill * distill + cfg.w_resid_stab * resid_stab +
                 cfg.w_refiner * refiner + cfg.w_refiner * gate)
        parts = {"loss": float(total.detach()), "nll": float(nll.detach()), "logmass": float(logmass.detach()),
                 "kl": float(kl.detach()), "view_rel_mse": float(view.detach()), "teacher": float(teacher.detach()),
                 "hier_nll": float(hier.detach()), "distill": float(distill.detach()),
                 "refiner_split_nll": float(refiner.detach()), "refiner_gate_bce": float(gate.detach()),
                 "resid_stab": float(resid_stab.detach()),
                 "conservation_err": float(out["conservation_error"].detach()),
                 "log_mass_err": float((logM_pred - logM_tgt).abs().mean().detach())}
        return total, parts

    def _stage(self, epoch: int) -> str:
        if epoch < self.cfg.teacher_epochs:
            return "teacher_assisted"
        if epoch < self.cfg.teacher_epochs + self.cfg.distill_epochs:
            return "student"
        return "refinement"

    # ---- one optimisation step --------------------------------------------------------
    def train_step(self, batch: dict, epoch: int, teacher_states=None, *, micro_weight: float = 1.0,
                   finalize: bool = True, first: bool = True) -> dict:
        """Forward/backward of one micro-batch; the optimiser update at ``finalize``.

        Gradient accumulation: ``run_group`` calls this once per micro-batch of an
        optimiser step with ``micro_weight`` = the micro-batch's share of the step's
        samples, so the accumulated gradient equals the gradient of the mean loss over
        the whole (effective) batch. Only the last call (``finalize``) clips, applies
        the update, advances the schedule and counts the step.
        """
        cfg = self.cfg
        stage = self._stage(epoch)
        self.model.train()
        if first:
            self.opt.zero_grad(set_to_none=True)
            self._group_nonfinite = False
        images = batch["images"].to(self.device, non_blocking=True)
        observed = batch["views_mass"].to(self.device, non_blocking=True)
        kw = self._model_kwargs(batch)
        # Teacher *targets* (hierarchy fractions, child fractions, total mass) are labels
        # and stay available in every stage; only the privileged Teacher *inputs* into the
        # reasoner are restricted to the teacher-assisted stage. ``teacher_states`` may
        # carry states prefetched for this batch by run_epoch (identical by construction:
        # they depend only on the cached particles and the fixed edge set, never on RNG).
        if cfg.use_teacher and teacher_states is None:
            teacher_states = self._teacher_states(batch)
        elif not cfg.use_teacher:
            teacher_states = None
        # the model owns autocast placement (fp16 only in encoder/lifting/reasoner)
        self.model.amp_dtype = torch.float16 if self.amp else None
        if stage == "teacher_assisted":
            out_t = self.model(images, observed=observed, teacher_states=teacher_states,
                               mode=ReasonerMode.TEACHER_ASSISTED, use_sample=cfg.use_sample, **kw)
            out = self.model(images, observed=observed, teacher_states=None,
                             mode=ReasonerMode.STUDENT, use_sample=cfg.use_sample, **kw)
            # privileged branch: full losses; student branch: its own losses + distillation
            # toward the teacher-assisted reasoner states (detach: the target is fixed)
            loss, parts = self._losses(out_t, batch, teacher_states, epoch, stage)
            loss_s, parts_s = self._losses(out, batch, teacher_states, epoch, stage,
                                           teacher_singles=out_t["reasoner_singles"])
            # geometric pair-state distillation (student pairs -> teacher-assisted pairs)
            distill_pairs = (out["pairs"] - out_t["pairs"].detach()).pow(2).mean()
            parts["distill_pairs"] = float(distill_pairs.detach())
            loss = loss + 0.5 * loss_s + cfg.w_distill * distill_pairs
            parts = {**parts, "student_loss": parts_s["loss"], "student_nll": parts_s["nll"]}
        else:
            out = self.model(images, observed=observed, teacher_states=None,
                             mode=ReasonerMode.STUDENT, use_sample=cfg.use_sample, **kw)
            loss, parts = self._losses(out, batch, teacher_states, epoch, stage)
        if not torch.isfinite(loss):
            # a non-finite loss never reaches the weights: the whole optimiser step it
            # belongs to is discarded and counted
            self._group_nonfinite = True
        else:
            self.scaler.scale(loss * micro_weight).backward()
        if not finalize:
            parts["grad_norm"] = float("nan"); parts["grad_finite"] = float("nan")
            parts["step_skipped"] = 1.0 if self._group_nonfinite else 0.0; parts["stage"] = stage
            return parts
        if self._group_nonfinite:
            self.opt.zero_grad(set_to_none=True)
            self.grad_nonfinite_skipped += 1
            self.step += 1
            parts["grad_norm"] = float("nan"); parts["grad_finite"] = 0.0; parts["step_skipped"] = 1.0
            parts["stage"] = stage
            return parts
        self.scaler.unscale_(self.opt)
        gn = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        finite = bool(torch.isfinite(gn)) if torch.is_tensor(gn) else (gn == gn)
        if finite:
            self.scaler.step(self.opt); self.scaler.update()
            if self.sched is not None:
                self.sched.step()
            self.grad_finite_steps += 1
        else:
            # skip the optimiser step on non-finite gradients; keep the run alive and auditable
            self.opt.zero_grad(set_to_none=True)
            self.grad_nonfinite_skipped += 1
        self.step += 1
        parts["grad_norm"] = float(gn.detach()) if torch.is_tensor(gn) else float(gn)
        parts["grad_finite"] = float(finite); parts["step_skipped"] = 0.0 if finite else 1.0
        parts["stage"] = stage
        return parts

    def run_group(self, group: list, epoch: int) -> dict:
        """One optimiser step over ``group`` = [(batch, teacher_states), ...] micro-batches.

        Every micro-batch contributes its share of the step's mean loss; with a single
        micro-batch this is exactly the plain training step.
        """
        total = float(sum(int(b["images"].shape[0]) for b, _ in group))
        parts = {}
        for gi, (batch, states) in enumerate(group):
            parts = self.train_step(batch, epoch, teacher_states=states,
                                    micro_weight=int(batch["images"].shape[0]) / max(total, 1.0),
                                    finalize=gi == len(group) - 1, first=gi == 0)
        return parts

    # ---- epochs -----------------------------------------------------------------------
    def run_epoch(self, epoch: int, quiet: bool = False) -> dict:
        cfg = self.cfg
        ds = self.train_ds
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(cfg.seed + epoch)).tolist()
        agg: Dict[str, float] = {}; n = 0
        t0 = time.time()
        self._epoch_batches_done = 0
        # A run resumed from a mid-epoch checkpoint continues the SAME permutation at
        # the first batch that was not yet optimised (no step is repeated or dropped).
        skip = self._resume_batch_offset if (self.resumed_mid_epoch == epoch) else 0
        self._resume_batch_offset = 0
        self.resumed_mid_epoch = None
        accum = max(1, int(getattr(cfg, "grad_accum", 1)))
        bs = cfg.batch_size
        # One batch ahead: collate + Teacher states (CPU/numpy) overlap the GPU
        # step of the previous batch. Pure function of the cached particles, so
        # results are bit-identical to the serial path and RNG order is untouched.
        prefetch = bool(getattr(cfg, "prefetch_teacher", True)) and cfg.use_teacher and len(order) > bs
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch") if prefetch else None

        def prepare(slice_):
            b = batch_collate([ds[i] for i in slice_])
            return b, self._teacher_states(b)

        try:
            # a periodic checkpoint is written right after an optimiser step, so ``skip``
            # is a group boundary; round down anyway so a half-accumulated group is redone
            # whole (its micro-batches had no optimiser update yet: nothing is repeated)
            start = min((skip // accum) * accum * bs, len(order))
            group: list = []
            pending = pool.submit(prepare, order[start:start + bs]) if pool else None
            for bi in range(start, len(order), bs):
                if pending is not None:
                    batch, states = pending.result()
                else:
                    batch = batch_collate([ds[i] for i in order[bi:bi + bs]])
                    states = None
                nxt = bi + bs
                pending = pool.submit(prepare, order[nxt:nxt + bs]) if (pool and nxt < len(order)) else None
                group.append((batch, states))
                if len(group) < accum and nxt < len(order):
                    continue  # accumulate micro-batches into one optimiser step
                n_group = len(group)
                parts = self.run_group(group, epoch)
                group = []
                n += n_group
                self._epoch_batches_done += n_group
                for k, v in parts.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        agg[k] = agg.get(k, 0.0) + v
                if self.step % cfg.log_every == 0 and not quiet:
                    self._log({"event": "step", "step": self.step, "epoch": epoch, **{k: v for k, v in parts.items() if k != "stage"}, "stage": parts["stage"]})
                # periodic recovery checkpoint (wall-clock cadence) so a terminated runtime resumes here
                if time.time() - self._last_ckpt_t >= self.checkpoint_every_s:
                    self.save_checkpoint("last"); self._last_ckpt_t = time.time()
                    self._log({"event": "checkpoint", "tag": "last", "step": self.step, "epoch": epoch,
                               "epoch_batches_done": self._epoch_batches_done,
                               "wall_s": round(time.time() - getattr(self, "_t_start", time.time()), 1)})
        finally:
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
        ep = {k: v / max(n, 1) for k, v in agg.items() if k != "stage"}
        ep.update({"event": "epoch", "epoch": epoch, "stage": self._stage(epoch),
                   "batches": n, "resumed_from_batch": skip, "grad_accum": accum,
                   "micro_batch_size": bs,
                   "samples_per_s": n * bs / max(time.time() - t0, 1e-6),
                   "gpu_mem_alloc_mb": torch.cuda.memory_allocated() / 2**20 if self.use_cuda else 0.0,
                   "gpu_mem_max_mb": torch.cuda.max_memory_allocated() / 2**20 if self.use_cuda else 0.0})
        self._log(ep)
        return ep

    @torch.no_grad()
    def validate(self) -> dict:
        if self.val_ds is None or len(self.val_ds) == 0:
            return {}  # no validation galaxies in this split (log nothing, keep last checkpoint)
        self.model.eval()
        rows = []
        for bi in range(0, len(self.val_ds), self.cfg.batch_size):
            batch = batch_collate([self.val_ds[i] for i in range(bi, min(bi + self.cfg.batch_size, len(self.val_ds)))])
            images = batch["images"].to(self.device)
            out = self.model.infer_student(images, observed=batch["views_mass"].to(self.device), **self._model_kwargs(batch))
            rows.append(evaluate_batch(out, batch, self.cfg.half_extent))
        return aggregate_rows(rows)

    def train(self, epochs: Optional[int] = None, quiet: bool = False, time_budget_s: Optional[float] = None,
              max_steps: Optional[int] = None) -> dict:
        cfg = self.cfg
        epochs = epochs or cfg.epochs
        t_start = time.time()
        self._log({"event": "train_start", "config": cfg.__dict__, "n_train": len(self.train_ds),
                   "n_val": len(self.val_ds) if self.val_ds is not None else 0,
                   "data_info": dataset_info(self.train_ds), "stage_plan": {
                       "teacher_epochs": cfg.teacher_epochs, "distill_epochs": cfg.distill_epochs},
                   "torch": torch.__version__, "cuda": torch.cuda.is_available(),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "python": platform.python_version(), "params": self.model.parameter_count()["total"],
                   "steps_per_epoch": self.steps_per_epoch, "one_cycle_total_steps": self.total_steps,
                   "time_budget_s": time_budget_s, "epochs_requested": epochs,
                   "dataset_manifest": dict(self.dataset_manifest), "run_metadata": dict(self.run_metadata)})
        stopped = "epochs"
        self._t_start = t_start
        for epoch in range(self.epoch, epochs):
            self.epoch = epoch
            ep = self.run_epoch(epoch, quiet=quiet)
            self._epoch_batches_done = 0  # the epoch is complete: the next checkpoint is an epoch boundary
            val = self.validate()
            self._log({"event": "validation", "epoch": epoch, **val})
            key = val.get("val_tv", float("inf"))
            improved = val and key < self.best["metric"]
            if improved:
                self.best = {"metric": float(key), "epoch": epoch, "step": self.step}
                self.save_checkpoint("best")
            self.save_checkpoint("last")
            if time_budget_s is not None and time.time() - t_start > time_budget_s:
                stopped = "time_budget"; break
            if max_steps is not None and self.step >= max_steps:
                stopped = "max_steps"; break
        self._log({"event": "train_end", "epochs_done": self.epoch + 1, "steps": self.step, "stopped": stopped,
                   "best": self.best, "wall_s": time.time() - t_start})
        return {"history": self.history, "best": self.best, "steps": self.step, "stopped": stopped}

    # ---- checkpoints ---------------------------------------------------------------------
    def save_checkpoint(self, tag: str = "last"):
        """Recovery-complete checkpoint: weights, optimizer, scheduler, scaler, epoch/step, config,
        dataset manifest hash, run metadata (commit, software), RNG state and wall time."""
        self.checkpoint_saves += 1
        payload = {"model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                   "scheduler": self.sched.state_dict() if self.sched else None,
                   "scaler": self.scaler.state_dict(), "epoch": self.epoch, "step": self.step,
                   # > 0 only for a periodic checkpoint written mid-epoch
                   "epoch_batches_done": int(self._epoch_batches_done),
                   "best": self.best, "config": self.cfg.__dict__,
                   "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()},
                   "dataset_manifest": dict(self.dataset_manifest), "run_metadata": dict(self.run_metadata),
                   "resume_from": self.resume_from, "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "checkpoint_format": 2}
        tmp = self.out / f"checkpoint_{tag}.pt.tmp"
        torch.save(payload, tmp)
        tmp.replace(self.out / f"checkpoint_{tag}.pt")  # atomic: never a half-written checkpoint

    def load_checkpoint(self, path, tag_resume: bool = True) -> dict:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"])
        if tag_resume and "optimizer" in ck:
            self.opt.load_state_dict(ck["optimizer"])
            if self.sched is not None and ck.get("scheduler"):
                self.sched.load_state_dict(ck["scheduler"])
                # the restored schedule (sized from the calibrated plan) is authoritative
                self.total_steps = int(self.sched.total_steps)
            self.scaler.load_state_dict(ck.get("scaler", {}))
            done = int(ck.get("epoch_batches_done", 0) or 0)
            if done > 0:
                # periodic mid-epoch checkpoint: continue this epoch at the first
                # batch that was not optimised yet (same deterministic permutation)
                self.epoch = int(ck.get("epoch", -1))
                self._resume_batch_offset = done
                self.resumed_mid_epoch = self.epoch
            else:
                self.epoch = int(ck.get("epoch", -1)) + 1
            self._epoch_batches_done = 0
            self.step = int(ck.get("step", 0))
            self.best = ck.get("best", self.best)
            if ck.get("rng"):
                torch.set_rng_state(ck["rng"]["torch"]); np.random.set_state(ck["rng"]["numpy"])
        return ck


def evaluate_batch(out: dict, batch: dict, half_extent: float) -> dict:
    """Per-batch Student metrics on the mass modality (dict of floats)."""
    vol_pred = out["volume"].detach()
    vol_tgt = resize_volume_mass_conserving(batch["volume"].to(vol_pred.device), vol_pred.shape[-1]).clamp(min=0)
    views_obs = resize_maps_mass_conserving(batch["views_mass"].to(out["maps"].device), out["maps"].shape[-1])
    p = normalized_fraction(vol_pred); t = normalized_fraction(vol_tgt)
    tv = 0.5 * (p - t).abs().sum(dim=(-3, -2, -1))
    mass_rel = (vol_pred.sum(dim=(-3, -2, -1)) - vol_tgt.sum(dim=(-3, -2, -1))).abs() / vol_tgt.sum(dim=(-3, -2, -1)).clamp(min=1e-30)
    rel = ((out["maps"] - views_obs).pow(2).mean(dim=(-2, -1)) / (views_obs.pow(2).mean(dim=(-2, -1)) + 1e-12)).mean(dim=1)
    pf = p.reshape(p.shape[0], -1); tf = t.reshape(t.shape[0], -1)
    lv = out["field"]["logvar_density"]
    if lv.shape[-1] != pf.shape[1]:
        lv = torch.nn.functional.interpolate(lv.unsqueeze(1), size=pf.shape[1], mode="linear").squeeze(1)
    cal = calibration_report(pf, tf, lv)
    err = (pf - tf).abs()
    sig = torch.exp(0.5 * lv)
    cov = {f"coverage_{k}sigma": float((err <= k * sig).float().mean()) for k in (1, 2, 3)}
    rows = {"tv": tv.cpu(), "mass_rel_err": mass_rel.cpu(), "view_rel_mse": rel.cpu(),
            "conservation_err": out["conservation_error"].detach().cpu().reshape(1).expand(vol_pred.shape[0]).clone(),
            "calibration_ece": torch.tensor(cal["ece"], device=pf.device).expand(vol_pred.shape[0]).clone(),
            "unc_mean": sig.mean(dim=1).cpu()}
    rows = {k: v for k, v in rows.items()}
    rows.update({k: torch.full((vol_pred.shape[0],), v, device=pf.device).cpu() for k, v in cov.items()})
    return rows


def aggregate_rows(rows: list) -> dict:
    keys = rows[0].keys()
    return {f"val_{k}": float(torch.cat([r[k] for r in rows]).float().mean()) for k in keys}


def resize_volume_mass_conserving(vol: torch.Tensor, out_grid: int) -> torch.Tensor:
    return resize_volume(vol, out_grid)
