"""Plain-PyTorch training pipeline for the multi-view cVAE (D-015).

Design choices and their justification:
- Manual deterministic batching (no DataLoader workers): datasets here are
  in-memory synthetic arrays; a seeded ``np.random.Generator`` draws batch
  indices so runs are bit-reproducible on CPU.
- Adam with optional cosine decay; the *justified* schedule is the linear
  KL warmup (``beta_kl`` ramps 0 -> configured value over
  ``kl_warmup_steps``), which prevents the early posterior-prior mismatch
  blow-up documented in the M1.5 history.
- Optional per-system view dropout during training (never dropping the
  last present view) to make the prior robust to incomplete observations.
- Optional global-norm gradient clipping.
- Checkpoints carry model config, train config, history, step, and
  environment metadata (versions, platform, seed, dataset identity) —
  enough to reproduce or audit a run without the surrounding shell.

No Lightning: the loop is ~60 lines and the mission requires plain torch.
"""

from __future__ import annotations

import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "galfold.training requires torch; install with "
        "`pip install galfold[torch]`"
    ) from exc

from galfold.evaluation import evaluate_systems, prepare_tensors
from galfold.models.multiview_cvae3d import (
    MultiviewCVAE3D,
    MultiviewConfig,
    training_objective,
)

__all__ = [
    "TrainConfig",
    "environment_metadata",
    "train_model",
    "save_checkpoint",
    "load_checkpoint",
]


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    steps: int = 500
    batch_size: int = 8
    lr: float = 3e-3
    beta_kl: float = 0.01
    kl_warmup_steps: int = 100
    w_spatial: float = 1.0
    w_mass: float = 1.0
    w_proj: float = 0.0
    view_dropout_p: float = 0.0
    grad_clip: Optional[float] = None
    scheduler: str = "none"  # "none" | "cosine"
    log_every: int = 25
    i0: float = 1.0          # fixed input feature scale (a priori constant)
    dtype: str = "float32"
    device: str = "cpu"

    def validate(self) -> "TrainConfig":
        if self.steps < 1 or self.batch_size < 1:
            raise ValueError("steps and batch_size must be >= 1")
        if not 0.0 <= self.view_dropout_p < 1.0:
            raise ValueError("view_dropout_p must be in [0, 1)")
        if self.scheduler not in ("none", "cosine"):
            raise ValueError("scheduler must be 'none' or 'cosine'")
        if self.i0 <= 0:
            raise ValueError("i0 must be positive")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


def environment_metadata() -> Dict[str, str]:
    """Hardware/software facts recorded with every checkpoint."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": str(os.cpu_count() or 0),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_cuda_available": str(torch.cuda.is_available()),
        "dtype_default": str(torch.get_default_dtype()),
    }


def _dtype_of(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64}[name]


def train_model(
    model: MultiviewCVAE3D,
    dataset: Dict[str, np.ndarray],
    splits: Dict[str, np.ndarray],
    config: TrainConfig,
    out_dir: Optional[str] = None,
) -> Dict:
    """Train and return ``{history, checkpoint, best_val}``.

    Validation runs at ``log_every`` steps on the full val split in
    ``prior_only`` mode (deployable path) plus a labelled
    ``posterior_assisted`` diagnostic. If ``out_dir`` is given the final
    checkpoint is written there as ``checkpoint.pt``.
    """
    cfg = config.validate()
    torch.manual_seed(cfg.seed)
    dtype = _dtype_of(cfg.dtype)
    device = torch.device(cfg.device)
    model = model.to(device=device, dtype=dtype)
    model.train()

    tensors = prepare_tensors(dataset, splits, i0=cfg.i0, dtype=dtype)
    train_t, val_t = tensors["train"], tensors["val"]
    n_train = len(train_t["target_frac"])
    if n_train < 1 or len(val_t["target_frac"]) < 1:
        raise ValueError("train and val splits must be non-empty")

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = None
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg.steps
        )
    batch_rng = np.random.default_rng(cfg.seed)
    drop_gen = torch.Generator().manual_seed(cfg.seed + 1)

    history: List[Dict] = []
    best_val_tv = math.inf
    best_val_record: Optional[Dict] = None
    t0 = time.time()

    for step in range(1, cfg.steps + 1):
        beta = cfg.beta_kl * min(1.0, step / max(1, cfg.kl_warmup_steps))
        idx = batch_rng.choice(n_train, size=min(cfg.batch_size, n_train),
                              replace=False)
        idx_t = torch.as_tensor(idx, dtype=torch.int64, device=device)
        images = train_t["images"].index_select(0, idx_t).to(device)
        mask = train_t["view_mask"].index_select(0, idx_t).to(device)
        if cfg.view_dropout_p > 0:
            drop = torch.rand(mask.shape, generator=drop_gen) < cfg.view_dropout_p
            mask = mask * (~drop).to(mask.dtype)
            # keep at least one view per system
            empty = mask.sum(dim=1) < 1
            if empty.any():
                mask[empty] = train_t["view_mask"].index_select(
                    0, idx_t[empty]
                ).to(device)
        frac = train_t["target_frac"].index_select(0, idx_t).to(device)
        summary = train_t["target_summary"].index_select(0, idx_t).to(device)
        log_mass = train_t["log_mass_true"].index_select(0, idx_t).to(device)
        clean = train_t["clean_views"].index_select(0, idx_t).to(device)

        comps, _ = training_objective(
            model, images, mask, frac, summary, log_mass,
            w_spatial=cfg.w_spatial, w_mass=cfg.w_mass, beta_kl=beta,
            w_proj=cfg.w_proj, clean_views=clean,
        )
        opt.zero_grad(set_to_none=True)
        comps["total"].backward()
        grad_norm = None
        if cfg.grad_clip is not None:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip
            ))
        opt.step()
        if sched is not None:
            sched.step()

        if step % cfg.log_every == 0 or step == cfg.steps:
            rec = {
                "step": step,
                "split": "train",
                "beta_kl": beta,
                "loss_total": float(comps["total"].detach()),
                "spatial_nll": float(comps["spatial_nll"].detach()),
                "mass_huber": float(comps["mass_huber"].detach()),
                "kl": float(comps["kl"].detach()),
                "projection_mse": float(comps["projection_mse"].detach()),
                "grad_norm": grad_norm,
                "lr": opt.param_groups[0]["lr"],
                "elapsed_s": time.time() - t0,
            }
            history.append(rec)

            prior = evaluate_systems(
                model, val_t, mode="prior_only", n_samples=4,
                seed=cfg.seed + 100 + step,
            )
            post = evaluate_systems(
                model, val_t, mode="posterior_assisted", n_samples=1,
                seed=cfg.seed + 200 + step,
            )
            vrec = {
                "step": step,
                "split": "val",
                "prior_only": prior["metrics"],
                "posterior_assisted": post["metrics"],
                "posterior_uses_target_summary": post["uses_target_summary"],
            }
            history.append(vrec)
            if prior["metrics"]["tv"] < best_val_tv:
                best_val_tv = prior["metrics"]["tv"]
                best_val_record = dict(vrec)

    checkpoint = {
        "model_state": model.state_dict(),
        "model_config": model.config.to_dict(),
        "train_config": cfg.to_dict(),
        "step": cfg.steps,
        "history": history,
        "metadata": {
            "environment": environment_metadata(),
            "dataset": {
                "n_systems": int(len(dataset["system_ids"])),
                "D": int(dataset["D"]),
                "seed": int(dataset["seed"]),
                "units": dataset["units"],
                "families": sorted(set(dataset["families"].tolist())),
            },
            "splits": {k: np.asarray(v).tolist() for k, v in splits.items()},
            "git_branch_state": "see repo status; recorded by caller if needed",
        },
    }
    result = {
        "history": history,
        "checkpoint": checkpoint,
        "best_val": best_val_record,
        "train_config": cfg.to_dict(),
    }
    if out_dir:
        save_checkpoint(checkpoint, os.path.join(out_dir, "checkpoint.pt"))
    model.train()
    return result


def save_checkpoint(checkpoint: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path: str, model: Optional[MultiviewCVAE3D] = None):
    """Load a checkpoint; optionally restore ``model`` in place.

    Returns ``(checkpoint_dict, model)``. If ``model`` is None a fresh
    ``MultiviewCVAE3D`` is constructed from the stored model config.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if model is None:
        model = MultiviewCVAE3D(MultiviewConfig.from_dict(
            ckpt["model_config"]
        ))
    model.load_state_dict(ckpt["model_state"])
    state = ckpt["model_state"]
    if state:
        first = next(iter(state.values()))
        if hasattr(first, "dtype"):
            model.to(dtype=first.dtype)
    model.eval()
    return ckpt, model
