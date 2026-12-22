"""Training loop for GALFOLD-R1: refiner only, initialiser frozen.

Why this pathway (and its trade-off, stated rather than hidden)
---------------------------------------------------------------
M1.6's own training draws ``z`` from the *posterior* ``q(z | images,
target_summary)`` and its deployable inference draws ``z`` from the *prior*
``p(z | images)``. That gap is a property of the baseline, not of R1. Here
the initialiser is frozen and ``z`` is drawn from the prior during training,
so the refiner is fitted on exactly the initial reconstructions it will see
at deployment. The mismatch that remains is the baseline's, and R1 inherits
it; the refiner cannot fix an initialiser it never trains.

Objective
---------
.. math:: L = L_volume + \\lambda_proj L_observation

* ``L_volume`` is M1.6's validated spatial term, ``spatial_nll(final_prob,
  target_frac)``: per-sample cross-entropy against the normalised target
  volume.
* ``L_observation`` is ``MultiViewOperator.observation_loss``: relative MSE
  between ``A_k(X)`` and the synthetic observation ``I_k``, i.e. between two
  intrinsic surface-mass densities on the same pixel grid through the same
  PSF.

Both are dimensionless. ``spatial_nll`` is a cross-entropy in nats per
system; ``observation_loss`` is ``mean((pred-obs)^2)/mean(obs^2)`` averaged
over present views and systems. ``lambda_proj`` is the only new weight, and
the only new term: no radial, gradient, Wasserstein, or adversarial losses
are introduced.

The mass term of the baseline (``mass_huber``) is deliberately absent: the
mass head is frozen, so it contributes no gradient with respect to the
refiner. Total-mass error is therefore *unchanged* by R1 and is reported
separately by the evaluation code — refinement is a spatial operation here,
not a mass-correction mechanism.

Precision: FP16 autocast is used only on CUDA, with a ``GradScaler``. Mass
normalisation, the softmax, projection accumulation and the loss are computed
in FP32 regardless. BF16 is not assumed: Tesla T4 has no native BF16 Tensor
Cores. On CPU the loop runs FP32, which is what the local tests exercise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

import torch
from torch import Tensor

import numpy as np

from galfold.evaluation import prepare_tensors
from galfold.models.cvae3d_torch import spatial_nll
from galfold.models.iprr import IPRRModel
from galfold.refine import MultiViewOperator

__all__ = [
    "R1TrainConfig",
    "prepare_r1_tensors",
    "train_refiner",
    "refiner_optimizer",
]


def prepare_r1_tensors(
    dataset: Dict[str, np.ndarray],
    splits: Dict[str, np.ndarray],
    *,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Dict[str, Any]]:
    """Extend :func:`galfold.evaluation.prepare_tensors` for R1.

    Adds exactly what the observation operator needs and the baseline path
    does not use, without touching the baseline helper:

    * ``observed`` — the linear synthetic observations ``(N, K, D, D)``.
      ``prepare_tensors`` stores ``log1p`` features under ``images``; a
      residual must be taken in the linear physical domain, not on
      log-features.
    * ``sigmas`` — the per-system PSF width ``(N,)`` in pixels, taken from
      the dataset rather than inferred from the images.
    * ``families`` — morphology label per system, for the family breakdown.
    """
    base = prepare_tensors(dataset, splits, dtype=dtype)
    out: Dict[str, Dict[str, Any]] = {}
    for name, ids in splits.items():
        idx = np.asarray(ids, dtype=np.int64)
        split = dict(base[name])
        split["observed"] = torch.as_tensor(
            dataset["images"][idx], dtype=dtype
        )
        split["sigmas"] = torch.as_tensor(
            dataset["psf_sigma_px"][idx], dtype=dtype
        )
        split["families"] = [str(x) for x in dataset["families"][idx]]
        split["noise_frac"] = [float(x) for x in dataset["noise_frac"][idx]]
        out[name] = split
    return out


@dataclass(frozen=True)
class R1TrainConfig:
    """Training budget and loss weighting for one R1 variant."""

    steps: int = 200
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.0
    lambda_proj: float = 1.0
    precision: str = "fp32"  # "fp32" | "fp16" (CUDA only)
    seed: int = 0
    shuffle: bool = True

    def validate(self) -> "R1TrainConfig":
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.lambda_proj < 0:
            raise ValueError("lambda_proj must be non-negative")
        if self.precision not in ("fp32", "fp16"):
            raise ValueError("precision must be 'fp32' or 'fp16'")
        return self


def refiner_optimizer(
    model: IPRRModel, config: R1TrainConfig
) -> torch.optim.Optimizer:
    """Optimiser over refiner parameters only — the initialiser is frozen."""
    params = [p for p in model.refiner.parameters() if p.requires_grad]
    if not params:
        raise ValueError("refiner has no trainable parameters")
    return torch.optim.Adam(params, lr=config.lr, weight_decay=config.weight_decay)


def _batch_indices(
    n: int, batch_size: int, generator: torch.Generator, shuffle: bool
) -> List[Tensor]:
    order = (
        torch.randperm(n, generator=generator)
        if shuffle
        else torch.arange(n)
    )
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]


def train_refiner(
    model: IPRRModel,
    tensors: Dict[str, Tensor],
    operator: MultiViewOperator,
    config: R1TrainConfig,
    *,
    sigmas: Optional[Tensor] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Train the refiner against the frozen initialiser.

    ``tensors`` is a prepared split from
    :func:`galfold.evaluation.prepare_tensors`; ``tensors["images"]`` are
    ``log1p`` features and ``tensors["observed"]`` must hold the linear
    observations used by the observation loss. Pass ``sigmas`` as the
    per-system PSF widths (``(N,)``) matching the dataset.
    """
    config = config.validate()
    if "observed" not in tensors:
        raise ValueError(
            "tensors must contain 'observed' (linear images) for the "
            "observation loss; 'images' holds log1p features only"
        )
    device = next(model.refiner.parameters()).device
    images = tensors["images"].to(device)
    observed = tensors["observed"].to(device)
    mask = tensors["view_mask"].to(device)
    target_frac = tensors["target_frac"].to(device)
    if sigmas is None:
        sigmas = torch.zeros(images.shape[0], dtype=torch.float32)
    sigmas = torch.as_tensor(sigmas, dtype=images.dtype).to(device)
    if sigmas.numel() not in (1, images.shape[0]):
        raise ValueError("sigmas must be scalar or one per system")

    optimizer = refiner_optimizer(model, config)
    use_amp = config.precision == "fp16" and device.type == "cuda"
    # torch.amp.GradScaler(device) exists only in newer releases; the CUDA
    # scaler is the compatible spelling and is a no-op when disabled.
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    generator = torch.Generator().manual_seed(config.seed)
    history: List[Dict[str, float]] = []
    model.train()

    step = 0
    while step < config.steps:
        for index in _batch_indices(
            images.shape[0], config.batch_size, generator, config.shuffle
        ):
            if step >= config.steps:
                break
            batch_images = images[index]
            batch_observed = observed[index]
            batch_mask = mask[index]
            batch_frac = target_frac[index]
            batch_sigmas = (
                sigmas if sigmas.numel() == 1 else sigmas[index]
            )
            # z is drawn from the PRIOR: the deployable pathway.
            z_gen = torch.Generator(device="cpu").manual_seed(
                config.seed + step
            )

            def closure() -> Dict[str, Tensor]:
                state = model.initial_state(
                    batch_images, batch_mask, generator=z_gen
                )
                result = model.refine(
                    state, batch_observed, operator, batch_sigmas,
                    batch_mask, keep_states=False,
                )
                prob = result["prob"].float()
                mass = result["mass"].float()
                volume = (mass.view(-1, 1, 1, 1)
                          * prob.view(-1, model.out_vox, model.out_vox,
                                      model.out_vox))
                volume = volume.float()
                loss_volume = spatial_nll(prob, batch_frac)
                loss_obs = operator.observation_loss(
                    volume.float(), batch_observed.float(),
                    batch_sigmas, view_mask=batch_mask,
                )
                total = loss_volume + config.lambda_proj * loss_obs
                return {
                    "total": total,
                    "volume": loss_volume,
                    "observation": loss_obs,
                }

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    losses = closure()
                scaler.scale(losses["total"]).backward()  # type: ignore[union-attr]
                scaler.step(optimizer)  # type: ignore[union-attr]
                scaler.update()  # type: ignore[union-attr]
            else:
                losses = closure()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.refiner.parameters() if p.requires_grad],
                    max_norm=5.0,
                )
                optimizer.step()
            record = {
                "step": float(step),
                "total": float(losses["total"].detach()),
                "volume": float(losses["volume"].detach()),
                "observation": float(losses["observation"].detach()),
            }
            history.append(record)
            if log is not None and (step % 25 == 0 or step == config.steps - 1):
                log(
                    f"step {step:4d} total={record['total']:.5f} "
                    f"volume={record['volume']:.5f} "
                    f"observation={record['observation']:.5f}"
                )
            step += 1
    return {
        "config": asdict(config),
        "iterations": model.iterations,
        "refiner_parameters": model.refiner_parameter_count(),
        "history": history,
        "final": history[-1] if history else {},
        "precision_used": "fp16" if use_amp else "fp32",
    }
