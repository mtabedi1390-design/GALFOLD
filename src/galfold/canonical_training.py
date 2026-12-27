"""Canonical Cohort-128 -> ``GCBPUModel`` training pipeline (Version 1).

This module is the implementation that Mission 4 specified and could not execute: one
path from the official canonical dataset to the Version 1 model, with explicit
configuration, honest batching, verification-only evaluation and atomic, checked
checkpoints.

What it refuses to do (each refusal is deliberate and tested):

* it never reads the ``test`` partition - the batcher raises before touching it;
* it never enables the projection term - ``lambda_proj`` must be zero and the adapter
  guard stays fail-closed;
* it never interprets intensity as mass - only normalised images enter the model and the
  target is the stored in-domain mass cube;
* it never steps an optimiser unless the caller explicitly authorises a run
  (``TrainConfig.authorize_run``), which is what keeps a "verification" session from
  becoming a training session by accident;
* it never resumes from a checkpoint whose scientific contract differs from the current
  one - a mismatch raises instead of silently loading.

Mass convention: the objective works on the natural logarithm of the in-domain stellar
mass and inverts with ``exp``; ``10**log_mass`` would be a factor of ~1e24 wrong and is
never used.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from galfold import cohort_contract as CC
from galfold.canonical_adapter import to_gcbpu_inputs
from galfold.gcbpu import (
    GCBPUConfig,
    GCBPUModel,
    mass_log_normal_nll,
    shape_loss,
    total_mass_log_sigma,
)

__all__ = [
    "SCHEMA",
    "CHECKPOINT_SCHEMA",
    "ALLOWED_PARTITIONS",
    "V1_MODEL_CONFIG",
    "PipelineError",
    "AuthorizationError",
    "CheckpointMismatch",
    "PartitionViolation",
    "TrainConfig",
    "Batch",
    "CanonicalBatcher",
    "v1_model_config",
    "v1_objective",
    "model_parameter_checksum",
    "rng_state",
    "set_rng_state",
    "dataset_fingerprint",
    "repo_sha",
    "adapter_sha256",
    "build_provenance",
    "save_checkpoint",
    "load_checkpoint",
    "EarlyStopping",
    "lr_scale",
    "Trainer",
    "evaluate_partition",
    "ConstantMassBaseline",
    "BandSumBaseline",
    "shuffled_target_control",
    "permuted_camera_control",
]

SCHEMA = "galfold.canonical_training/v1"
CHECKPOINT_SCHEMA = "galfold.canonical_training.checkpoint/v1"

#: Only these partitions may be read by the pipeline. ``test`` is deliberately absent.
ALLOWED_PARTITIONS: Tuple[str, ...] = ("train", "val")

#: The explicit Version 1 model configuration. Every field is pinned so that a run can
#: never inherit the 32^3 / 32 px / 1 channel research defaults.
V1_MODEL_CONFIG: Dict[str, Any] = {
    "out_vox": CC.TARGET_CONTRACT.n_vox,
    "image_size": 100,
    "image_channels": 2 * len(CC.BANDS),
    "width": 24,
    "fusion_channels": 32,
    "decoder_blocks": 2,
    "radial_bins": 8,
    "uncertainty": True,
    "uncertainty_outputs": "total_mass",
    "lambda_mass": 1.0,
    "lambda_proj": 0.0,
}

#: Contract-critical provenance fields. A checkpoint disagreeing on any of these is
#: refused; the repository SHA is reported but does not block a reload on its own.
#: Identity keys that are never relaxed, even when ``strict_contract=False``. The model
#: family's parameter shapes do not depend on ``out_vox`` (the decoder is sampled at the
#: target grid's coordinates), so a 64^3 checkpoint *fits* a 128^3 model's state dict
#: perfectly. Provenance is therefore the only thing that distinguishes them, and it must
#: not be relaxable: relaxing it would be exactly the silent cross-contract load this
#: project forbids.
CORE_CONTRACT_KEYS: Tuple[str, ...] = (
    "dataset",
    "split_membership_sha256",
    "dataset_fingerprint",
    "target_contract",
    "model_out_vox",
    "data_contract",
    "model_config",
)

CONTRACT_KEYS: Tuple[str, ...] = (
    "dataset",
    "split_membership_sha256",
    "dataset_fingerprint",
    "normalization_version",
    "data_contract",
    "view_contract",
    "target_contract",
    "adapter_sha256",
    "model_config",
)


class PipelineError(RuntimeError):
    """Any refusal raised by the canonical pipeline."""


class AuthorizationError(PipelineError):
    """Raised when an optimiser step is requested without explicit authorisation."""


class CheckpointMismatch(PipelineError):
    """Raised when a checkpoint does not describe the current scientific contract."""


class PartitionViolation(PipelineError):
    """Raised when code tries to touch a partition this pipeline may not read."""


# --------------------------------------------------------------------------- model
def model_config_for(target: CC.TargetContract, **overrides: Any) -> GCBPUConfig:
    """The Version 1 model configuration bound to one approved target contract.

    The architecture is unchanged; the only thing the target selects is ``out_vox``. The
    target must be an approved contract version, so a free-form ``n_vox`` cannot be used to
    smuggle an unaudited grid into the model.
    """
    if target.version not in CC.SUPPORTED_TARGETS:
        raise PipelineError(f"target contract {target.version!r} is not approved")
    fields = dict(V1_MODEL_CONFIG)
    unknown = set(overrides) - set(fields)
    if unknown:
        raise PipelineError(f"unknown model configuration override(s): {sorted(unknown)}")
    fields.update(overrides)
    if "out_vox" in overrides and int(overrides["out_vox"]) != target.n_vox:
        raise PipelineError(f"out_vox must be {target.n_vox} for {target.version}, "
                            f"got {overrides['out_vox']}")
    fields["out_vox"] = target.n_vox
    config = GCBPUConfig(**fields).validate()
    if config.out_vox != target.n_vox:
        raise PipelineError(f"out_vox must be {target.n_vox} for {target.version}, "
                            f"got {config.out_vox}")
    if config.image_size != 100:
        raise PipelineError(
            f"image_size must be 100 for the stored planes, got {config.image_size}")
    if config.image_channels != 2 * len(CC.BANDS):
        raise PipelineError(f"image_channels must be {2 * len(CC.BANDS)}, "
                            f"got {config.image_channels}")
    if config.uncertainty_outputs != "total_mass":
        raise PipelineError("Version 1 supervises the total-mass uncertainty only")
    if config.lambda_proj != 0.0:
        raise PipelineError("Version 1 must not enable the unverified projection term")
    return config


def v1_model_config(**overrides: Any) -> GCBPUConfig:
    """The 64^3 Version 1 configuration (unchanged default, Cohort-128 and Full-DR2 64^3)."""
    return model_config_for(CC.TARGET_CONTRACT, **overrides)


# ---------------------------------------------------------------------- train config
@dataclass(frozen=True)
class TrainConfig:
    """Provisional optimisation configuration (Mission 4, doc 07).

    ``authorize_run`` is the only guard between a verification session and a training
    run: :meth:`Trainer.fit` refuses to start unless it is true.
    """

    batch_size: int = 2
    grad_accum: int = 8
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    epochs: int = 200
    warmup_updates: int = 200
    clip_grad_norm: float = 1.0
    patience: int = 25
    min_delta: float = 1e-3
    eval_every_updates: int = 25
    checkpoint_every_updates: int = 50
    seed: int = 2027
    device: str = "cpu"
    dtype: str = "float32"
    max_updates: Optional[int] = None
    limit_train_galaxies: Optional[int] = None
    limit_val_galaxies: Optional[int] = None
    authorize_run: bool = False

    def validate(self) -> "TrainConfig":
        for name in ("batch_size", "grad_accum", "epochs", "patience", "eval_every_updates",
                     "checkpoint_every_updates"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise PipelineError(f"{name} must be a positive integer, got {value!r}")
        if not (0.0 < self.lr):
            raise PipelineError(f"lr must be positive, got {self.lr}")
        if not (0.0 <= self.min_lr <= self.lr):
            raise PipelineError(f"min_lr must lie in [0, lr], got {self.min_lr}")
        if self.weight_decay < 0:
            raise PipelineError("weight_decay must be non-negative")
        if self.warmup_updates < 0:
            raise PipelineError("warmup_updates must be non-negative")
        if self.clip_grad_norm is not None and self.clip_grad_norm <= 0:
            raise PipelineError("clip_grad_norm must be positive or None")
        if self.max_updates is not None and self.max_updates < 0:
            raise PipelineError("max_updates must be non-negative or None")
        if self.limit_train_galaxies is not None and self.limit_train_galaxies < 1:
            raise PipelineError("limit_train_galaxies must be >= 1 or None")
        if self.limit_val_galaxies is not None and self.limit_val_galaxies < 1:
            raise PipelineError("limit_val_galaxies must be >= 1 or None")
        if self.dtype not in ("float32", "float64"):
            raise PipelineError(f"unsupported dtype {self.dtype!r}")
        return self

    def as_dict(self) -> Dict[str, Any]:
        return {
            "batch_size": self.batch_size, "grad_accum": self.grad_accum, "lr": self.lr,
            "min_lr": self.min_lr, "weight_decay": self.weight_decay,
            "betas": [self.beta1, self.beta2], "epochs": self.epochs,
            "warmup_updates": self.warmup_updates, "clip_grad_norm": self.clip_grad_norm,
            "patience": self.patience, "min_delta": self.min_delta,
            "eval_every_updates": self.eval_every_updates,
            "checkpoint_every_updates": self.checkpoint_every_updates,
            "seed": self.seed, "device": self.device, "dtype": self.dtype,
            "max_updates": self.max_updates,
            "limit_train_galaxies": self.limit_train_galaxies,
            "limit_val_galaxies": self.limit_val_galaxies,
            "authorize_run": self.authorize_run,
        }


# --------------------------------------------------------------------------- batching
@dataclass
class Batch:
    """One micro-batch: model inputs, targets and the metadata that travels with them."""

    images: torch.Tensor                 # (B, K, 2C, H, W)
    cameras: Sequence[Any]               # K cameras, one per view, shared by the batch
    available: torch.Tensor              # (B, K) bool
    target_prob: torch.Tensor            # (B, 1, N, N, N) unit sum
    target_log_mass: torch.Tensor        # (B,) natural log Msun
    galaxy_ids: Tuple[int, ...]
    partitions: Tuple[str, ...]
    retention: torch.Tensor              # (B,) in-domain mass fraction
    band_flux: torch.Tensor              # (B, C) mean normalised flux per band
    metadata: List[Dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.galaxy_ids)


class CanonicalBatcher:
    """Deterministic, partition-guarded batching over the canonical dataset.

    The batcher is the only component that reads samples, so it is the right place to
    enforce which partitions may be read. Order is a pure function of ``(seed, epoch,
    partition)``, and the final batch of an epoch may be short -- it is yielded as-is and
    never dropped.
    """

    def __init__(self, dataset: Any, model_config: GCBPUConfig, batch_size: int,
                 partition: str = "train", seed: int = 2027, epoch: int = 0,
                 limit: Optional[int] = None):
        if partition not in ALLOWED_PARTITIONS:
            raise PartitionViolation(
                f"partition {partition!r} may not be read by the canonical pipeline; "
                f"allowed partitions are {ALLOWED_PARTITIONS}. The test partition is "
                f"reserved for the owner-authorised evaluation.")
        if batch_size < 1:
            raise PipelineError(f"batch_size must be positive, got {batch_size}")
        ids = [int(i) for i in dataset.split.partitions[partition]]
        if limit is not None:
            if limit < 1:
                raise PipelineError("limit must be >= 1 or None")
            ids = ids[:limit]
        if not ids:
            raise PipelineError(f"partition {partition!r} is empty; nothing to batch")
        self.dataset = dataset
        self.model_config = model_config
        self.batch_size = int(batch_size)
        self.partition = partition
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.galaxy_ids = ids

    # -- ordering ---------------------------------------------------------
    def order(self) -> List[int]:
        rng = np.random.default_rng([self.seed, self.epoch, zlib.crc32(self.partition.encode())])
        return [self.galaxy_ids[i] for i in rng.permutation(len(self.galaxy_ids))]

    def __len__(self) -> int:
        return math.ceil(len(self.galaxy_ids) / self.batch_size)

    # -- construction -----------------------------------------------------
    def build(self, galaxy_ids: Sequence[int]) -> Batch:
        samples = [self.dataset.load(int(gid), partition=self.partition) for gid in galaxy_ids]
        converted = [to_gcbpu_inputs(sample, self.dataset, self.model_config) for sample in samples]
        images = np.stack([item["images"][0] for item in converted], axis=0)
        target_prob = np.stack([item["target_prob"][0] for item in converted], axis=0)
        log_mass = np.array([item["target_log_mass"][0] for item in converted], dtype=np.float64)
        band_flux = np.stack([item["images"][0][:, :len(CC.BANDS)].mean(axis=(2, 3)).sum(axis=0)
                              for item in converted], axis=0)
        retention = np.array([_retention(item["metadata"]) for item in converted],
                             dtype=np.float64)
        return Batch(
            images=torch.as_tensor(images, dtype=torch.float32),
            cameras=converted[0]["cameras"],
            available=torch.as_tensor(np.stack([c["available"][0] for c in converted])),
            target_prob=torch.as_tensor(target_prob, dtype=torch.float32),
            target_log_mass=torch.as_tensor(log_mass, dtype=torch.float64),
            galaxy_ids=tuple(int(g) for g in galaxy_ids),
            partitions=tuple(self.partition for _ in galaxy_ids),
            retention=torch.as_tensor(retention, dtype=torch.float64),
            band_flux=torch.as_tensor(band_flux, dtype=torch.float32),
            metadata=[item["metadata"] for item in converted],
        )

    def batches(self) -> Iterator[Batch]:
        order = self.order()
        for start in range(0, len(order), self.batch_size):
            yield self.build(order[start:start + self.batch_size])

    def windows(self, grad_accum: int) -> Iterator[Tuple[int, List[Batch]]]:
        """Group micro-batches into accumulation windows.

        The last window may hold fewer than ``grad_accum`` micro-batches; every
        micro-batch is used exactly once. The loss of each micro-batch is divided by the
        *number of micro-batches actually in its window*, so a short final window is not
        under-weighted relative to the others.
        """
        if grad_accum < 1:
            raise PipelineError(f"grad_accum must be positive, got {grad_accum}")
        window: List[Batch] = []
        index = 0
        for batch in self.batches():
            window.append(batch)
            if len(window) == grad_accum:
                yield index, window
                index += 1
                window = []
        if window:
            yield index, window


def _retention(metadata: Dict[str, Any]) -> float:
    """In-domain mass fraction, from the diagnostics block or the adapter's flat key."""
    diagnostics = metadata.get("target_diagnostics") or {}
    fraction = diagnostics.get("out_of_domain_fraction")
    if fraction is None:
        fraction = metadata.get("out_of_domain_fraction")
    if fraction is None:
        return float("nan")
    return float(1.0 - float(fraction))


# ------------------------------------------------------------------------ objective
def v1_objective(outputs: Dict[str, torch.Tensor], batch: Batch,
                 config: GCBPUConfig) -> Dict[str, torch.Tensor]:
    """``L = L_shape + lambda_M * L_mass`` with a single supervised uncertainty.

    The uncertainty that enters ``L_mass`` is the total in-domain mass log-sigma, taken
    through :func:`galfold.gcbpu.total_mass_log_sigma` so the layout cannot be
    mis-indexed. ``lambda_proj`` must be zero: the projection operator is unverified and
    the delivered maps are attenuated intensity on a partially covered field.
    """
    if float(config.lambda_proj) != 0.0:
        raise PipelineError(
            "the canonical pipeline refuses lambda_proj != 0: the projection operator is "
            "unverified against any observation and per-view coverage is 86-91 %")
    device = outputs["prob"].device
    target_prob = batch.target_prob.to(device=device, dtype=torch.float32)
    target_log_mass = batch.target_log_mass.to(device=device, dtype=torch.float64)
    shape = shape_loss(outputs["prob"], target_prob)
    if "log_sigma" in outputs:
        sigma = total_mass_log_sigma(outputs["log_sigma"], config.radial_bins)
        mass = mass_log_normal_nll(outputs["log_mass"], target_log_mass, sigma)
    else:
        resid = outputs["log_mass"].double() - target_log_mass
        mass = (0.5 * resid ** 2).mean()
        sigma = None
    total = shape + float(config.lambda_mass) * mass
    if not torch.isfinite(total):
        raise PipelineError("objective is not finite; refusing to continue")
    return {"shape": shape, "mass": mass, "total": total, "sigma": sigma}


# --------------------------------------------------------------------- provenance
def model_parameter_checksum(model: torch.nn.Module) -> str:
    """SHA-256 over every parameter's name, shape, dtype and bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(array.dtype.str.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def rng_state() -> Dict[str, Any]:
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def set_rng_state(state: Dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def dataset_fingerprint(dataset: Any) -> Dict[str, str]:
    """Identify the dataset by its manifest bytes where possible, by content otherwise."""
    root = getattr(dataset, "root", None)
    manifest_path = Path(root) / "dataset_manifest.json" if root is not None else None
    if manifest_path is not None and manifest_path.exists():
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        source = "dataset_manifest.json"
    else:
        payload = json.dumps(getattr(dataset, "manifest", {}), sort_keys=True,
                             separators=(",", ":"))
        digest = hashlib.sha256(payload.encode()).hexdigest()
        source = "manifest-dict"
    return {"sha256": digest, "source": source}


def repo_sha() -> Optional[str]:
    """The repository SHA, from the environment if set, else from git."""
    env = os.environ.get("GALFOLD_REPO_SHA")
    if env:
        return env
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, cwd=Path(__file__).resolve().parents[2])
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and len(sha) == 40 else None


def adapter_sha256() -> str:
    path = Path(__file__).with_name("canonical_adapter.py")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_provenance(dataset: Any, model_config: GCBPUConfig,
                     repo: Optional[str] = None) -> Dict[str, Any]:
    """Everything a checkpoint must know about the science that produced it."""
    from galfold.canonical_adapter import mass_convention

    normalization = getattr(dataset, "normalization", None)
    fingerprint = dataset_fingerprint(dataset)
    contract = getattr(dataset, "contract", None)
    data_contract = (contract.data_contract_version if contract is not None
                     else CC.DATA_CONTRACT_VERSION)
    split_sha = (getattr(dataset, "split_sha", None)
                 or (contract.split_sha256 if contract is not None else CC.SPLIT_SHA256))
    target = getattr(contract, "target", CC.TARGET_CONTRACT)
    return {
        "dataset": getattr(contract, "name", "cohort128"),
        "dataset_contract": (contract.as_dict() if contract is not None else None),
        "split_membership_sha256": split_sha,
        "dataset_fingerprint": fingerprint["sha256"],
        "dataset_fingerprint_source": fingerprint["source"],
        "normalization_version": getattr(normalization, "version", None),
        "normalization_source_split_sha256": getattr(normalization, "source_split_sha256", None),
        "data_contract": data_contract,
        "view_contract": CC.VIEW_CONTRACT_VERSION,
        "target_contract": target.version,
        "target_extent_kpc": target.extent_kpc,
        "target_n_vox": target.n_vox,
        "target_voxel_kpc": target.voxel_kpc,
        "target_unit": target.unit,
        "model_out_vox": int(getattr(model_config, "out_vox", 0)),
        "model_config": model_config.to_dict(),
        "adapter_sha256": adapter_sha256(),
        "mass_convention": mass_convention(),
        "repo_sha": repo if repo is not None else repo_sha(),
        "generated_utc": _utc_now(),
    }


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# -------------------------------------------------------------------- checkpointing
def save_checkpoint(path: Path | str, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler: Optional[Any], trainer_state: Dict[str, Any],
                    provenance: Dict[str, Any]) -> Path:
    """Atomically write a checkpoint.

    The payload is written to a sibling temporary file and moved into place with
    ``os.replace``, so a crash can leave either the previous checkpoint or the new one,
    never a truncated file under the real name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": CHECKPOINT_SCHEMA,
        "provenance": provenance,
        "model": {"config": provenance.get("model_config"),
                  "state_dict": model.state_dict()},
        "parameter_checksum": model_parameter_checksum(model),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": rng_state(),
        "trainer": trainer_state,
    }
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def _torch_load(path: Path) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch without the weights_only kwarg
        return torch.load(path, map_location="cpu")


def load_checkpoint(path: Path | str, model: torch.nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler: Optional[Any] = None,
                    expected: Optional[Dict[str, Any]] = None,
                    strict_contract: bool = True) -> Dict[str, Any]:
    """Load a checkpoint after checking that it describes the current contract."""
    path = Path(path)
    if not path.exists():
        raise CheckpointMismatch(f"checkpoint not found: {path}")
    payload = _torch_load(path)
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise CheckpointMismatch(f"unexpected checkpoint schema {payload.get('schema')!r}")
    provenance = payload.get("provenance") or {}
    warnings: List[str] = []
    if expected is not None:
        mismatches = {key: {"checkpoint": provenance.get(key), "expected": expected.get(key)}
                      for key in CONTRACT_KEYS
                      if provenance.get(key) != expected.get(key)}
        core = sorted(key for key in mismatches if key in CORE_CONTRACT_KEYS)
        if core:
            raise CheckpointMismatch(
                "checkpoint does not describe the current scientific contract: "
                + ", ".join(core))
        if mismatches and strict_contract:
            raise CheckpointMismatch(
                "checkpoint does not describe the current scientific contract: "
                + ", ".join(sorted(mismatches)))
        if provenance.get("repo_sha") != expected.get("repo_sha"):
            warnings.append(
                f"repository SHA differs (checkpoint {provenance.get('repo_sha')}, "
                f"now {expected.get('repo_sha')}); the code may have changed")
    model.load_state_dict(payload["model"]["state_dict"])
    checksum = model_parameter_checksum(model)
    if payload.get("parameter_checksum") != checksum:
        raise CheckpointMismatch("parameter checksum does not match the loaded weights")
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if payload.get("rng"):
        set_rng_state(payload["rng"])
    return {"trainer": payload.get("trainer", {}), "provenance": provenance,
            "warnings": warnings, "parameter_checksum": checksum}


# ----------------------------------------------------------------- early stopping
@dataclass
class EarlyStopping:
    patience: int = 25
    min_delta: float = 1e-3
    best: Optional[float] = None
    bad_epochs: int = 0
    improved: bool = False

    def update(self, value: float) -> bool:
        """Record a validation metric (lower is better); return True if it improved."""
        if not math.isfinite(value):
            self.improved = False
            return False
        if self.best is None or value < self.best - self.min_delta:
            self.best = float(value)
            self.bad_epochs = 0
            self.improved = True
        else:
            self.bad_epochs += 1
            self.improved = False
        return self.improved

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience

    def state_dict(self) -> Dict[str, Any]:
        return {"patience": self.patience, "min_delta": self.min_delta,
                "best": self.best, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.patience = int(state.get("patience", self.patience))
        self.min_delta = float(state.get("min_delta", self.min_delta))
        self.best = state.get("best")
        self.bad_epochs = int(state.get("bad_epochs", 0))


def lr_scale(update: int, warmup_updates: int, total_updates: int,
             min_ratio: float = 0.1) -> float:
    """Linear warm-up then cosine decay, as a function of the optimizer-update index."""
    if update < 0:
        raise PipelineError("update index must be non-negative")
    if warmup_updates > 0 and update < warmup_updates:
        return (update + 1) / float(warmup_updates)
    span = max(1, total_updates - warmup_updates)
    progress = min(1.0, (update - warmup_updates) / span)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


# ------------------------------------------------------------------------ evaluation
def _metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [row for row in rows if row.get("log_mass_pred") is not None]
    if not rows:
        return {"n": 0}
    errors = np.array([abs(r["log_mass_pred"] - r["log_mass_true"]) for r in rows], dtype=float)
    masses = np.array([math.exp(r["log_mass_true"]) for r in rows], dtype=float)
    weights = masses / masses.sum() if masses.sum() > 0 else np.full(len(rows), 1 / len(rows))
    result: Dict[str, Any] = {
        "n": len(rows),
        "median_abs_log_mass_error": float(np.median(errors)),
        "mass_weighted_abs_log_mass_error": float(float(np.sum(weights * errors))),
        "max_abs_log_mass_error": float(errors.max()),
        "median_relative_mass_error": float(np.median(
            [abs(math.exp(r["log_mass_pred"] - r["log_mass_true"]) - 1.0) for r in rows])),
        "retention_strata": _strata(rows),
    }
    sigmas = [r["sigma_total"] for r in rows if r.get("sigma_total") is not None]
    if sigmas:
        covered = [abs(r["log_mass_pred"] - r["log_mass_true"]) <= r["sigma_total"]
                   for r in rows if r.get("sigma_total") is not None]
        result["mean_sigma_total"] = float(np.mean(np.exp(sigmas)))
        result["coverage_1sigma"] = float(np.mean(covered))
    shapes = [r["shape_tv"] for r in rows if r.get("shape_tv") is not None]
    if shapes:
        result["median_shape_tv"] = float(np.median(shapes))
    return result


def _strata(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, keep in (("retention_ge_95pct", lambda r: r["retention"] >= 0.95),
                       ("retention_90_95pct", lambda r: 0.90 <= r["retention"] < 0.95),
                       ("retention_lt_90pct", lambda r: r["retention"] < 0.90)):
        keep_rows = [r for r in rows if r.get("retention") is not None and keep(r)]
        if not keep_rows:
            out[name] = {"n": 0}
            continue
        values = [abs(r["log_mass_pred"] - r["log_mass_true"]) for r in keep_rows]
        out[name] = {"n": len(keep_rows), "median_abs_log_mass_error": float(np.median(values))}
    return out


def evaluate_partition(model: torch.nn.Module, dataset: Any, model_config: GCBPUConfig,
                       partition: str = "val", batch_size: int = 2, seed: int = 2027,
                       limit: Optional[int] = None) -> Dict[str, Any]:
    """Per-galaxy metrics on one allowed partition, with no gradient and no update."""
    batcher = CanonicalBatcher(dataset, model_config, batch_size, partition=partition,
                               seed=seed, epoch=0, limit=limit)
    rows: List[Dict[str, Any]] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for batch in batcher.batches():
                outputs = model(batch.images, batch.cameras, batch.available)
                sigma = (total_mass_log_sigma(outputs["log_sigma"], model_config.radial_bins)
                         if "log_sigma" in outputs else None)
                for i, galaxy_id in enumerate(batch.galaxy_ids):
                    truth = float(batch.target_log_mass[i])
                    prediction = float(outputs["log_mass"][i])
                    prob = outputs["prob"][i].reshape(1, -1)
                    target = batch.target_prob[i].reshape(1, -1)
                    tv = float(0.5 * (prob - target).abs().sum())
                    rows.append({
                        "galaxy_id": int(galaxy_id),
                        "log_mass_true": truth,
                        "log_mass_pred": prediction,
                        "sigma_total": float(sigma[i]) if sigma is not None else None,
                        "retention": float(batch.retention[i]),
                        "shape_tv": tv,
                        "within_1sigma": (abs(prediction - truth) <= float(sigma[i])
                                          if sigma is not None else None),
                    })
    finally:
        if was_training:
            model.train()
    return {"partition": partition, "per_galaxy": rows, "aggregate": _metrics(rows)}


# ---------------------------------------------------------------------- baselines
class ConstantMassBaseline:
    """Predict the training-set median in-domain mass for every galaxy."""

    name = "constant_mass"

    def __init__(self) -> None:
        self.log_mass: Optional[float] = None
        self.n_fit = 0

    def fit(self, dataset: Any, limit: Optional[int] = None,
            model_config: Optional[GCBPUConfig] = None) -> "ConstantMassBaseline":
        masses: List[float] = []
        batcher = CanonicalBatcher(dataset, model_config or v1_model_config(), batch_size=4,
                                   partition="train", limit=limit)
        for batch in batcher.batches():
            masses.extend(np.exp(batch.target_log_mass.numpy()).tolist())
        if not masses:
            raise PipelineError("constant-mass baseline needs at least one training galaxy")
        self.log_mass = float(np.log(np.median(masses)))
        self.n_fit = len(masses)
        return self

    def predict(self, batch: Batch) -> torch.Tensor:
        if self.log_mass is None:
            raise PipelineError("baseline is not fitted")
        return torch.full((len(batch),), self.log_mass, dtype=torch.float64)

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "log_mass": self.log_mass, "n_fit": self.n_fit}


class BandSumBaseline:
    """Log-linear regression from per-band total flux to log in-domain mass.

    Deliberately crude: it is the null hypothesis that the images carry a monotone mass
    signal a linear map can extract. Features are the mean normalised flux per band,
    summed over the five views; the fit is ordinary least squares in log space with an
    intercept, computed on training galaxies only.
    """

    name = "band_sum"

    def __init__(self, ridge: float = 1e-6) -> None:
        self.ridge = float(ridge)
        self.coefficients: Optional[np.ndarray] = None
        self.n_fit = 0

    @staticmethod
    def features(batch: Batch) -> np.ndarray:
        return batch.band_flux.double().numpy()

    def fit(self, dataset: Any, limit: Optional[int] = None,
            model_config: Optional[GCBPUConfig] = None) -> "BandSumBaseline":
        batcher = CanonicalBatcher(dataset, model_config or v1_model_config(), batch_size=4,
                                   partition="train", limit=limit)
        features, targets = [], []
        for batch in batcher.batches():
            features.append(self.features(batch))
            targets.append(batch.target_log_mass.numpy())
        if not features:
            raise PipelineError("band-sum baseline needs at least one training galaxy")
        x = np.concatenate(features, axis=0)
        y = np.concatenate(targets, axis=0)
        design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
        gram = design.T @ design + self.ridge * np.eye(design.shape[1])
        self.coefficients = np.linalg.solve(gram, design.T @ y)
        self.n_fit = int(x.shape[0])
        return self

    def predict(self, batch: Batch) -> torch.Tensor:
        if self.coefficients is None:
            raise PipelineError("baseline is not fitted")
        design = np.concatenate([self.features(batch), np.ones((len(batch), 1))], axis=1)
        return torch.as_tensor(design @ self.coefficients, dtype=torch.float64)

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "coefficients": (None if self.coefficients is None
                                                    else self.coefficients.tolist()),
                "n_fit": self.n_fit}


def shuffled_target_control(batch: Batch, seed: int = 2027) -> torch.Tensor:
    """Targets of the same batch, permuted: a control that must destroy image-target pairing."""
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(len(batch), generator=generator)
    if len(batch) > 1 and torch.equal(order, torch.arange(len(batch))):
        order = torch.roll(order, 1)
    return batch.target_prob[order]


def permuted_camera_control(cameras: Sequence[Any], seed: int = 2027) -> List[Any]:
    """The same cameras in a rotated order: geometry no longer matches the view order."""
    if len(cameras) < 2:
        return list(cameras)
    shift = 1 + (int(seed) % (len(cameras) - 1))
    return list(cameras[shift:]) + list(cameras[:shift])


# --------------------------------------------------------------------------- trainer
class Trainer:
    """One training engine: batches, objective, validation, early stopping, checkpoints.

    Verification without training is a first-class use: construct the trainer, call
    :meth:`verify_batch` to exercise forward/backward, and inspect gradients. Only
    :meth:`fit` performs optimizer updates, and only when ``authorize_run`` is true.
    """

    def __init__(self, model: GCBPUModel, dataset: Any, model_config: GCBPUConfig,
                 train_config: TrainConfig, out_dir: Optional[Path | str] = None,
                 step_fn: Optional[Callable[[], None]] = None, repo: Optional[str] = None):
        self.model = model
        self.dataset = dataset
        self.model_config = model_config
        self.train_config = train_config.validate()
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.step_fn = step_fn
        self.device = torch.device(self.train_config.device)
        # Move the model once, here. Nothing else may silently decide a device, and a
        # training run on a GPU never falls back to CPU without saying so.
        self.model.to(self.device)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=train_config.lr,
            betas=(train_config.beta1, train_config.beta2),
            weight_decay=train_config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda update: lr_scale(
                update, train_config.warmup_updates,
                self._planned_updates(),
                min_ratio=train_config.min_lr / train_config.lr))
        self.early = EarlyStopping(patience=train_config.patience,
                                   min_delta=train_config.min_delta)
        self.counters = {"epoch": 0, "update": 0, "micro_batches": 0,
                         "optimizer_steps": 0, "scheduler_steps": 0}
        self.history: List[Dict[str, Any]] = []
        self.provenance = build_provenance(dataset, model_config, repo=repo)

    # -- device -----------------------------------------------------------
    def to_device(self, batch: Batch) -> Batch:
        """Copy a batch's tensors to the configured device (metadata stays host-side)."""
        import dataclasses

        return dataclasses.replace(
            batch,
            images=batch.images.to(self.device),
            available=batch.available.to(self.device),
            target_prob=batch.target_prob.to(self.device),
            target_log_mass=batch.target_log_mass.to(self.device),
            retention=batch.retention.to(self.device),
            band_flux=batch.band_flux.to(self.device),
        )

    # -- planning ---------------------------------------------------------
    def train_batcher(self, epoch: int = 0) -> CanonicalBatcher:
        return CanonicalBatcher(
            self.dataset, self.model_config, self.train_config.batch_size,
            partition="train", seed=self.train_config.seed, epoch=epoch,
            limit=self.train_config.limit_train_galaxies)

    def _batches_per_epoch(self) -> int:
        return len(self.train_batcher(epoch=0))

    def _planned_updates(self) -> int:
        windows = math.ceil(self._batches_per_epoch() / self.train_config.grad_accum)
        planned = windows * self.train_config.epochs
        if self.train_config.max_updates is not None:
            planned = min(planned, self.train_config.max_updates)
        return max(1, planned)

    # -- verification (no update) ----------------------------------------
    def verify_batch(self, partition: str = "train") -> Dict[str, Any]:
        """Forward + backward on one batch; never steps, and proves the weights are intact."""
        before = model_parameter_checksum(self.model)
        batcher = CanonicalBatcher(self.dataset, self.model_config,
                                   self.train_config.batch_size, partition=partition,
                                   seed=self.train_config.seed, epoch=0,
                                   limit=self.train_config.limit_train_galaxies)
        batch = self.to_device(next(iter(batcher.batches())))
        import time
        started = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(batch.images, batch.cameras, batch.available)
        losses = v1_objective(outputs, batch, self.model_config)
        losses["total"].backward()
        grads = {name: parameter.grad for name, parameter in self.model.named_parameters()}
        missing = [name for name, grad in grads.items() if grad is None]
        norms = {name: float(grad.norm()) for name, grad in grads.items() if grad is not None}
        after = model_parameter_checksum(self.model)
        if before != after:
            raise PipelineError("verification changed the weights; gradients must not update them")
        self.optimizer.zero_grad(set_to_none=True)
        return {
            "partition": partition,
            "galaxy_ids": list(batch.galaxy_ids),
            "shape": float(losses["shape"].detach()),
            "mass": float(losses["mass"].detach()),
            "total": float(losses["total"].detach()),
            "seconds": round(time.perf_counter() - started, 3),
            "parameters_with_gradient": len(norms),
            "parameters_without_gradient": missing,
            "gradient_norm_total": float(math.sqrt(sum(v * v for v in norms.values()))),
            "parameter_checksum_before": before,
            "parameter_checksum_after": after,
            "weights_unchanged": before == after,
        }

    def checksum(self) -> str:
        return model_parameter_checksum(self.model)

    # -- evaluation -------------------------------------------------------
    def evaluate(self, partition: str = "val", limit: Optional[int] = None) -> Dict[str, Any]:
        return evaluate_partition(self.model, self.dataset, self.model_config,
                                  partition=partition,
                                  batch_size=self.train_config.batch_size,
                                  seed=self.train_config.seed, limit=limit)

    # -- training ---------------------------------------------------------
    def fit(self, resume_from: Optional[Path | str] = None,
            max_updates: Optional[int] = None) -> Dict[str, Any]:
        """Run the training loop. Refuses to start without ``authorize_run``."""
        cfg = self.train_config
        if not cfg.authorize_run:
            raise AuthorizationError(
                "Trainer.fit() requires TrainConfig(authorize_run=True). Verification "
                "sessions must use verify_batch()/evaluate(), which never update weights.")
        limit = cfg.max_updates if max_updates is None else max_updates
        if limit is not None and limit < 0:
            raise PipelineError("max_updates must be non-negative")
        start_epoch = self.counters["epoch"]
        if resume_from is not None:
            state = load_checkpoint(resume_from, self.model, self.optimizer, self.scheduler,
                                    expected=self.provenance)
            self.counters.update(state["trainer"].get("counters", {}))
            self.early.load_state_dict(state["trainer"].get("early_stopping", {}))
            self.history = list(state["trainer"].get("history", []))
            start_epoch = int(self.counters.get("epoch", 0))
        stop_requested = False
        for epoch in range(start_epoch, cfg.epochs):
            self.counters["epoch"] = epoch
            self.model.train()
            batcher = self.train_batcher(epoch=epoch)
            for _window_index, micro_batches in batcher.windows(cfg.grad_accum):
                self.optimizer.zero_grad(set_to_none=True)
                window_loss = 0.0
                for batch in micro_batches:
                    batch = self.to_device(batch)
                    outputs = self.model(batch.images, batch.cameras, batch.available)
                    losses = v1_objective(outputs, batch, self.model_config)
                    (losses["total"] / len(micro_batches)).backward()
                    window_loss += float(losses["total"].detach()) / len(micro_batches)
                    self.counters["micro_batches"] += 1
                if cfg.clip_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.parameters, cfg.clip_grad_norm)
                lr_used = float(self.optimizer.param_groups[0]["lr"])
                if self.step_fn is None:
                    self.optimizer.step()
                    self.counters["optimizer_steps"] += 1
                    self.scheduler.step()
                else:
                    # verification hook: exercise the loop without an optimizer update.
                    # torch warns because the scheduler advances without a step; that is
                    # exactly what this branch does on purpose.
                    import warnings
                    self.step_fn()
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler")
                        self.scheduler.step()
                self.counters["scheduler_steps"] += 1
                self.counters["update"] += 1
                record = {"epoch": epoch, "update": self.counters["update"],
                          "train_loss": window_loss,
                          "lr": lr_used}
                if self.counters["update"] % cfg.eval_every_updates == 0:
                    evaluation = self.evaluate("val", limit=cfg.limit_val_galaxies)
                    record["val"] = evaluation["aggregate"]
                    record["val_metric"] = evaluation["aggregate"].get("median_abs_log_mass_error")
                    if record["val_metric"] is not None:
                        self.early.update(float(record["val_metric"]))
                if (self.out_dir is not None
                        and self.counters["update"] % cfg.checkpoint_every_updates == 0):
                    self.save(self.out_dir / "checkpoint.pt")
                self.history.append(record)
                if limit is not None and self.counters["update"] >= limit:
                    stop_requested = True
                    break
                if self.early.should_stop:
                    stop_requested = True
                    break
            if stop_requested:
                break
        if self.out_dir is not None:
            self.save(self.out_dir / "checkpoint.pt")
        return {"history": self.history, "counters": dict(self.counters),
                "early_stopping": self.early.state_dict(),
                "stop_requested": stop_requested}

    # -- checkpoints ------------------------------------------------------
    def save(self, path: Path | str) -> Path:
        state = {"counters": dict(self.counters),
                 "early_stopping": self.early.state_dict(),
                 "history": self.history,
                 "train_config": self.train_config.as_dict()}
        return save_checkpoint(path, self.model, self.optimizer, self.scheduler, state,
                               self.provenance)

    def load(self, path: Path | str) -> Dict[str, Any]:
        state = load_checkpoint(path, self.model, self.optimizer, self.scheduler,
                                expected=self.provenance)
        self.counters.update(state["trainer"].get("counters", {}))
        self.early.load_state_dict(state["trainer"].get("early_stopping", {}))
        self.history = list(state["trainer"].get("history", []))
        return state
