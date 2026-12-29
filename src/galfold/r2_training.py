"""R2-OM3D training on the canonical Cohort-128 dataset (Version 1).

This module is the R2 counterpart of :mod:`galfold.canonical_training`: one path
from the official canonical dataset to the R2-OM3D model, reusing the canonical
pipeline's optimisation configuration, provenance discipline and refusal
guards, with the three R2-specific contracts held explicit:

* the model input is the four independent orientations **O1–O4** (the R2
  architecture contract; O5 stays an antipodal control and never a training
  input);
* the cameras handed to the model are the contract bases with columns permuted
  to ``(z, y, x)`` (see :mod:`galfold.r2_adapter`);
* the target reaches the model in its ``(z, y, x)`` volume convention.

What it refuses (each refusal is deliberate, mirroring the canonical pipeline):

* it never reads the ``test`` partition — the batcher raises before touching it;
* it never enables a projection term — none exists in the R2 objective, and
  comparing MJy/sr intensity with a mass projection is a units error;
* it never steps an optimiser unless the caller authorises the run
  (``TrainConfig.authorize_run``), keeping "verification" sessions from
  becoming training sessions by accident;
* it never resumes from a checkpoint whose scientific contract differs.

Mass convention: natural log of the in-domain stellar mass, inverted with
``exp``. Mixed-precision training is **not** enabled by default: R2's forward
path computes its softmax over the full 64³ grid without an autocast guard, so
FP32 is the numerically safe default and AMP must be separately justified by a
stability test before it is ever turned on.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from galfold import cohort_contract as CC
from galfold.canonical_training import (  # noqa: F401  (reused verbatim)
    ALLOWED_PARTITIONS,
    AuthorizationError,
    CheckpointMismatch,
    EarlyStopping,
    PartitionViolation,
    PipelineError,
    TrainConfig,
    lr_scale,
    model_parameter_checksum,
    repo_sha,
    rng_state,
    set_rng_state,
)
from galfold.gcbpu import mass_log_normal_nll, shape_loss, total_mass_log_sigma
from galfold.r2_adapter import EXCLUDED_VIEWS, R2_VIEW_ORDER, to_r2_inputs
from galfold.r2_metrics import (
    axis_ratio_error_dex,
    coverage_1sigma,
    half_mass_radius_kpc,
    inertia_axis_ratios,
    radial_profile_error,
    stratify_rows,
    summarise_rows,
    tv_distance,
)
from galfold.r2_om3d import R2OM3D, R2OM3DConfig

__all__ = [
    "SCHEMA",
    "CHECKPOINT_SCHEMA",
    "R2_MODEL_CONFIG",
    "R2_CONTRACT_KEYS",
    "r2_model_config",
    "R2Batch",
    "R2Batcher",
    "r2_objective",
    "build_r2_provenance",
    "r2_adapter_sha256",
    "save_checkpoint",
    "load_checkpoint",
    "R2Trainer",
    "evaluate_partition",
    "constant_mass_baseline_rows",
    "shuffled_image_donor",
    "IMAGE_CONTROL_MATCHED",
    "IMAGE_CONTROL_SHUFFLED",
    "IMAGE_CONTROL_FREE",
]

SCHEMA = "galfold.r2_training/v1"
CHECKPOINT_SCHEMA = "galfold.r2_training.checkpoint/v1"

#: The explicit R2 Version-1 model configuration, pinned so a run can never
#: inherit a research default. ``image_size`` is the stored plane (100 px).
R2_MODEL_CONFIG: Dict[str, Any] = {
    "n_bands": len(CC.BANDS),
    "n_views": len(R2_VIEW_ORDER),
    "image_size": 100,
    "vox": CC.TARGET_CONTRACT.n_vox,
    "base_width": 24,
    "encoder_widths": [24, 48, 96],
    "lift_channels": 32,
    "fusion_channels": 48,
    "unet_channels": [32, 48, 64, 96],
    "radial_bins": 12,
    "fov": 1.0,
}

#: Radial profile edges for evaluation, in kpc (the 80 kpc cube's inscribed
#: sphere has r = 40 kpc; the overflow edge 69.3 kpc is the half-diagonal).
PROFILE_EDGES_KPC = tuple(float(x) for x in
                          [2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 69.3])

#: Contract keys a checkpoint must agree on (fail closed on mismatch).
R2_CONTRACT_KEYS = (
    "dataset",
    "split_membership_sha256",
    "dataset_fingerprint",
    "normalization_version",
    "data_contract",
    "view_contract",
    "dataset_manifest_view_contract",
    "dataset_image_plane_transform",
    "dataset_transform_applied_at",
    "target_contract",
    "adapter_sha256",
    "model_config",
)


def r2_model_config(**overrides: Any) -> R2OM3DConfig:
    """The pinned R2 Version-1 configuration as an :class:`R2OM3DConfig`."""
    payload = dict(R2_MODEL_CONFIG)
    payload["encoder_widths"] = tuple(payload["encoder_widths"])
    payload["unet_channels"] = tuple(payload["unet_channels"])
    unknown = [k for k in overrides if k not in R2OM3DConfig.__dataclass_fields__]
    if unknown:
        raise PipelineError(f"unknown R2 model config keys: {unknown}")
    payload.update(overrides)
    return R2OM3DConfig(**payload).validate()


def r2_adapter_sha256() -> str:
    path = Path(__file__).resolve().parent / "r2_adapter.py"
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------- batching
@dataclass
class R2Batch:
    """One micro-batch: model inputs, targets and the metadata that travels with them."""

    images: torch.Tensor                 # (B, V, C, H, W)
    cameras: torch.Tensor                # (V, 3, 3), shared by the batch
    available: torch.Tensor             # (B, V) bool
    band_mask: torch.Tensor             # (B, V, C) float32
    target_prob: torch.Tensor            # (B, 1, N, N, N) unit sum, (z, y, x)
    target_log_mass: torch.Tensor        # (B,) natural log Msun
    galaxy_ids: Tuple[int, ...]
    partitions: Tuple[str, ...]
    retention: torch.Tensor              # (B,) in-domain mass fraction
    metadata: List[Dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.galaxy_ids)


class R2Batcher:
    """Deterministic, partition-guarded batching for R2-OM3D.

    Mirrors :class:`galfold.canonical_training.CanonicalBatcher`: order is a
    pure function of ``(seed, epoch, partition)``, the final short batch is
    yielded as-is, and the ``test`` partition is refused outright.
    """

    def __init__(self, dataset: Any, batch_size: int, partition: str = "train",
                 seed: int = 2027, epoch: int = 0, limit: Optional[int] = None,
                 model_config: Optional[R2OM3DConfig] = None):
        if partition not in ALLOWED_PARTITIONS:
            raise PartitionViolation(
                f"partition {partition!r} may not be read by the R2 pipeline; "
                f"allowed partitions are {ALLOWED_PARTITIONS}. The test partition is "
                "reserved for the owner-authorised evaluation.")
        if batch_size < 1:
            raise PipelineError(f"batch_size must be positive, got {batch_size}")
        self.model_config = model_config or r2_model_config()
        ids = [int(i) for i in dataset.split.partitions[partition]]
        if limit is not None:
            if limit < 1:
                raise PipelineError("limit must be >= 1 or None")
            ids = ids[:limit]
        if not ids:
            raise PipelineError(f"partition {partition!r} is empty; nothing to batch")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.partition = partition
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.galaxy_ids = ids

    def order(self) -> List[int]:
        import zlib

        rng = np.random.default_rng([self.seed, self.epoch, zlib.crc32(self.partition.encode())])
        return [self.galaxy_ids[i] for i in rng.permutation(len(self.galaxy_ids))]

    def __len__(self) -> int:
        return math.ceil(len(self.galaxy_ids) / self.batch_size)

    def _converted(self, sample, image_sample=None):
        """Adapter output for one galaxy; ``image_sample`` overrides the images
        (used by the shuffled-image control, where it is another galaxy)."""
        item = to_r2_inputs(sample, self.model_config, dataset=self.dataset)
        if image_sample is not None:
            donor = to_r2_inputs(image_sample, self.model_config, dataset=self.dataset)
            item["images"] = donor["images"]          # donor images, holder target
            item["metadata"]["image_control"] = "shuffled (donor galaxy %s)" % (
                image_sample.galaxy_id,)
        return item

    def build(self, galaxy_ids: Sequence[int],
              image_donors: Optional[Dict[int, Any]] = None,
              image_free: bool = False) -> R2Batch:
        samples = {gid: self.dataset.load(int(gid), partition=self.partition)
                   for gid in galaxy_ids}
        converted = []
        for gid in galaxy_ids:
            image_sample = None
            if image_donors is not None:
                image_sample = image_donors.get(int(gid))
            item = self._converted(samples[gid], image_sample=image_sample)
            if image_free:
                item["images"] = np.zeros_like(item["images"])
                item["metadata"]["image_control"] = "image-free (zeros; cameras and band masks preserved)"
            converted.append(item)
        return R2Batch(
            images=torch.as_tensor(np.stack([c["images"][0] for c in converted]), dtype=torch.float32),
            cameras=converted[0]["cameras"],
            available=torch.as_tensor(np.stack([c["available"][0] for c in converted])),
            band_mask=torch.as_tensor(np.stack([c["band_mask"][0] for c in converted]),
                                      dtype=torch.float32),
            target_prob=torch.as_tensor(np.stack([c["target_prob"][0] for c in converted]),
                                        dtype=torch.float32),
            target_log_mass=torch.as_tensor(np.array([c["target_log_mass"][0] for c in converted],
                                                      dtype=np.float64)),
            galaxy_ids=tuple(int(g) for g in galaxy_ids),
            partitions=tuple(self.partition for _ in galaxy_ids),
            retention=torch.as_tensor(
                np.array([_retention(c["metadata"]) for c in converted], dtype=np.float64)),
            metadata=[c["metadata"] for c in converted],
        )

    def batches(self) -> Iterator[R2Batch]:
        order = self.order()
        for start in range(0, len(order), self.batch_size):
            yield self.build(order[start:start + self.batch_size])

    def windows(self, grad_accum: int) -> Iterator[Tuple[int, List[R2Batch]]]:
        if grad_accum < 1:
            raise PipelineError(f"grad_accum must be positive, got {grad_accum}")
        window: List[R2Batch] = []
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
    diagnostics = metadata.get("target_diagnostics") or {}
    fraction = diagnostics.get("out_of_domain_fraction")
    if fraction is None:
        fraction = metadata.get("out_of_domain_fraction")
    if fraction is None:
        return float("nan")
    return float(1.0 - float(fraction))


# --------------------------------------------------------------------- objective
def r2_objective(outputs: Dict[str, torch.Tensor], batch: R2Batch,
                 config: R2OM3DConfig) -> Dict[str, torch.Tensor]:
    """``L = L_shape + lambda_M * L_mass`` with the R2 heads.

    * ``L_shape`` — mean TV/2 between unit-sum distributions, dimensionless.
    * ``L_mass`` — Gaussian NLL on the natural log of the in-domain mass, with
      the sigma taken from ``log_sigma[:, radial_bins]`` (the summary layout's
      total-mass block; :func:`galfold.gcbpu.total_mass_log_sigma` locates it).

    There is no photometric reconstruction term and no mass-projection term:
    the observed maps are attenuated MJy/sr intensity and the camera frame is
    not externally verified (``geometry_verified = false``).
    """
    device = outputs["prob"].device
    target_prob = batch.target_prob.to(device=device, dtype=torch.float32)
    target_log_mass = batch.target_log_mass.to(device=device, dtype=torch.float64)
    shape = shape_loss(outputs["prob"], target_prob)
    sigma = total_mass_log_sigma(outputs["log_sigma"], config.radial_bins)
    mass = mass_log_normal_nll(outputs["log_mass"], target_log_mass, sigma)
    total = shape + mass
    if not torch.isfinite(total):
        raise PipelineError("objective is not finite; refusing to continue")
    return {"shape": shape, "mass": mass, "total": total, "sigma": sigma}


# ------------------------------------------------------------------- provenance
def build_r2_provenance(dataset: Any, model_config: R2OM3DConfig,
                        repo: Optional[str] = None) -> Dict[str, Any]:
    """Everything an R2 checkpoint must know about the science that produced it."""
    from galfold.canonical_training import dataset_fingerprint

    normalization = getattr(dataset, "normalization", None)
    fingerprint = dataset_fingerprint(dataset)
    contract = getattr(dataset, "contract", None)
    data_contract = (contract.data_contract_version if contract is not None
                     else CC.DATA_CONTRACT_VERSION)
    split_sha = (getattr(dataset, "split_sha", None)
                 or (contract.split_sha256 if contract is not None else CC.SPLIT_SHA256))
    target = getattr(contract, "target", CC.TARGET_CONTRACT)
    manifest = getattr(dataset, "manifest", {}) or {}
    input_contract = manifest.get("input_contract") or {}
    camera_contract = manifest.get("camera_contract") or {}
    config_dict = model_config.to_dict()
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
        "dataset_manifest_view_contract": manifest.get("view_contract_version"),
        "dataset_image_plane_transform": input_contract.get("image_plane_transform"),
        "dataset_transform_applied_at": input_contract.get("transform_applied_at"),
        "camera_geometry_verified": bool(camera_contract.get("geometry_verified", False)),
        "target_contract": target.version,
        "target_extent_kpc": target.extent_kpc,
        "target_n_vox": target.n_vox,
        "target_voxel_kpc": target.voxel_kpc,
        "target_unit": target.unit,
        "model_school": "R2-OM3D",
        "model_views": list(R2_VIEW_ORDER),
        "model_views_excluded": list(EXCLUDED_VIEWS),
        "model_out_vox": int(config_dict["vox"]),
        "model_config": config_dict,
        "adapter_sha256": r2_adapter_sha256(),
        "repo_sha": repo if repo is not None else repo_sha(),
    }


def save_checkpoint(path: Path | str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer, scheduler: Optional[Any],
                    trainer_state: Dict[str, Any], provenance: Dict[str, Any]) -> Path:
    """Atomically write an R2 checkpoint (same mechanics as the canonical one)."""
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


def load_checkpoint(path: Path | str, model: torch.nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler: Optional[Any] = None,
                    expected: Optional[Dict[str, Any]] = None,
                    strict_contract: bool = True) -> Dict[str, Any]:
    """Load an R2 checkpoint after checking that it describes this contract."""
    path = Path(path)
    if not path.exists():
        raise CheckpointMismatch(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise CheckpointMismatch(
            f"this is not an R2 training checkpoint (schema {payload.get('schema')!r}); "
            "a GCBP-U checkpoint must never be loaded into R2-OM3D")
    provenance = payload.get("provenance") or {}
    notes: List[str] = []
    if expected is not None:
        mismatches = {key: {"checkpoint": provenance.get(key), "expected": expected.get(key)}
                      for key in R2_CONTRACT_KEYS
                      if provenance.get(key) != expected.get(key)}
        if mismatches and strict_contract:
            raise CheckpointMismatch(
                "R2 checkpoint does not describe the current scientific contract: "
                + ", ".join(sorted(mismatches)))
        if provenance.get("repo_sha") != expected.get("repo_sha"):
            notes.append(f"repository SHA differs (checkpoint {provenance.get('repo_sha')}, "
                         f"now {expected.get('repo_sha')})")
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
            "notes": notes, "parameter_checksum": checksum}


# ------------------------------------------------------------------- evaluation
IMAGE_CONTROL_MATCHED = "matched"
IMAGE_CONTROL_SHUFFLED = "shuffled"
IMAGE_CONTROL_FREE = "image_free"
IMAGE_CONTROLS = (IMAGE_CONTROL_MATCHED, IMAGE_CONTROL_SHUFFLED, IMAGE_CONTROL_FREE)


def shuffled_image_donor(galaxy_ids: Sequence[int], seed: int = 2027) -> Dict[int, int]:
    """A derangement of the galaxy ids: every galaxy is paired with a *different*
    galaxy whose images stand in for its own.

    The pairing is a pure function of ``(ids, seed)`` and the full marginal
    image distribution is preserved (real images of a real cohort member, no
    zeros, no resampling). Cameras stay the contracted ones: the shuffle breaks
    the image–galaxy association, not the camera contract.
    """
    ids = [int(i) for i in galaxy_ids]
    if len(ids) < 2:
        raise PipelineError("the shuffled control needs at least two galaxies")
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(len(ids))
        if all(perm[i] != i for i in range(len(ids))):
            break
    return {ids[i]: ids[perm[i]] for i in range(len(ids))}


def evaluate_partition(model: R2OM3D, dataset: Any, partition: str = "val",
                       batch_size: int = 1, seed: int = 2027,
                       control: str = IMAGE_CONTROL_MATCHED,
                       limit: Optional[int] = None) -> Dict[str, Any]:
    """Per-galaxy rows plus aggregates on one partition, under one image control.

    ``control`` selects which images the frozen model sees: the matched ones,
    another galaxy's images (shuffled), or no image content (zeros with cameras
    and band masks preserved). The target is always the galaxy's own.
    """
    if control not in IMAGE_CONTROLS:
        raise PipelineError(f"unknown image control {control!r}; known: {IMAGE_CONTROLS}")
    if partition not in ("train", "val", "test"):
        raise PipelineError(f"unknown partition {partition!r}")
    batcher = R2Batcher(dataset, batch_size, partition=partition, seed=seed,
                        epoch=0, limit=limit, model_config=model.config)
    donors = None
    if control == IMAGE_CONTROL_SHUFFLED:
        mapping = shuffled_image_donor(batcher.galaxy_ids, seed=seed)
        donors = {gid: dataset.load(other, partition=partition)
                  for gid, other in mapping.items()}
    device = next(model.parameters()).device
    model.eval()
    rows: List[Dict[str, Any]] = []
    edges = np.array(PROFILE_EDGES_KPC, dtype=np.float64)
    target_contract = getattr(getattr(dataset, "contract", None), "target", CC.TARGET_CONTRACT)
    voxel_kpc = float(target_contract.voxel_kpc)
    with torch.no_grad():
        for batch in batcher.batches():
            if control == IMAGE_CONTROL_FREE:
                batch = replace(batch, images=torch.zeros_like(batch.images))
            outputs = model(batch.images.to(device), batch.cameras.to(device),
                            available=batch.available.to(device),
                            band_mask=batch.band_mask.to(device))
            prob = outputs["prob"].float().cpu().numpy()
            target = batch.target_prob.numpy()
            config = model.config
            sigma = total_mass_log_sigma(outputs["log_sigma"],
                                          config.radial_bins).cpu().numpy()
            log_mass_pred = outputs["log_mass"].float().cpu().numpy()
            log_mass_true = batch.target_log_mass.numpy()
            for index, galaxy_id in enumerate(batch.galaxy_ids):
                b_pred, c_pred = inertia_axis_ratios(prob[index, 0])
                b_true, c_true = inertia_axis_ratios(target[index, 0])
                ratios = axis_ratio_error_dex((b_pred, c_pred), (b_true, c_true))
                rows.append({
                    "galaxy_id": int(galaxy_id),
                    "partition": batch.partitions[index],
                    "retention": float(batch.retention[index].item()),
                    "log_mass_pred": float(log_mass_pred[index]),
                    "log_mass_true": float(log_mass_true[index]),
                    "sigma_total_dex": float(sigma[index]) / math.log(10.0),
                    "tv": tv_distance(prob[index, 0], target[index, 0]),
                    "r_half_pred_kpc": half_mass_radius_kpc(prob[index, 0], voxel_kpc),
                    "r_half_true_kpc": half_mass_radius_kpc(target[index, 0], voxel_kpc),
                    "radial_profile_error": radial_profile_error(
                        prob[index, 0], target[index, 0], voxel_kpc, edges),
                    "b_over_a_pred": b_pred, "c_over_a_pred": c_pred,
                    "b_over_a_true": b_true, "c_over_a_true": c_true,
                    **ratios,
                    "covered_1sigma": coverage_1sigma(
                        float(log_mass_pred[index]), float(log_mass_true[index]),
                        float(sigma[index])),
                    "image_control": control,
                })
    return {"control": control, "partition": partition,
            "rows": rows, "aggregate": summarise_rows(rows),
            "strata": stratify_rows(rows)}


def constant_mass_baseline_rows(dataset: Any, partition: str = "val",
                                train_partition: str = "train",
                                limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Predict the training-set median log-mass for every galaxy (referent)."""
    if partition not in ("train", "val", "test"):
        raise PipelineError(f"unknown partition {partition!r}")
    train_ids = list(dataset.split.partitions[train_partition])
    train_logs = []
    for gid in train_ids:
        sample = dataset.load(int(gid), partition=train_partition)
        mass = np.asarray(sample.target_mass, dtype=np.float64).sum()
        train_logs.append(math.log(mass))
    median_log_mass = float(np.median(train_logs))
    ids = list(dataset.split.partitions[partition])
    if limit is not None:
        ids = ids[:limit]
    rows = []
    for gid in ids:
        sample = dataset.load(int(gid), partition=partition)
        mass = np.asarray(sample.target_mass, dtype=np.float64).sum()
        rows.append({
            "galaxy_id": int(gid), "partition": partition,
            "log_mass_pred": median_log_mass, "log_mass_true": math.log(mass),
            "image_control": "constant_mass_baseline",
        })
    return rows


# ----------------------------------------------------------------------- trainer
class R2Trainer:
    """One training engine for R2-OM3D: batches, objective, validation, checkpoints.

    Verification without training is a first-class use: construct the trainer,
    call :meth:`verify_batch`, and inspect gradients. Only :meth:`fit` performs
    optimizer updates, and only when ``authorize_run`` is true.
    """

    def __init__(self, model: R2OM3D, dataset: Any, model_config: R2OM3DConfig,
                 train_config: TrainConfig, out_dir: Optional[Path | str] = None,
                 repo: Optional[str] = None):
        self.model = model
        self.dataset = dataset
        self.model_config = model_config
        self.train_config = train_config.validate()
        self.out_dir = Path(out_dir) if out_dir is not None else None
        self.device = torch.device(self.train_config.device)
        self.model.to(self.device)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=train_config.lr,
            betas=(train_config.beta1, train_config.beta2),
            weight_decay=train_config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda update: lr_scale(
                update, train_config.warmup_updates, self._planned_updates(),
                min_ratio=train_config.min_lr / train_config.lr))
        self.early = EarlyStopping(patience=train_config.patience,
                                   min_delta=train_config.min_delta)
        self.counters = {"epoch": 0, "epoch_window_index": 0, "update": 0,
                         "micro_batches": 0, "optimizer_steps": 0,
                         "scheduler_steps": 0}
        self.history: List[Dict[str, Any]] = []
        self.provenance = build_r2_provenance(dataset, model_config, repo=repo)

    # -- batching ---------------------------------------------------------
    def train_batcher(self, epoch: int = 0) -> R2Batcher:
        return R2Batcher(self.dataset, self.train_config.batch_size, partition="train",
                         seed=self.train_config.seed, epoch=epoch,
                         limit=self.train_config.limit_train_galaxies,
                         model_config=self.model_config)

    def _batches_per_epoch(self) -> int:
        return len(self.train_batcher(epoch=0))

    def _planned_updates(self) -> int:
        windows = math.ceil(self._batches_per_epoch() / self.train_config.grad_accum)
        planned = windows * self.train_config.epochs
        if self.train_config.max_updates is not None:
            planned = min(planned, self.train_config.max_updates)
        return max(1, planned)

    # -- verification ------------------------------------------------------
    def verify_batch(self, partition: str = "train") -> Dict[str, Any]:
        """Forward + backward on one batch; never steps, and proves the weights are intact."""
        before = model_parameter_checksum(self.model)
        batcher = R2Batcher(self.dataset, self.train_config.batch_size, partition=partition,
                            seed=self.train_config.seed, epoch=0,
                            limit=self.train_config.limit_train_galaxies,
                            model_config=self.model_config)
        batch = next(iter(batcher.batches()))
        batch = self._to_device(batch)
        import time

        started = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self._forward(batch)
        losses = r2_objective(outputs, batch, self.model_config)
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
            "parameters_without_gradient_count": len(missing),
            "gradient_norm_total": float(math.sqrt(sum(v * v for v in norms.values()))),
            "parameter_checksum_before": before,
            "parameter_checksum_after": after,
            "weights_unchanged": before == after,
        }

    # -- plumbing ----------------------------------------------------------
    def _to_device(self, batch: R2Batch) -> R2Batch:
        return replace(batch,
                       images=batch.images.to(self.device),
                       available=batch.available.to(self.device),
                       band_mask=batch.band_mask.to(self.device),
                       target_prob=batch.target_prob.to(self.device),
                       target_log_mass=batch.target_log_mass.to(self.device),
                       retention=batch.retention.to(self.device),
                       )

    def _forward(self, batch: R2Batch) -> Dict[str, torch.Tensor]:
        """Model call on one batch (FP32 by default; the objective casts to FP32
        internally for the mass reductions)."""
        return self.model(batch.images, batch.cameras.to(self.device),
                          available=batch.available, band_mask=batch.band_mask)

    # -- evaluation ---------------------------------------------------------
    def evaluate(self, partition: str = "val", limit: Optional[int] = None) -> Dict[str, Any]:
        return evaluate_partition(self.model, self.dataset, partition=partition,
                                  batch_size=self.train_config.batch_size,
                                  seed=self.train_config.seed, limit=limit)

    # -- training ------------------------------------------------------------
    def fit(self, resume_from: Optional[Path | str] = None,
            max_updates: Optional[int] = None) -> Dict[str, Any]:
        """Run training and resume at the exact next gradient-accumulation window.

        The checkpoint cursor is ``(epoch, epoch_window_index)``. A resumed
        run skips windows already committed in that epoch, rather than
        replaying them from the start of the epoch.
        """
        cfg = self.train_config
        if not cfg.authorize_run:
            raise AuthorizationError(
                "R2Trainer.fit() requires TrainConfig(authorize_run=True). Verification "
                "sessions must use verify_batch()/evaluate(), which never update weights.")
        limit = cfg.max_updates if max_updates is None else max_updates
        if limit is not None and limit < 0:
            raise PipelineError("max_updates must be non-negative")

        start_epoch = int(self.counters.get("epoch", 0))
        resume_epoch = start_epoch
        resume_window_index = int(self.counters.get("epoch_window_index", 0))
        if resume_from is not None:
            state = load_checkpoint(resume_from, self.model, self.optimizer, self.scheduler,
                                    expected=self.provenance)
            self.counters.update(state["trainer"].get("counters", {}))
            self.early.load_state_dict(state["trainer"].get("early_stopping", {}))
            self.history = list(state["trainer"].get("history", []))
            start_epoch = int(self.counters.get("epoch", 0))
            resume_epoch = start_epoch
            resume_window_index = int(self.counters.get("epoch_window_index", 0))

        # Re-dispatching a completed checkpoint with the same update budget is a
        # no-op; it must not perform an extra optimizer step.
        if limit is not None and int(self.counters.get("update", 0)) >= limit:
            if self.out_dir is not None:
                self.save(self.out_dir / "checkpoint.pt")
            return {"history": self.history, "counters": dict(self.counters),
                    "early_stopping": self.early.state_dict(), "stop_requested": False}

        stop_requested = False
        for epoch in range(start_epoch, cfg.epochs):
            self.counters["epoch"] = epoch
            window_start = resume_window_index if epoch == resume_epoch else 0
            self.model.train()
            batcher = self.train_batcher(epoch=epoch)
            for window_index, micro_batches in batcher.windows(cfg.grad_accum):
                if window_index < window_start:
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                window_loss = 0.0
                for batch in micro_batches:
                    batch = self._to_device(batch)
                    outputs = self._forward(batch)
                    losses = r2_objective(outputs, batch, self.model_config)
                    (losses["total"] / len(micro_batches)).backward()
                    window_loss += float(losses["total"].detach()) / len(micro_batches)
                    self.counters["micro_batches"] += 1
                if cfg.clip_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(self.parameters, cfg.clip_grad_norm)
                lr_used = float(self.optimizer.param_groups[0]["lr"])
                self.optimizer.step()
                self.counters["optimizer_steps"] += 1
                self.scheduler.step()
                self.counters["scheduler_steps"] += 1
                self.counters["update"] += 1
                self.counters["epoch_window_index"] = window_index + 1
                record = {"epoch": epoch, "epoch_window_index": window_index + 1,
                          "update": self.counters["update"],
                          "train_loss": window_loss, "lr": lr_used}
                if self.counters["update"] % cfg.eval_every_updates == 0:
                    evaluation = self.evaluate("val", limit=cfg.limit_val_galaxies)
                    record["val"] = evaluation["aggregate"]
                    record["val_metric"] = evaluation["aggregate"].get("median_abs_log_mass_error_dex")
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

        if not stop_requested:
            # Every configured epoch was consumed; the next valid resume point
            # is the first window of the following epoch.
            self.counters["epoch"] = cfg.epochs
            self.counters["epoch_window_index"] = 0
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
