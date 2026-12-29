"""Bridge from the canonical Cohort-128 tensors to the GCBP-U model interface.

Why this module exists
----------------------
The audited training entry point (``scripts/train/pilot_dr2.py``) reads the *legacy*
cohort cache built by ``scripts/data/build_cohort_cache.py``, which is produced by
``galfold.dr2.build_example``: FO/EO views, per-image self-normalisation, an
r90-sized box and — when velocities are present — an angular-momentum frame. None of
that is the canonical Cohort-128 contract. ``galfold.cohort_contract`` holds the
canonical dataset (O1-O5, 100x100, five bands, 80 kpc cube, 64^3 mass per voxel,
train-only normalisation) but, before this module, nothing converted it into the
shapes ``GCBPUModel`` consumes.

What it does
------------
It builds, from the contract alone:

* the five ``CameraView`` objects (basis rows ``pixel_x, pixel_y, camera_forward``,
  field of view equal to the cube width, so the 80 kpc image spans the whole cube);
* the model input planes with the delivered image-plane operator undone **exactly
  once**, because the stored tensor is the delivered plane while the model samples
  the documented projection frame;
* the target as a unit-sum mass distribution plus the natural logarithm of the
  in-domain mass, which is the convention ``GCBPUModel.volumes`` inverts;
* the per-sample metadata needed to report mass accounting (particle counts before
  and after clipping, in-domain and out-of-domain mass) without recomputation.

It deliberately does not modify the model, the loss, the dataset or the contract.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np

from galfold import cohort_contract as CC
from galfold.gcbpu import CameraView

__all__ = [
    "VIEW_ORDER",
    "camera_views",
    "undo_delivered_plane",
    "documented_plane_images",
    "to_gcbpu_inputs",
    "mass_convention",
]

VIEW_ORDER: Sequence[str] = CC.VIEWS


def camera_views(image_size: int = 100, view_order: Sequence[str] = VIEW_ORDER,
                 fov: float = 1.0) -> List[CameraView]:
    """One ``CameraView`` per contracted view, built only from the view contract.

    ``rotation`` rows are ``(pixel_x, pixel_y, camera_forward)``: orthonormal with
    determinant +1, so ``CameraView`` accepts them and no reflection can hide in the
    camera. ``fov=1.0`` is measured in cube widths: the cube spans ``[-0.5, +0.5]``
    and the 80 kpc image spans the same 80 kpc, so a voxel at 40 kpc projects exactly
    to the image edge. ``image_size`` must equal the stored plane (100).
    """
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")
    if list(view_order) != list(CC.VIEWS):
        raise ValueError(f"view_order must be the contracted order {list(CC.VIEWS)}, "
                         f"got {list(view_order)}")
    cameras: List[CameraView] = []
    for view in view_order:
        frame = np.asarray(CC.camera_frame(view), dtype=np.float64)
        if abs(float(np.linalg.det(frame)) - 1.0) > 1e-9:
            raise ValueError(f"{view} basis is not a proper rotation")
        cameras.append(CameraView(
            rotation=tuple(tuple(float(x) for x in row) for row in frame),
            translation=(0.0, 0.0, 0.0),
            fov=float(fov),
            image_size=int(image_size),
            parity=1,
            depth_sign=1,
        ))
    return cameras


def undo_delivered_plane(images: np.ndarray) -> np.ndarray:
    """Apply the delivered image-plane operator once, to recover the documented frame.

    The stored tensor is the delivered DR2 plane, i.e. the documented projection
    composed with ``[[-1, 0], [0, 1]]``. ``GCBPUModel`` samples the documented frame
    (``u`` grows with ``pixel_x``), so the flip has to happen here and nowhere else.
    The operator is an involution: applying it twice is the identity, which is exactly
    why a second application anywhere downstream silently mirrors the galaxy back.
    """
    arr = np.asarray(images)
    if arr.ndim < 2:
        raise ValueError(f"images must have at least 2 axes, got {arr.shape}")
    return np.ascontiguousarray(np.flip(arr, axis=-1))


def documented_plane_images(sample, dataset) -> np.ndarray:
    """Normalised ``(K, C, H, W)`` model images in the documented projection frame."""
    planes = []
    for view in VIEW_ORDER:
        normalised = np.asarray(dataset.model_input(sample, view), dtype=np.float32)
        planes.append(undo_delivered_plane(normalised))
    stacked = np.stack(planes, axis=0)
    if stacked.ndim != 4:
        raise ValueError(f"expected (K, C, H, W), got {stacked.shape}")
    if not np.isfinite(stacked).all():
        raise ValueError("model images contain non-finite values")
    return stacked


def mass_convention() -> Dict[str, str]:
    """The mass convention this adapter emits, stated once."""
    return {
        "target_prob": "unit-sum mass fraction over the 64^3 cube, (z, y, x) axis order",
        "target_log_mass": "natural logarithm of the in-domain stellar mass in Msun",
        "inverse": "GCBPUModel.volumes() multiplies prob by exp(log_mass)",
        "not_log10": ("the legacy pilot trained on log10 mass and read it back with "
                      "10**log_mass; that convention is incompatible with volumes()"),
    }


def to_gcbpu_inputs(sample, dataset, config, view_order: Sequence[str] = VIEW_ORDER,
                    allow_unverified_projection_loss: bool = False) -> Dict[str, object]:
    """Convert one canonical ``TensorSample`` into GCBP-U inputs and targets.

    ``dataset`` must expose ``model_input(sample, view)`` (``CanonicalDataset`` does).
    ``config`` is a ``GCBPUConfig``; the adapter refuses any configuration that does
    not describe the canonical target, rather than silently resizing or padding. It also
    refuses a positive ``lambda_proj`` unless ``allow_unverified_projection_loss`` is set,
    because the mass-projection operator has never been shown to reproduce an observation
    and the delivered maps are attenuated intensity on a partially covered field.
    """
    if config.lambda_proj > 0 and not allow_unverified_projection_loss:
        raise ValueError(
            "lambda_proj > 0 requests a projection-consistency term whose operator is "
            "unverified against any observation and whose normalisation is wrong for a "
            "partially covered field; set lambda_proj=0.0 (Version 1) or opt in explicitly "
            "with allow_unverified_projection_loss=True for a labelled experiment")
    bands = len(CC.BANDS)
    n_view = len(view_order)
    planes = documented_plane_images(sample, dataset)          # (K, C, H, W)
    n_k, n_c, height, width = planes.shape
    if (n_k, n_c) != (n_view, bands):
        raise ValueError(f"expected {n_view} views x {bands} bands, got {(n_k, n_c)}")
    if config.image_size != height or config.image_size != width:
        raise ValueError(f"config.image_size {config.image_size} does not match the stored "
                         f"{height}x{width} planes; no silent resize is permitted")

    # Every canonical cell is present by contract; the availability plane states that
    # fact explicitly instead of leaving an unexplained constant channel.
    band_mask = np.ones((n_view, bands), dtype=np.float32)
    availability = np.broadcast_to(band_mask.reshape(n_view, bands, 1, 1),
                                   (n_view, bands, height, width)).astype(np.float32)
    images = np.concatenate([planes, availability], axis=1)     # (K, 2C, H, W)
    if config.image_channels != images.shape[1]:
        raise ValueError(f"config.image_channels {config.image_channels} does not match the "
                         f"adapter output {images.shape[1]} (bands plus availability)")

    mass = np.asarray(sample.target_mass, dtype=np.float64)      # stored (x, y, z), Msun
    if mass.shape != (config.out_vox,) * 3:
        raise ValueError(f"target shape {mass.shape} does not match out_vox {config.out_vox}")
    if not np.isfinite(mass).all():
        raise ValueError("target contains non-finite voxels")
    if mass.sum() <= 0:
        raise ValueError("target has zero in-domain mass; a normalised distribution is undefined")
    total = float(mass.sum())
    # Axis-order bridge, fixed on the R2 training branch: the canonical cube is
    # stored in (x, y, z) axis order (TargetContract.axis_order) while
    # GCBPUModel builds volumes in (z, y, x) axis order (galfold.gcbpu.voxel_centres
    # flattens a (D, H, W) mesh). Feeding the stored array untransposed compares
    # every prediction against the wrong voxel: a silent axis transposition that
    # no shape check can catch (it is cubic). The transpose relabels array axes
    # only; it never rotates the cube. Proven by
    # test_target_axis_order_matches_the_model_volume_convention.
    prob = np.ascontiguousarray(mass.transpose(2, 1, 0)) / total

    meta = dict(getattr(sample, "metadata", {}) or {})
    diagnostics = dict(meta.get("target_diagnostics") or {})
    populations = dict(meta.get("populations") or {})
    genuine = populations.get("genuine_mass_msun")
    out_of_domain = diagnostics.get("out_of_domain_mass_msun")
    if genuine is None and diagnostics.get("total_stellar_mass_msun") is not None:
        genuine = diagnostics["total_stellar_mass_msun"]
    if out_of_domain is None and genuine is not None:
        out_of_domain = float(genuine) - total

    return {
        "images": np.ascontiguousarray(images[None], dtype=np.float32),   # (1, K, 2C, H, W)
        "cameras": camera_views(image_size=config.image_size, view_order=view_order),
        "available": np.ones((1, n_view), dtype=bool),
        "target_prob": np.ascontiguousarray(prob.reshape(1, 1, *prob.shape)),
        "target_log_mass": np.array([math.log(total)], dtype=np.float64),  # natural log
        "in_domain_mass_msun": total,
        "metadata": {
            "galaxy_id": int(sample.galaxy_id),
            "partition": str(sample.partition),
            "snapshot": int(getattr(sample, "snapshot", CC.SNAPSHOT)),
            "n_views": n_view,
            "n_bands": bands,
            "in_domain_mass_msun": total,
            "genuine_mass_msun": genuine,
            "out_of_domain_mass_msun": out_of_domain,
            "out_of_domain_fraction": (float(out_of_domain) / float(genuine)
                                       if genuine else None),
            "n_particles_total": populations.get("n_particles_total"),
            "n_particles_genuine": populations.get("n_genuine"),
            "n_particles_in_domain": diagnostics.get("n_particles_in_domain"),
            "n_particles_out_of_domain": diagnostics.get("n_particles_out_of_domain"),
            "voxel_kpc": CC.TARGET_CONTRACT.voxel_kpc,
            "voxel_volume_kpc3": CC.TARGET_CONTRACT.voxel_volume_kpc3,
            "target_contract": CC.TARGET_CONTRACT.version,
            "view_contract": CC.VIEW_CONTRACT_VERSION,
            "data_contract": CC.DATA_CONTRACT_VERSION,
            "split_membership_sha256": CC.SPLIT_SHA256,
            "image_plane_operator_applied_here": "exactly once (delivered plane -> documented)",
            "target_axis_transform": "stored (x, y, z) -> model (z, y, x) via transpose(2, 1, 0)",
            "mass_convention": mass_convention(),
        },
    }
