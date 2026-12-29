"""Bridge from the canonical Cohort-128 tensors to the R2-OM3D model interface.

Why this module exists
----------------------
``src/galfold/r2_om3d.py`` defines the architecture but nothing in the repository
converts a canonical ``TensorSample`` into its input contract. The GCBP-U
adapter (:mod:`galfold.canonical_adapter`) exists for ``GCBPUModel`` and cannot be
reused directly because the two models do not share an interface:

* GCBP-U consumes ``images (B, K, 2C, H, W)`` with availability planes already
  concatenated; R2-OM3D consumes ``images (B, V, C, S, S)`` **plus** a separate
  ``band_mask (B, V, C)`` and builds the doubled channels itself.
* GCBP-U takes ``CameraView`` objects; R2-OM3D takes raw ``(B, V, 3, 3)`` or
  ``(V, 3, 3)`` rotation tensors.
* GCBP-U receives five views (O1-O5); the R2 architecture contract fixes the
  model input at the four independent orientations O1-O4, with O5 retained as
  an antipodal control and never promoted to a training input.

Two conventions that this adapter pins (each has a regression test)
-------------------------------------------------------------------
1. **Camera columns.** R2's :class:`CameraConditionedLifting` builds voxel
   points whose *components* are ordered ``(z, y, x)`` — the same order as its
   ``(D, H, W)`` volume tensors — and multiplies them by the rotation matrix.
   The contract basis (:func:`galfold.cohort_contract.camera_frame`) is
   expressed in simulation ``(x, y, z)`` components, so its **columns** must be
   permuted to ``(z, y, x)`` before being handed to the model. Feeding the
   unpermuted basis is a silent axis transposition: the network then samples
   every voxel's image evidence at the projection of the wrong world point
   (verified numerically; see ``tests/test_r2_adapter.py``).

2. **Target axes.** The canonical target cube is stored in ``(x, y, z)`` axis
   order (``TargetContract.axis_order``). Both R2-OM3D and GCBP-U build
   volumes in ``(z, y, x)`` axis order (``galfold.gcbpu.voxel_centres`` and the
   R2 lifting use ``(D, H, W)`` meshes). The adapter therefore transposes the
   target once with ``transpose(2, 1, 0)`` so that array position ``(i, j, k)``
   means the same simulation voxel for the target and for the prediction. The
   same fix is applied to the GCBP-U adapter on this branch.

Quantity boundaries are inherited unchanged from the contract: images are
MJy/sr intensity normalised with train-only statistics; the target is the
in-domain intrinsic stellar-mass cube in Msun; ``log_mass`` is the natural
logarithm and ``volumes`` inverts it with ``exp``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from galfold import cohort_contract as CC

__all__ = [
    "R2_VIEW_ORDER",
    "EXCLUDED_VIEWS",
    "r2_camera_matrices",
    "camera_permutation",
    "documented_plane_images",
    "target_volume_model_axes",
    "to_r2_inputs",
    "mass_convention",
]

#: The R2 architecture contract input: the four independent orientations.
R2_VIEW_ORDER: Tuple[str, ...] = ("O1", "O2", "O3", "O4")

#: Views stored by the canonical dataset but excluded from the R2 model input.
#: O5 is antipodal to O4 (``B_O5 . B_O4^T = diag(-1, +1, -1)``) and is retained
#: by the dataset as an antipodal/mirror sensitivity control only.
EXCLUDED_VIEWS: Tuple[str, ...] = ("O5",)

#: Column permutation from the contract basis to the model basis. The contract
#: basis has columns ordered ``(x, y, z)``; R2's lifting multiplies point
#: vectors whose components are ordered ``(z, y, x)``.
_CAMERA_PERMUTATION: Tuple[int, int, int] = (2, 1, 0)


def camera_permutation() -> List[int]:
    """The column permutation applied to the contract basis, stated once."""
    return list(_CAMERA_PERMUTATION)


def r2_camera_matrices(view_order: Sequence[str] = R2_VIEW_ORDER) -> torch.Tensor:
    """``(V, 3, 3)`` world->camera rotations for R2, built from the contract.

    Rows stay ``(pixel_x, pixel_y, camera_forward)``; columns are reordered to
    ``(z, y, x)`` so that ``R @ (z, y, x)`` equals the contract's world->camera
    transform. The image handed to the encoder is already in the canonical tensor frame; the frozen image-plane transform was applied once at ingestion.
    """
    if list(view_order) != list(R2_VIEW_ORDER):
        raise ValueError(f"view_order must be the R2 contract order {list(R2_VIEW_ORDER)}, "
                         f"got {list(view_order)}")
    matrices = []
    for view in view_order:
        x_row, y_row, forward = CC.camera_frame(view)
        basis = np.stack([np.asarray(x_row), np.asarray(y_row), np.asarray(forward)])
        if abs(float(np.linalg.det(basis)) - 1.0) > 1e-9:
            raise ValueError(f"{view} basis is not a proper rotation")
        permuted = basis[:, list(_CAMERA_PERMUTATION)]
        # The permuted matrix has determinant -1 *by construction*: reordering the
        # components of a point vector from (x, y, z) to (z, y, x) is an odd
        # relabeling, not a physical reflection. What must hold is orthonormality
        # plus the round trip back to the contract basis.
        if not np.allclose(permuted @ permuted.T, np.eye(3), atol=1e-12):
            raise ValueError(f"{view} permuted basis is not orthonormal")
        back = permuted[:, list(_CAMERA_PERMUTATION)]      # undo the column permutation
        if not np.allclose(back, basis, atol=1e-12):
            raise ValueError(f"{view} column permutation does not round-trip to the contract basis")
        matrices.append(permuted)
    return torch.as_tensor(np.stack(matrices), dtype=torch.float64)


def documented_plane_images(sample, dataset,
                            view_order: Sequence[str] = R2_VIEW_ORDER) -> np.ndarray:
    """Return canonical (V, C, H, W) planes without applying another flip.

    scripts/data/build_canonical_tensors.py applies the frozen image-plane
    operator [[-1, 0], [0, 1]] exactly once while ingesting delivered DR2 FITS
    products. CanonicalDataset tensors are therefore already in the canonical
    model-input frame. Applying an additional horizontal flip here would undo
    that correction and silently put pixels in a different frame from the
    camera matrices. This function deliberately performs no spatial transform.
    """
    planes = []
    for view in view_order:
        normalised = np.asarray(dataset.model_input(sample, view), dtype=np.float32)
        planes.append(np.ascontiguousarray(normalised))
    stacked = np.stack(planes, axis=0)
    if stacked.ndim != 4:
        raise ValueError(f"expected (V, C, H, W), got {stacked.shape}")
    if not np.isfinite(stacked).all():
        raise ValueError("model images contain non-finite values")
    return stacked

def target_volume_model_axes(mass: np.ndarray) -> np.ndarray:
    """Stored ``(x, y, z)`` target cube -> model ``(z, y, x)`` axis order.

    The transpose is its own inverse and is the *only* permitted re-expression:
    it relabels array axes, it never rotates the cube. Both conventions
    describe the same physical 80 kpc domain centred on ``SubhaloPos``.
    """
    arr = np.asarray(mass)
    if arr.ndim != 3 or arr.shape[0] != arr.shape[1] or arr.shape[0] != arr.shape[2]:
        raise ValueError(f"target must be a cubic (N, N, N) array, got {arr.shape}")
    return np.ascontiguousarray(arr.transpose(2, 1, 0))


def mass_convention() -> Dict[str, str]:
    """The mass convention this adapter emits, stated once."""
    return {
        "target_prob": "unit-sum mass fraction over the 64^3 cube, (z, y, x) axis order",
        "target_log_mass": "natural logarithm of the in-domain stellar mass in Msun",
        "inverse": "prediction volumes are prob * exp(log_mass)",
        "not_log10": ("log10 anywhere in this path is a factor-of-1e24 error; "
                      "R2OM3D and gcbpu.volumes both invert with exp"),
    }


def to_r2_inputs(sample, config,
                 dataset=None, view_order: Sequence[str] = R2_VIEW_ORDER,
                 allow_unverified_projection_loss: bool = False) -> Dict[str, object]:
    """Convert one canonical ``TensorSample`` into R2-OM3D inputs and targets.

    ``dataset`` must expose ``model_input(sample, view)`` (``CanonicalDataset``
    does). ``config`` is an :class:`galfold.r2_om3d.R2OM3DConfig`; the adapter
    refuses a configuration that does not describe the canonical target rather
    than silently resizing. There is no projection loss in R2's objective, so
    ``allow_unverified_projection_loss`` exists only for signature parity and
    is ignored: passing it does not enable anything.
    """
    del allow_unverified_projection_loss  # no projection term exists to enable
    bands = len(CC.BANDS)
    n_view = len(view_order)
    planes = documented_plane_images(sample, dataset)          # (V, C, H, W)
    v_dim, c_dim, height, width = planes.shape
    if (v_dim, c_dim) != (n_view, bands):
        raise ValueError(f"expected {n_view} views x {bands} bands, got {(v_dim, c_dim)}")
    if config.image_size != height or config.image_size != width:
        raise ValueError(f"config.image_size {config.image_size} does not match the stored "
                         f"{height}x{width} planes; no silent resize is permitted")
    if config.n_bands != bands:
        raise ValueError(f"config.n_bands {config.n_bands} does not match the contract bands "
                         f"{bands}")
    if config.n_views != n_view:
        raise ValueError(f"config.n_views {config.n_views} does not match the R2 view order "
                         f"({n_view} views)")

    mass_xyz = np.asarray(sample.target_mass, dtype=np.float64)   # (x, y, z), Msun
    if mass_xyz.shape != (config.vox,) * 3:
        raise ValueError(f"target shape {mass_xyz.shape} does not match config.vox {config.vox}")
    if not np.isfinite(mass_xyz).all():
        raise ValueError("target contains non-finite voxels")
    if mass_xyz.sum() <= 0:
        raise ValueError("target has zero in-domain mass; a normalised distribution is undefined")
    total = float(mass_xyz.sum())
    prob_zyx = target_volume_model_axes(mass_xyz) / total

    # Every canonical cell is present by contract; the band mask states that
    # fact explicitly so absence, if it ever occurs, is declared not blended.
    band_mask = np.ones((n_view, bands), dtype=np.float32)

    meta = dict(getattr(sample, "metadata", {}) or {})
    diagnostics = dict(meta.get("target_diagnostics") or {})
    populations = dict(meta.get("populations") or {})
    genuine = populations.get("genuine_mass_msun")
    out_of_domain = diagnostics.get("out_of_domain_mass_msun")
    if genuine is None and diagnostics.get("total_stellar_mass_msun") is not None:
        genuine = diagnostics["total_stellar_mass_msun"]
    if out_of_domain is None and genuine is not None:
        out_of_domain = float(genuine) - total

    cameras = r2_camera_matrices(view_order)
    return {
        "images": np.ascontiguousarray(planes[None], dtype=np.float32),    # (1, V, C, H, W)
        "cameras": cameras,                                                # (V, 3, 3)
        "available": np.ones((1, n_view), dtype=bool),
        "band_mask": band_mask[None],                                      # (1, V, C)
        "target_prob": np.ascontiguousarray(prob_zyx.reshape(1, 1, *prob_zyx.shape)),
        "target_log_mass": np.array([math.log(total)], dtype=np.float64),  # natural log
        "in_domain_mass_msun": total,
        "metadata": {
            "galaxy_id": int(sample.galaxy_id),
            "partition": str(sample.partition),
            "snapshot": int(getattr(sample, "snapshot", CC.SNAPSHOT)),
            "n_views": n_view,
            "n_bands": bands,
            "views_used": list(view_order),
            "views_excluded": list(EXCLUDED_VIEWS),
            "exclusion_reason": ("O5 is antipodal to O4 and is retained by the dataset as a "
                                 "control; the R2 architecture contract fixes the model input "
                                 "at O1-O4"),
            "image_frame_contract": "canonical tensor frame; frozen 2D image-plane transform applied exactly once at ingestion",
            "image_transform_applied_by_adapter": False,
            "camera_convention": ("contract basis rows (pixel_x, pixel_y, camera_forward); "
                                  f"columns permuted {camera_permutation()} to (z, y, x) "
                                  "for R2's lifting"),
            "target_axis_transform": "stored (x, y, z) -> model (z, y, x) via transpose(2, 1, 0)",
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
            "mass_convention": mass_convention(),
        },
    }
