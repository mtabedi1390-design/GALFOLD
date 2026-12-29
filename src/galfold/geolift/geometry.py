"""Camera geometry for GeoLift-HVAE-PR.

Conventions (docs/CAMERA_FRAME_CONTRACT.md, row vectors):

    x_camera = (x_sim - c) @ M,     M = [u v n]   (columns)

* ``n`` is the line-of-sight axis (the volume is integrated along n),
* ``u`` is the image ROW direction, ``v`` the image COLUMN direction,
* the image plane is spanned by (u, v); all three are orthonormal.

Every operator in this module is differentiable and either exactly
mass-conserving or reports the mass it could not represent:

* :func:`project_points` — bilinear splat of point masses onto the image:
  each point inside the field of view deposits its whole mass (bilinear
  weights sum to one) so ``sum(image) == sum(mass_in_fov)`` exactly; mass
  projected outside the image is returned, never dropped silently.
* :func:`project_volume` — the same splat applied to voxel centres. For an
  axis-aligned basis with ``H == W == G`` and ``image_half_extent ==
  half_extent`` every voxel centre lands exactly on a pixel centre and the
  result is *identical* to the axis sum used by the npz convention
  (regression-tested). For general bases it is a differentiable
  orthographic projection with sub-voxel smoothing documented as an
  assumption.
* :func:`pixel_coords` — volume-frame points -> normalised ``grid_sample``
  coordinates used by the geometry-aware lifting.

The absolute camera gauge (roll / parity / depth sign) against DR2 headers
remains UNVERIFIED (``GeometryStatus.camera_gauge_verified == False``); this
module only guarantees internal consistency.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

from .contracts import GeometryStatus

GEOMETRY = GeometryStatus()
BASIS_FEAT_DIM = 18


def orthonormal_basis(los: torch.Tensor, roll: float = 0.0) -> torch.Tensor:
    """Return M = [u v n] (3, 3) for a line of sight ``los`` (3,).

    ``roll`` rotates (u, v) inside the image plane. The construction is
    deterministic (Householder-free, no branch on the polar axis).
    """
    n = torch.as_tensor(los, dtype=torch.float32).reshape(3)
    n = n / n.norm().clamp(min=1e-9)
    helper = torch.tensor([0.0, 0.0, 1.0]) if n.abs()[2] < 0.9 else torch.tensor([1.0, 0.0, 0.0])
    u = torch.linalg.cross(helper, n)
    u = u / u.norm().clamp(min=1e-9)
    v = torch.linalg.cross(n, u)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        u2 = c * u + s * v
        v = -s * u + c * v
        u = u2
    return torch.stack((u, v, n), dim=1)


def axis_basis(axis: int) -> torch.Tensor:
    """npz convention: view ``k`` integrates volume axis ``k``.

    Row direction = the smaller of the two remaining axes, column
    direction = the larger (matches ``views[k] = volume.sum(axis=k)``).
    """
    others = [a for a in range(3) if a != axis]
    u = torch.zeros(3); u[others[0]] = 1.0
    v = torch.zeros(3); v[others[1]] = 1.0
    n = torch.zeros(3); n[axis] = 1.0
    return torch.stack((u, v, n), dim=1)


def npz_bases() -> torch.Tensor:
    """(3, 3, 3) camera bases of the three npz views (volume frame)."""
    return torch.stack([axis_basis(a) for a in range(3)], dim=0)


def random_bases(n: int, generator: Optional[torch.Generator] = None,
                 device: Optional[torch.device] = None) -> torch.Tensor:
    """``n`` uniformly random rotations (Haar) as [u v n] column bases."""
    g = generator
    q = torch.randn(n, 4, generator=g, device=device)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    rot = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(n, 3, 3)
    return rot.transpose(-1, -2).contiguous()  # columns = camera axes in volume frame


def _pix_from_plane(uv: torch.Tensor, n_pix: int, image_half_extent: float) -> torch.Tensor:
    """Plane coordinate (pixels, align_corners=False) of camera coords uv."""
    return (uv / image_half_extent + 1.0) * 0.5 * n_pix - 0.5


def project_points(coords: torch.Tensor, masses: torch.Tensor, basis: torch.Tensor,
                   n_pix: int, image_half_extent: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mass-conserving bilinear splat of point masses onto an image.

    coords: (N, 3) volume-frame positions; masses: (N,); basis: (3, 3)
    columns [u v n]. Returns ``(image (n_pix, n_pix), mass_outside)`` where
    ``image.sum() + mass_outside == masses.sum()`` up to float round-off.
    """
    basis = basis.to(coords.dtype)
    uv = coords @ basis[:, :2]  # (N, 2): (row coord u, col coord v)
    fp = _pix_from_plane(uv, n_pix, image_half_extent)
    # a point is inside when its own pixel centre lies within the image
    # extent; neighbours with zero weight may fall off the edge harmlessly.
    inside = (fp[:, 0] >= -0.5) & (fp[:, 0] <= n_pix - 0.5) & \
             (fp[:, 1] >= -0.5) & (fp[:, 1] <= n_pix - 0.5)
    i0 = torch.floor(fp[:, 0]).long(); j0 = torch.floor(fp[:, 1]).long()
    fi = (fp[:, 0] - i0.to(fp.dtype)).clamp(0.0, 1.0)
    fj = (fp[:, 1] - j0.to(fp.dtype)).clamp(0.0, 1.0)
    img = torch.zeros(n_pix * n_pix, dtype=masses.dtype, device=masses.device)
    idx = torch.arange(masses.numel(), device=masses.device)
    sel = idx[inside]
    deposited = torch.zeros((), dtype=masses.dtype, device=masses.device)
    if sel.numel():
        i0s, j0s, fis, fjs, ms = i0[sel], j0[sel], fi[sel], fj[sel], masses[sel]
        for di, dj, w in ((0, 0, (1 - fis) * (1 - fjs)), (1, 0, fis * (1 - fjs)),
                          (0, 1, (1 - fis) * fjs), (1, 1, fis * fjs)):
            ii, jj = i0s + di, j0s + dj
            ok = (ii >= 0) & (ii < n_pix) & (jj >= 0) & (jj < n_pix)
            dep = (ms * w)[ok]
            img.index_add_(0, ii[ok] * n_pix + jj[ok], dep)
            deposited = deposited + dep.sum()
    # exact by construction: whatever was not deposited is outside the field of view
    outside = masses.sum() - deposited
    return img.view(n_pix, n_pix), outside


def project_volume(volume: torch.Tensor, basis: torch.Tensor,
                   n_pix: Optional[int] = None,
                   image_half_extent: Optional[float] = None,
                   half_extent: float = 16.13) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable orthographic projection of a mass volume (G, G, G).

    Coordinates are in *array-axis order*: the voxel at array index
    (i, j, k) sits at ``((i+0.5)/G*2-1, (j+0.5)/G*2-1, (k+0.5)/G*2-1) * E``
    so that ``project_volume(v, axis_basis(k)) == v.sum(axis=k)`` exactly
    (the npz convention). Voxel centres are splatted as point masses (see
    module docstring). The default image covers the same physical extent as
    the volume, which is exact for axis-aligned bases; for rotated bases
    pass ``image_half_extent >= sqrt(3) * half_extent`` to keep all mass.
    """
    G = volume.shape[-1]
    n_pix = n_pix or G
    ihe = image_half_extent or half_extent
    c = (torch.arange(G, device=volume.device, dtype=volume.dtype) + 0.5) / G * 2 - 1
    c0, c1, c2 = torch.meshgrid(c, c, c, indexing="ij")
    coords = torch.stack((c0.reshape(-1), c1.reshape(-1), c2.reshape(-1)), dim=1) * half_extent
    return project_points(coords, volume.reshape(-1), basis, n_pix, ihe)


def pixel_coords(points: torch.Tensor, basis: torch.Tensor, image_half_extent: float
                 ) -> torch.Tensor:
    """Normalised ``grid_sample`` coords (N, 2) = (x_col, y_row) of points."""
    uv = points @ basis[:, :2]
    x_col = (uv[:, 1] / image_half_extent).clamp(-1.0, 1.0)
    y_row = (uv[:, 0] / image_half_extent).clamp(-1.0, 1.0)
    return torch.stack((x_col, y_row), dim=-1)


def basis_features(basis: torch.Tensor) -> torch.Tensor:
    """Geometric descriptor of a camera (3x3 -> 18 dims).

    Elementwise products of the camera axes (u*u, v*v, n*n, u*v, u*n, v*n):
    a rotation-equivariant embedding of the camera orientation that lets
    the encoder condition on *geometry*, never on a view index.
    """
    u, v, n = basis[:, 0], basis[:, 1], basis[:, 2]
    return torch.cat([(u * u), (v * v), (n * n), (u * v), (u * n), (v * n)], dim=-1)
