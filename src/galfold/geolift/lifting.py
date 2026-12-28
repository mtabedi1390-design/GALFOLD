"""Geometry-aware voxel/cell lifting (Student path, stage 2).

Back-projects multi-scale image features onto 3D voxel cells along each
view's line of sight, producing per-cell spatial Single representations.

Camera convention (docs/CAMERA_FRAME_CONTRACT.md, row vectors):
    x_camera = (x_sim - c) @ M,  M = [u v n]  (columns u, v, n).
A voxel center x in the volume frame projects into view v's image at
    (u, v) components of x @ M_v, mapped to normalized image coordinates
    by the shared pixel grid. This preserves the spatial image structure:
each cell aggregates the bilinearly sampled features of every valid view at
its projected position (orthographic camera, the geometry in which the
retained npz views were produced).

For the retained npz dataset the volume frame IS the camera frame and the
three view bases are axis permutations (view k integrates axis k); the
verified convention is asserted in data.py. The module accepts arbitrary
bases for future DR2 cameras; ``GeometryStatus.camera_gauge_verified``
remains False (roll/parity/depth-sign unverified).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from .contracts import GeometryStatus, Modality, ModalityError


def view_pixel_coords(voxel_centers: torch.Tensor, basis: torch.Tensor,
                      half_extent: float, image_size: int) -> torch.Tensor:
    """Map volume-frame voxel centers to normalized image coords for grid_sample.

    voxel_centers: (N, 3); basis: (3, 3) columns [u, v, n] in volume frame,
    where u is the image ROW direction and v the image COL direction.
    With align_corners=False, pixel centers map exactly to normalized
    coords comp/half_extent, so the mapping is exact for every H, W.
    grid_sample grid convention: grid[..., 0] = x -> W (columns),
    grid[..., 1] = y -> H (rows); returns (N, 2) = (x_col, y_row).
    """
    u = voxel_centers @ basis[:, 0]  # row direction component
    v = voxel_centers @ basis[:, 1]  # col direction component
    x_col = (v / half_extent).clamp(-1.0, 1.0)
    y_row = (u / half_extent).clamp(-1.0, 1.0)
    return torch.stack((x_col, y_row), dim=-1)


def volume_view_basis(axis: int) -> torch.Tensor:
    """Camera basis of npz view ``axis`` in the volume frame.

    View k integrates volume axis k, so the line of sight is the k-th
    coordinate axis and the image plane is the other two axes in row-major
    (row = smaller index, col = larger index), matching views[k] = sum(axis=k).
    These are bookkeeping permutations in the volume's own frame (det +/-1);
    the physical camera rotation recorded in the npz (``rotation``, the
    matrix applied to particles as pr = p @ R) is a proper rotation.
    """
    los = torch.zeros(3)
    los[axis] = 1.0
    others = [a for a in range(3) if a != axis]
    u = torch.zeros(3); u[others[0]] = 1.0
    v = torch.zeros(3); v[others[1]] = 1.0
    return torch.stack((u, v, los), dim=1)  # columns [u, v, n]


class GeometryAwareLifting(nn.Module):
    """Lift multi-view multi-scale features onto a G^3 voxel grid."""

    def __init__(self, grid: int = 16, half_extent: float = 16.13,
                 merge: str = "mean"):
        super().__init__()
        self.grid = grid
        self.half_extent = half_extent
        self.merge = merge
        self.geometry = GeometryStatus()
        centers = torch.linspace(-1.0, 1.0, grid + 1)[:-1] + 1.0 / grid
        self.register_buffer("voxel_centers", centers, persistent=False)
        self.register_buffer("npz_bases", torch.stack(
            [volume_view_basis(a) for a in range(3)]), persistent=False)

    def _grid_centers(self, device) -> torch.Tensor:
        g = self.grid
        cz, cy, cx = torch.meshgrid(
            self.voxel_centers.to(device), self.voxel_centers.to(device),
            self.voxel_centers.to(device), indexing="ij")
        return torch.stack((cx.reshape(-1), cy.reshape(-1), cz.reshape(-1)), dim=1) * self.half_extent

    def forward(self, feats: Dict[int, list], image_size: int,
                view_bases: Optional[torch.Tensor] = None,
                view_mask: Optional[torch.Tensor] = None,
                scale: int = 1, extra_conf: Optional[torch.Tensor] = None):
        """Lift encoder features to spatial Single representations.

        feats[1]: list over views of (B, C, H, W) feature maps.
        view_bases: (B, V, 3, 3) volume-frame camera bases; None uses the
        verified npz axis-permutation bases.
        view_mask: (B, V) validity; None = all valid.
        Returns dict with ``singles`` (B, G^3, C), ``support`` (B, G^3),
        ``coords`` (G^3, 3), ``scale``.
        """
        maps = [m if m.dim() == 4 else m.unsqueeze(1) for m in feats[scale]]
        B, V = maps[0].shape[0], len(maps)
        C, H, W = maps[0].shape[1:]
        if H != image_size:
            raise ValueError(f"feature size {H} != image_size {image_size}")
        device = maps[0].device
        coords = self._grid_centers(device)  # (N, 3), N = G^3
        N = coords.shape[0]
        if view_bases is None:
            idx = [v % 3 for v in range(V)]
            bases = self.npz_bases.to(device)[idx].unsqueeze(0).expand(B, V, 3, 3)
        else:
            bases = view_bases.to(device)
        if view_mask is None:
            vmask = torch.ones(B, V, device=device)
        else:
            vmask = view_mask.to(device).float()
        acc = torch.zeros(B, N, C, device=device)
        wsum = torch.zeros(B, N, 1, device=device)
        for v in range(V):
            m = maps[v]
            basis = bases[0, v] if bases.shape[0] == 1 else bases[:, v]
            per_b = []
            for b in range(B):
                if basis.dim() == 2:
                    pix = view_pixel_coords(coords, basis, self.half_extent, image_size)
                else:
                    pix = view_pixel_coords(coords, basis[b], self.half_extent, image_size)
                s = torch.nn.functional.grid_sample(
                    m[b:b + 1], pix.view(1, 1, N, 2), align_corners=False)
                # (1, C, 1, N) -> (N, C)
                per_b.append(s[0].reshape(s.shape[1], N).t())
            sampled = torch.stack(per_b)  # (B, N, C)
            w = vmask[:, v].view(B, 1, 1)
            acc = acc + sampled * w
            wsum = wsum + w
        valid = wsum.clamp(min=1.0)
        singles = acc / valid
        support = wsum.squeeze(-1)
        return {"singles": singles, "support": support, "coords": coords,
                "scale": scale, "geometry": self.geometry,
                "half_extent": self.half_extent}

    def splat_images_to_cells(self, images: torch.Tensor, image_size: int,
                              view_bases=None, view_mask=None) -> torch.Tensor:
        """Bilinearly splat arbitrary per-view (B, V, H, W) maps onto cells.

        Used by the recycling loop to back-project residual maps onto cells
        (the transposed direction of lifting). Same geometry, no mixing.
        """
        B, V, H, W = images.shape
        feats = {1: [images[:, v:v + 1] for v in range(V)]}
        out = self.forward(feats, image_size, view_bases, view_mask, scale=1)
        return out["singles"]

    def splat_maps_per_view(self, images: torch.Tensor, image_size: int,
                            view_mask=None) -> torch.Tensor:
        """Splat (B, V, C, H, W) per-view channel maps WITHOUT cross-view mean.

        Returns (B, N, V*C): each cell carries the bilinear sample of every
        view's channel map at the cell's projected position — per-view
        feedback features for the recycling loop.
        """
        if images.dim() == 4:  # (B, V, H, W) -> (B, V, 1, H, W)
            images = images.unsqueeze(2)
        B, V, C, H, W = images.shape
        N = self.grid ** 3
        device = images.device
        coords = self._grid_centers(device)
        bases = self.npz_bases.to(device)  # (3, 3, 3) volume-frame view bases
        out = torch.zeros(B, N, V * C, device=device)
        for v in range(V):
            basis = bases[v]
            pix = view_pixel_coords(coords, basis, self.half_extent, image_size)
            for c in range(C):
                s = torch.nn.functional.grid_sample(
                    images[:, v, c:c + 1], pix.view(1, 1, N, 2).expand(B, 1, N, 2),
                    align_corners=False)
                out[:, :, v * C + c] = s.reshape(B, N)
        return out
