"""Geometry-aware voxel/cell lifting and reliability-aware view fusion.

Image features from every view are back-projected onto the 3-D voxel cells
through the *actual camera basis* of that view (orthographic camera,
``docs/CAMERA_FRAME_CONTRACT.md``): each voxel centre is mapped to its
pixel in each view and the multi-scale feature map is sampled bilinearly
(``grid_sample``), so spatial image structure is preserved into spatial
Single representations — no global pooling.

Fusion across views is reliability-aware rather than a plain mean:

1. a confidence gate per (cell, view) is computed from the sampled
   feature, the camera-geometry descriptor, the number of valid views and
   the per-view input quality (S/N or reliability supplied by the data
   contract) — never from a view index;
2. the fused Single is the confidence-weighted mean of the view features;
3. the weighted variance across views (view disagreement) and the coverage
   (sum of weights, number of valid views) are appended as explicit
   channels, so the reasoner knows *where* the views disagree and *where*
   no evidence exists.

Coordinates are in array-axis order (see ``geometry.py``): the voxel at
array index (i, j, k) has coordinate ((i+0.5)/G*2-1, ...) * E, which makes
view ``k`` of the npz convention (``views[k] == volume.sum(axis=k)``)
exactly the camera ``geometry.axis_basis(k)``.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from .contracts import GeometryStatus, Modality, ModalityError
from .geometry import BASIS_FEAT_DIM, GEOMETRY, basis_features, npz_bases, pixel_coords


class MultiScaleSpectralEncoder(nn.Module):
    """Shared-weight multi-scale encoder over (view, band) image planes.

    * one stem per plane, a learned *band* embedding (central wavelength or
      band id — spectral identity is embedded, never assumed) and a
      camera-geometry embedding (``basis_features``), so the encoder is
      conditioned on the real camera and is permutation-aware over views;
    * missing views / bands are masked explicitly (features zeroed, band
      fusion normalised by the number of valid bands);
    * three scales (1, 1/2, 1/4) are produced with GroupNorm-bounded
      activations; the full-resolution scale is what the lifting samples.
    """

    SCALES = (1, 2, 4)

    def __init__(self, in_channels: int = 1, width: int = 32, n_bands: int = 8):
        super().__init__()
        self.in_channels, self.width = in_channels, width
        self.band_embedding = nn.Embedding(n_bands, width)
        self.camera_embedding = nn.Sequential(nn.Linear(BASIS_FEAT_DIM, width), nn.SiLU(),
                                              nn.Linear(width, width))
        self.quality_embedding = nn.Sequential(nn.Linear(1, width // 4), nn.SiLU(),
                                               nn.Linear(width // 4, width))
        self.stem = nn.Sequential(nn.Conv2d(in_channels, width, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        chans = [width, width * 2, width * 4]
        self.levels = nn.ModuleList()
        for lvl in range(1, len(self.SCALES)):
            in_c, out_c = chans[lvl - 1], chans[lvl]
            self.levels.append(nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(out_c, out_c, 3, padding=1), nn.SiLU()))
        self.norms = nn.ModuleList([nn.GroupNorm(8, c) for c in chans])
        self.out_channels = chans

    def forward(self, images: torch.Tensor, view_mask: torch.Tensor,
                band_ids: torch.Tensor, band_mask: torch.Tensor,
                view_bases: torch.Tensor, view_quality: Optional[torch.Tensor] = None
                ) -> Dict[int, list]:
        """images (B, V, Cb, H, W); view_mask (B, V); band_ids/band_mask (B, V, Cb);
        view_bases (B, V, 3, 3) or (V, 3, 3); view_quality (B, V) in [0, 1] or None.

        Returns ``{scale: [ (B, C_s, H_s, W_s) per view ]}``.
        """
        B, V, Cb, H, W = images.shape
        if view_bases.dim() == 2 or view_bases.shape[0] != B:  # shared cameras
            view_bases = view_bases.unsqueeze(0).expand(B, -1, -1, -1)
        feats: Dict[int, list] = {s: [] for s in self.SCALES}
        if view_quality is None:
            view_quality = torch.ones(B, V, device=images.device, dtype=images.dtype)
        for v in range(V):
            vm = view_mask[:, v].float().view(B, 1, 1, 1)
            plane = []
            for b in range(Cb):
                bm = band_mask[:, v, b].float().view(B, 1, 1, 1)
                x = self.stem(images[:, v, b:b + 1]) + self.band_embedding(band_ids[:, v, b])[:, :, None, None]
                plane.append(x * bm)
            n_valid = band_mask[:, v].float().sum(dim=1)
            valid = n_valid.clamp(min=1.0).view(B, 1, 1, 1)
            any_band = (n_valid > 0).float().view(B, 1, 1, 1)
            x0 = self.norms[0](torch.stack(plane, dim=1).sum(dim=1) / valid)
            cam = self.camera_embedding(basis_features(view_bases[:, v]))[:, :, None, None]
            q = self.quality_embedding(view_quality[:, v:v + 1])[:, :, None, None]
            cur = (x0 + cam + q) * vm * any_band  # a view with no valid band carries no information
            feats[1].append(cur)
            for lvl, down in enumerate(self.levels, start=1):
                cur = self.norms[lvl](down(cur)) * vm
                feats[self.SCALES[lvl]].append(cur)
        return feats


class GeometryAwareLifting(nn.Module):
    """Lift multi-view multi-scale features onto a G^3 voxel grid."""

    def __init__(self, grid: int = 16, half_extent: float = 16.13, width: int = 32, with_gate: bool = True):
        super().__init__()
        self.grid, self.half_extent = grid, half_extent
        self.geometry = GEOMETRY
        self.with_gate = with_gate
        c = (torch.arange(grid) + 0.5) / grid * 2 - 1
        c0, c1, c2 = torch.meshgrid(c, c, c, indexing="ij")
        self.register_buffer("coords", torch.stack((c0.reshape(-1), c1.reshape(-1), c2.reshape(-1)),
                                                   dim=1) * half_extent, persistent=False)
        self.register_buffer("npz_bases", npz_bases(), persistent=False)
        self.gate = nn.Sequential(nn.Linear(width + BASIS_FEAT_DIM + 3, width), nn.SiLU(),
                                  nn.Linear(width, 1)) if with_gate else None
        self.out_channels = width + 2

    def forward(self, feats: Dict[int, list], image_size: int, image_half_extent: Optional[float] = None,
                view_bases: Optional[torch.Tensor] = None, view_mask: Optional[torch.Tensor] = None,
                view_quality: Optional[torch.Tensor] = None, scale: int = 1) -> dict:
        """Lift encoder features to spatial Single representations.

        Returns ``singles`` (B, N, C+2) = gated view mean + [disagreement,
        coverage], ``coords`` (N, 3) array-axis coordinates, ``support`` (B, N),
        ``confidence`` (B, V, N) per-view gates.
        """
        maps = [m if m.dim() == 4 else m.unsqueeze(1) for m in feats[scale]]
        B, V = maps[0].shape[0], len(maps)
        C = maps[0].shape[1]
        if maps[0].shape[-1] != image_size:
            raise ValueError(f"feature size {maps[0].shape[-1]} != image_size {image_size}")
        device = maps[0].device
        ihe = image_half_extent or self.half_extent
        coords = self.coords.to(device)
        N = coords.shape[0]
        if view_bases is None:
            bases = self.npz_bases.to(device)[[v % 3 for v in range(V)]].unsqueeze(0).expand(B, V, 3, 3)
        else:
            bases = view_bases.to(device)
            if bases.dim() == 2:
                bases = bases.unsqueeze(0).unsqueeze(0)
            if bases.shape[0] != B:
                bases = bases.unsqueeze(0).expand(B, -1, -1, -1) if bases.dim() == 3 else bases.expand(B, -1, -1, -1)
            bases = bases.expand(B, V, 3, 3)
        vmask = torch.ones(B, V, device=device) if view_mask is None else view_mask.to(device).float()
        quality = torch.ones(B, V, device=device) if view_quality is None else view_quality.to(device)
        shared = view_bases is None or view_bases.dim() == 2 or view_bases.shape[0] != B
        geo = basis_features(bases.reshape(-1, 3, 3)).reshape(B, V, BASIS_FEAT_DIM)
        support = vmask.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        gs = torch.nn.functional.grid_sample
        sampled = []
        for v in range(V):
            if shared:  # grid (B, N, 1, 2) -> output (B, C, N, 1)
                pix = pixel_coords(coords, bases[0, v], ihe).view(1, N, 1, 2).expand(B, N, 1, 2)
                s = gs(maps[v], pix, align_corners=False).reshape(B, C, N).permute(0, 2, 1)
            else:
                s = torch.stack([
                    gs(maps[v][b:b + 1], pixel_coords(coords, bases[b, v], ihe).view(1, N, 1, 2),
                       align_corners=False).reshape(C, N).t() for b in range(B)])
            sampled.append(s)
        sampled = torch.stack(sampled, dim=1)  # (B, V, N, C)
        g_in = torch.cat([sampled, geo.unsqueeze(2).expand(-1, -1, N, -1),
                          vmask.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, -1),
                          quality.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, N, -1),
                          support.unsqueeze(-1).unsqueeze(-1).expand(-1, V, N, -1) / V], dim=-1)  # C + 18 + 3
        if self.gate is not None:
            gate = torch.sigmoid(self.gate(g_in)) * vmask.unsqueeze(-1).unsqueeze(-1) * quality.unsqueeze(-1).unsqueeze(-1)
        else:  # plain validity weights (used where only the splat is needed)
            gate = vmask.unsqueeze(-1).unsqueeze(-1).expand_as(sampled).to(sampled.dtype) * quality.unsqueeze(-1).unsqueeze(-1)
        gate = gate / gate.sum(dim=1, keepdim=True).clamp(min=1e-6)  # normalised over valid views
        fused = (gate * sampled).sum(dim=1)
        var = (gate * (sampled - fused.unsqueeze(1)) ** 2).sum(dim=1).mean(dim=-1, keepdim=True)
        cover = gate.max(dim=1).values  # (B, N, 1) peak per-cell reliability
        singles = torch.cat([fused, var, cover], dim=-1)
        return {"singles": singles, "support": support.expand(B, N), "coords": coords,
                "scale": scale, "geometry": self.geometry, "half_extent": self.half_extent,
                "confidence": gate.squeeze(-1), "disagreement": var.squeeze(-1)}

    def splat_maps_per_view(self, images: torch.Tensor, image_half_extent: Optional[float] = None,
                            view_bases: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Per-view (B, V, C, H, W) maps -> (B, N, V*C) sampled at each cell's pixel."""
        if images.dim() == 4:
            images = images.unsqueeze(2)
        B, V, C, H, W = images.shape
        device = images.device
        ihe = image_half_extent or self.half_extent
        coords = self.coords.to(device)
        N_ = coords.shape[0]
        if view_bases is None:
            bases = self.npz_bases.to(device)[[v % 3 for v in range(V)]].unsqueeze(0).expand(B, V, 3, 3)
        else:
            bases = view_bases.to(device)
            if bases.dim() == 2:
                bases = bases.unsqueeze(0)
            if bases.shape[0] != B:
                bases = bases.unsqueeze(0).expand(B, -1, -1, -1)
            bases = bases.expand(B, V, 3, 3)
        shared = view_bases is None or view_bases.dim() == 2 or view_bases.shape[0] != B
        out = []
        for v in range(V):
            if shared:
                pix = pixel_coords(coords, bases[0, v], ihe).view(1, N_, 1, 2).expand(B, N_, 1, 2)
                s = torch.nn.functional.grid_sample(images[:, v], pix, align_corners=False).reshape(B, C, N_)
            else:
                s = torch.stack([torch.nn.functional.grid_sample(
                    images[b:b + 1, v], pixel_coords(coords, bases[b, v], ihe).view(1, N_, 1, 2),
                    align_corners=False).reshape(C, N_) for b in range(B)])
            out.append(s.permute(0, 2, 1))
        return torch.cat(out, dim=-1)
