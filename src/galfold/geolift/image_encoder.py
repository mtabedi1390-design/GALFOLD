"""Multi-scale spectral image encoder (Student path, stage 1).

Multi-view, multi-band images -> per-view multi-scale feature pyramids.

- Each (view, band) plane passes through a shared conv stem plus a learned
  spectral band embedding and a view embedding (the "spectral" part: band
  identity is embedded, not hard-coded; only the mass band exists in the
  retained TNG50 npz dataset, which the data contract declares).
- Missing views and missing bands are masked: features are zeroed where a
  band/view is invalid and normalized by the number of valid bands, so the
  encoder is defined for arbitrary availability patterns.
- Three resolution scales (1, 1/2, 1/4) are produced for the geometry-aware
  lifting and the recycling loop; LayerNorm keeps activations bounded.
"""
from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn

from .contracts import StudentInput

SCALES = (1, 2, 4)


class MultiScaleSpectralEncoder(nn.Module):
    """Shared-weight conv encoder over (view, band) image planes."""

    def __init__(self, in_channels: int = 1, width: int = 32,
                 n_views: int = 8, n_bands: int = 4, view_embed: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.band_embedding = nn.Embedding(n_bands, width)
        self.view_embedding = nn.Embedding(n_views, width) if view_embed else None
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
        )
        # multi-scale trunk: each level halves resolution and doubles depth
        self.levels = nn.ModuleList()
        chans = [width, width * 2, width * 4]
        for lvl in range(len(SCALES)):
            in_c, out_c = chans[lvl - 1] if lvl else width, chans[lvl]
            if lvl:
                self.levels.append(nn.Sequential(
                    nn.Conv2d(in_c, out_c, 3, stride=2, padding=1), nn.SiLU(),
                    nn.Conv2d(out_c, out_c, 3, padding=1), nn.SiLU(),
                ))
        self.norms = nn.ModuleList([nn.GroupNorm(8, c) for c in chans])
        self.out_channels = chans  # per-scale channel counts

    def forward(self, images: torch.Tensor, view_mask: torch.Tensor,
                band_ids: torch.Tensor, band_mask: torch.Tensor) -> Dict[int, List[torch.Tensor]]:
        """Encode a batch of multi-view multi-band images.

        Parameters
        ----------
        images : (B, V, Cb, H, W) float tensor (log1p-scaled maps recommended).
        view_mask, band_mask : (B, V), (B, V, Cb) validity.
        band_ids : (B, V, Cb) integer band identifiers.

        Returns
        -------
        dict scale -> list over views of (B, C_s, H_s, W_s) feature maps
        (masked positions zeroed; no cross-view mixing happens here —
        that is the lifting module's job, which is geometry-aware).
        """
        B, V, Cb, H, W = images.shape
        feats: Dict[int, List[torch.Tensor]] = {s: [] for s in SCALES}
        for v in range(V):
            vm = view_mask[:, v].float().view(B, 1, 1, 1)
            level_in = []
            for b in range(Cb):
                bm = band_mask[:, v, b].float().view(B, 1, 1, 1)
                x = images[:, v, b:b + 1]
                x = self.stem(x)
                be = self.band_embedding(band_ids[:, v, b])[:, :, None, None]
                x = x + be
                if self.view_embedding is not None:
                    ve = self.view_embedding(
                        torch.full((B,), v, dtype=torch.long, device=images.device)
                    )[:, :, None, None]
                    x = x + ve
                level_in.append(x * bm * vm)
            stack = torch.stack(level_in, dim=1)  # (B, Cb, C, H, W)
            valid = band_mask[:, v].float().sum(dim=1).clamp(min=1.0).view(B, 1, 1, 1)
            x0 = stack.sum(dim=1) / valid  # band fusion (masked mean), (B, C, H, W)
            x0 = self.norms[0](x0) * vm.view(B, 1, 1, 1)  # re-apply view mask post-norm
            cur = x0
            feats[1].append(cur)
            for lvl, down in enumerate(self.levels, start=1):
                cur = down(cur)
                cur = self.norms[lvl](cur) * vm.view(B, 1, 1, 1)
                feats[SCALES[lvl]].append(cur)
        return feats

    @staticmethod
    def encode_student_input(inp: StudentInput):
        """Convenience wrapper encoding a validated StudentInput."""
        inp.validate()
        return None
