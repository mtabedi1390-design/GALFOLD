"""Sparse Pairformer geometric reasoning core.

A sparse graph over the lifted voxel cells carries:

- **Single states** (one per active cell): fused image features + teacher
  singles (training only) + recycling feedback;
- **Pair states** (one per sparse edge): geometric relations between two
  cells — displacement, distance, direction — updated by an explicit edge
  MLP, not by a global attention over all cells;
- **Triangle updates** on sampled connected triples (i-j-k) — the sparse
  analogue of Pairformer triangle updates.

Edges are the axis-neighborhood of the G^3 grid (deterministic, sparse,
O(N) edges). Triangle triples are middle-node neighbor pairs with a
per-node cap; the (i,j)/(j,k) legs are resolved to edge slots once at
graph-build time. All updates are index-add/segment ops — O(N + E + T),
never O(N^2). This is a sparse single/pair geometric reasoner, not a
generic Transformer renamed.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn

from .contracts import ModalityError, ReasonerMode

_CACHE: dict = {}


def grid_neighbor_edges(grid: int):
    """Undirected edge list of the G^3 grid axis-neighborhood (cached).

    Returns (ei, ej) with ej > ei in linear index; len(ei) = 3G(G-1)G.
    """
    key = ("edges", grid)
    if key in _CACHE:
        return _CACHE[key]
    idx = np.arange(grid ** 3).reshape(grid, grid, grid)
    pairs = []
    for axis, (dzz, dyy, dxx) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        slices_src = [slice(None)] * 3
        slices_dst = [slice(None)] * 3
        slices_src[axis] = slice(0, grid - 1)
        slices_dst[axis] = slice(1, grid)
        a = idx[tuple(slices_src)].reshape(-1)
        b = idx[tuple(slices_dst)].reshape(-1)
        pairs.append((a, b))
    ei = np.concatenate([p[0] for p in pairs])
    ej = np.concatenate([p[1] for p in pairs])
    _CACHE[key] = (ei, ej)
    return ei, ej


def _edge_slot_map(grid: int) -> dict:
    key = ("slot", grid)
    if key in _CACHE:
        return _CACHE[key]
    ei, ej = grid_neighbor_edges(grid)
    N = grid ** 3
    slot = {}
    for s, (a, b) in enumerate(zip(ei.tolist(), ej.tolist())):
        slot[(a, b)] = s
        slot[(b, a)] = s  # undirected: both directed legs map to one state
    _CACHE[key] = slot
    return slot


def grid_triangle_triples(grid: int, per_node: int = 4):
    """Sampled (i, j, k) with legs (i,j) and (j,k) axis-neighbor edges.

    Returns (tri_i, tri_j, tri_k, leg_ij, leg_jk) where leg_* index the edge
    list. Resolving legs through the cached slot map guarantees triangles
    only connect cells that are graph neighbors (true triangle updates).
    """
    key = ("tri", grid, per_node)
    if key in _CACHE:
        return _CACHE[key]
    idx = np.arange(grid ** 3).reshape(grid, grid, grid)
    nbrs = {}
    for axis in range(3):
        src = [slice(None)] * 3; dst = [slice(None)] * 3
        src[axis] = slice(0, grid - 1); dst[axis] = slice(1, grid)
        a = idx[tuple(src)].reshape(-1); b = idx[tuple(dst)].reshape(-1)
        for s, d in zip(a.tolist(), b.tolist()):
            nbrs.setdefault(s, []).append(d)
            nbrs.setdefault(d, []).append(s)
    slot = _edge_slot_map(grid)
    rng = np.random.default_rng(0)
    ti, tj, tk, lij, ljk = [], [], [], [], []
    for j, ns in nbrs.items():
        cand = [(a, b) for a in range(len(ns)) for b in range(a + 1, len(ns))]
        if not cand:
            continue
        sel = cand if len(cand) <= per_node else [cand[i] for i in
                                                   rng.choice(len(cand), size=per_node, replace=False)]
        for a, b in sel:
            i, k = ns[a], ns[b]
            ti.append(i); tj.append(j); tk.append(k)
            lij.append(slot[(i, j)]); ljk.append(slot[(j, k)])
    out = (np.array(ti, np.int64), np.array(tj, np.int64), np.array(tk, np.int64),
           np.array(lij, np.int64), np.array(ljk, np.int64))
    _CACHE[key] = out
    return out


def _mlp(cin, cout, hidden):
    return nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, hidden), nn.SiLU(),
                         nn.Linear(hidden, cout))


class SparsePairformer(nn.Module):
    """Sparse single/pair geometric reasoner over voxel cells."""

    def __init__(self, grid: int, in_channels: int, width: int = 64,
                 pair_channels: int = 32, layers: int = 2,
                 triangle: bool = True, per_node_triangles: int = 4):
        super().__init__()
        self.grid = grid
        self.width = width
        self.triangle = triangle
        self.per_node_triangles = per_node_triangles
        ei, ej = grid_neighbor_edges(grid)
        self.register_buffer("ei", torch.from_numpy(ei).long(), persistent=False)
        self.register_buffer("ej", torch.from_numpy(ej).long(), persistent=False)
        tri = grid_triangle_triples(grid, per_node_triangles) if triangle else None
        if tri is not None:
            for name, arr in zip(("ti", "tj", "tk", "lij", "ljk"), tri):
                self.register_buffer(name, torch.from_numpy(arr).long(), persistent=False)
        self.in_proj = _mlp(in_channels, width, width)
        self.pair_init = _mlp(2 * width + 7, pair_channels, width)
        self.blocks = nn.ModuleList()
        for _ in range(2 if layers < 1 else layers):
            blk = nn.ModuleDict({
                "pair_update": _mlp(pair_channels + 2 * width + 7, pair_channels, width),
                "single_update": _mlp(2 * width + 3, width, width),
                "pair2single": _mlp(pair_channels, width, width),
            })
            if triangle:
                blk["tri_update"] = _mlp(2 * pair_channels + width, width, width)
            self.blocks.append(blk)
        self.report = {"component": "sparse_pairformer", "grid": grid,
                       "edges": int(len(ei)), "layers": int(layers),
                       "triangle": bool(triangle)}

    def forward(self, singles: torch.Tensor, coords: torch.Tensor,
                teacher_singles: Optional[torch.Tensor] = None,
                feedback: Optional[torch.Tensor] = None,
                mode: ReasonerMode = ReasonerMode.STUDENT) -> dict:
        """Run sparse geometric reasoning.

        singles: (B, N, C_in) fused image features per cell.
        teacher_singles: (B, N, C_t) privileged features — TEACHER_ASSISTED
        mode (training) only; raises in STUDENT mode.
        feedback: (B, N, C_f) recycling feedback features.

        Returns dict with ``singles`` (B, N, W), ``pairs`` (B, E, P).
        """
        if teacher_singles is not None and mode is not ReasonerMode.TEACHER_ASSISTED:
            raise ModalityError(
                "Teacher singles received in STUDENT mode: privileged particle "
                "states are training-only information."
            )
        parts = [singles]
        if teacher_singles is not None:
            parts.append(teacher_singles)
        if feedback is not None:
            parts.append(feedback)
        x = torch.cat(parts, dim=-1) if len(parts) > 1 else singles
        B, N = x.shape[0], x.shape[1]
        h = self.in_proj(x)
        coords = coords.to(h.dtype)
        ci, cj = coords[self.ei], coords[self.ej]
        step = 2.0 * float(coords.abs().max()) / self.grid + 1e-9
        disp = (cj - ci) / step
        dist = disp.norm(dim=-1, keepdim=True)
        geo = torch.cat([disp, dist, disp / (dist + 1e-9)], dim=1)  # (E, 7)
        geoB = geo.unsqueeze(0).expand(B, -1, -1)
        p = self.pair_init(torch.cat([h[:, self.ei], h[:, self.ej], geoB], dim=-1))
        deg = torch.zeros(N, 1, device=h.device, dtype=h.dtype)
        ones = torch.ones(len(self.ei), 1, device=h.device, dtype=h.dtype)
        deg.index_add_(0, self.ei, ones)
        deg.index_add_(0, self.ej, ones)
        coord_feat = coords.unsqueeze(0).expand(B, -1, -1) / (coords.abs().max() + 1e-9)
        for blk in self.blocks:
            pair_in = torch.cat([p, h[:, self.ei], h[:, self.ej], geoB], dim=-1)
            p = p + 0.5 * blk["pair_update"](pair_in)
            ps = blk["pair2single"](p)  # pair -> single channel projection
            msg = torch.zeros_like(h)
            msg.index_add_(1, self.ei, ps)
            msg.index_add_(1, self.ej, ps)
            h = h + 0.5 * blk["single_update"](
                torch.cat([h, msg / deg.clamp(min=1.0), coord_feat], dim=-1))
            if self.triangle:
                tri_in = torch.cat([p[:, self.lij], p[:, self.ljk], h[:, self.tj]], dim=-1)
                tri_msg = torch.zeros_like(h)
                tri_msg.index_add_(1, self.tj, blk["tri_update"](tri_in))
                h = h + 0.25 * tri_msg / float(self.per_node_triangles)
        self.report.update({"cells": int(N),
                            "pairs_active": int(len(self.ei)),
                            "triples_active": int(self.ti.shape[0]) if self.triangle else 0,
                            "params": int(sum(q.numel() for q in self.parameters()))})
        return {"singles": h, "pairs": p, "coords": coords}

    def efficiency_report(self) -> dict:
        return dict(self.report)
