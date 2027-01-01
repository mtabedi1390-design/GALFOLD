"""Sparse Pairformer / Geometric Reasoner.

Genuine sparse Single/Pair reasoning over the lifted voxel cells:

* **Singles** ``h_i`` (one per active cell): lifted image features (+ the
  recycling feedback, + privileged Teacher features in TEACHER_ASSISTED
  training mode);
* **Pairs** ``p_ij`` (one per *sparse* edge): a learned geometric relation.
  Each edge carries a rotation-equivariant geometric encoding
  (RBF of the separation, Fourier features of the unit direction) so the
  pair state *knows* the 3-D geometry between the two cells;
* **Edge set**: the 6-axis-neighbourhood (deterministic) plus a capped,
  seeded set of longer-range edges inside the 5^3 block neighbourhood, so
  every cell has O(k) pairs: E = O(N), never O(N^2);
* **Triangle updates** (the sparse analogue of AlphaFold's triangle
  multiplicative update): for a middle node j with neighbours i and k the
  pair state of the *terminal* edge (i, k) is updated from
  p_ij, p_jk and h_j. Only terminal edges that exist in the sparse edge
  set receive a message, so the update stays O(T) with T = O(N);
* **Pair -> Single message passing** aggregates pair states into singles.

All updates are index_add/segment ops; ``scaling_report`` measures the
edge/triangle counts and wall time versus N to demonstrate O(N) scaling.
This is a sparse geometric reasoner, not a Transformer renamed: there is no
global attention, no Q/K/V over all cells and the pair representation is
explicit and geometric.
"""
from __future__ import annotations

import functools
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn

from .contracts import ModalityError, ReasonerMode

_CACHE: dict = {}


def grid_neighbor_edges(grid: int):
    """Undirected axis-neighbour edges of the G^3 grid: (ei, ej), E1 = 3G^2(G-1)."""
    key = ("edges", grid)
    if key in _CACHE:
        return _CACHE[key]
    idx = np.arange(grid ** 3).reshape(grid, grid, grid)
    pairs = []
    for axis in range(3):
        src = [slice(None)] * 3; dst = [slice(None)] * 3
        src[axis] = slice(0, grid - 1); dst[axis] = slice(1, grid)
        pairs.append((idx[tuple(src)].reshape(-1), idx[tuple(dst)].reshape(-1)))
    ei = np.concatenate([p[0] for p in pairs]); ej = np.concatenate([p[1] for p in pairs])
    _CACHE[key] = (ei, ej)
    return ei, ej


def sparse_edge_set(grid: int, extra_per_node: int = 8, radius: int = 2, seed: int = 0):
    """Axis edges + capped long-range edges inside the (2r+1)^3 block.

    Returns (ei, ej) with ej > ei. Long-range edges are drawn once with a
    fixed seed so the graph is reproducible; every node receives at most
    ``extra_per_node`` extra edges. E = 3G^2(G-1) + O(extra_per_node * G^3).
    """
    key = ("sparse", grid, extra_per_node, radius, seed)
    if key in _CACHE:
        return _CACHE[key]
    ei, ej = grid_neighbor_edges(grid)
    idx = np.arange(grid ** 3).reshape(grid, grid, grid)
    rng = np.random.default_rng(seed)
    extra_i, extra_j = [], []
    offs = [(a, b, c) for a in range(-radius, radius + 1)
            for b in range(-radius, radius + 1) for c in range(-radius, radius + 1)
            if (a, b, c) != (0, 0, 0) and abs(a) + abs(b) + abs(c) > 1]
    offs = np.array(offs)
    for off in offs:
        a, b, c = off
        src = [slice(None)] * 3; dst = [slice(None)] * 3
        for ax, o in zip((0, 1, 2), (a, b, c)):
            lo_s, hi_s = max(0, -o), grid - max(0, o)
            src[ax] = slice(lo_s, hi_s); dst[ax] = slice(lo_s + o, hi_s + o)
        i = idx[tuple(src)].reshape(-1); j = idx[tuple(dst)].reshape(-1)
        extra_i.append(np.minimum(i, j)); extra_j.append(np.maximum(i, j))
    if extra_i:
        cand_i = np.concatenate(extra_i); cand_j = np.concatenate(extra_j)
        keep = rng.random(len(cand_i)) < (float(extra_per_node) / 2.0) / len(offs)
        base_i = np.minimum(ei, ej); base_j = np.maximum(ei, ej)
        base = set(zip(base_i.tolist(), base_j.tolist()))
        sel = [(int(a), int(b)) for a, b in zip(cand_i[keep], cand_j[keep]) if (int(a), int(b)) not in base]
        if sel:
            sel = np.array(sel)
            ei = np.concatenate([ei, sel[:, 0]]); ej = np.concatenate([ej, sel[:, 1]])
    _CACHE[key] = (ei.astype(np.int64), ej.astype(np.int64))
    return ei.astype(np.int64), ej.astype(np.int64)


def triangle_triples(grid: int, ei, ej, per_node: int = 4, seed: int = 0):
    """Triples (i, j, k) with axis legs (i, j), (j, k) and a terminal edge (i, k).

    Returns (ti, tj, tk, leg_ij, leg_jk, leg_ik) indexing the edge list.
    Legs are resolved through a slot map so every triple is a true
    connected triangle; the terminal edge must exist in the sparse set.
    """
    key = ("tri", grid, len(ei), per_node, seed)
    if key in _CACHE:
        return _CACHE[key]
    a = np.minimum(ei, ej); b = np.maximum(ei, ej)
    slot = {}
    for s, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        slot[(x, y)] = s
    ax_i, ax_j = grid_neighbor_edges(grid)
    nbrs: Dict[int, list] = {}
    for x, y in zip(ax_i.tolist(), ax_j.tolist()):
        nbrs.setdefault(x, []).append(y); nbrs.setdefault(y, []).append(x)
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(6)]
    for j, ns in nbrs.items():
        cand = [(p, q) for p in range(len(ns)) for q in range(p + 1, len(ns))]
        if not cand:
            continue
        for p, q in cand:
            i, k = ns[p], ns[q]
            lo, hi = (i, k) if i < k else (k, i)
            if (lo, hi) not in slot:
                continue
            out[0].append(i); out[1].append(j); out[2].append(k)
            out[3].append(slot[(min(i, j), max(i, j))])
            out[4].append(slot[(min(j, k), max(j, k))])
            out[5].append(slot[(lo, hi)])
    n_tri = len(out[0])
    if n_tri > per_node * grid ** 3:
        sel = rng.choice(n_tri, size=per_node * grid ** 3, replace=False)
        out = [[o[s] for s in sel] for o in out]
    res = tuple(np.array(o, np.int64) for o in out)
    _CACHE[key] = res
    return res


def rbf_geometry(disp: torch.Tensor, cell: float, n_rbf: int = 8) -> torch.Tensor:
    """Geometric encoding of a displacement (E, 3): RBF(distance) + Fourier(direction).

    disp is in physical units; ``cell`` is the voxel size. The encoding is
    rotation-equivariant in the sense that it depends only on |disp| and the
    direction cosines with the volume axes (which rotate with the volume).
    """
    d = disp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u = disp / d
    centres = torch.arange(1, n_rbf + 1, device=disp.device, dtype=disp.dtype) * cell
    rbf = torch.exp(-((d - centres) / cell) ** 2)
    fourier = torch.cat([torch.sin(u * math_pi()), torch.cos(u * math_pi())], dim=-1)
    return torch.cat([rbf, fourier, d / (cell * n_rbf)], dim=-1)


def math_pi() -> float:
    return float(np.pi)


def _mlp(cin, cout, hidden):
    return nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, hidden), nn.SiLU(),
                         nn.Linear(hidden, cout))


class SparsePairformer(nn.Module):
    """Sparse single/pair geometric reasoner over voxel cells."""

    GEO_DIM = 8 + 6 + 1

    def __init__(self, grid: int, in_channels: int, width: int = 64,
                 pair_channels: int = 32, layers: int = 2, triangle: bool = True,
                 per_node_triangles: int = 4, extra_per_node: int = 8,
                 teacher_single_channels: int = 0, teacher_pair_channels: int = 0):
        super().__init__()
        self.grid, self.width, self.triangle = grid, width, triangle
        self.per_node_triangles = per_node_triangles
        ei, ej = sparse_edge_set(grid, extra_per_node)
        self.register_buffer("ei", torch.from_numpy(ei).long(), persistent=False)
        self.register_buffer("ej", torch.from_numpy(ej).long(), persistent=False)
        self.register_buffer("axis_ei", torch.from_numpy(grid_neighbor_edges(grid)[0]).long(),
                             persistent=False)
        self.register_buffer("axis_ej", torch.from_numpy(grid_neighbor_edges(grid)[1]).long(),
                             persistent=False)
        if triangle:
            tri = triangle_triples(grid, ei, ej, per_node_triangles)
            for name, arr in zip(("ti", "tj", "tk", "lij", "ljk", "lik"), tri):
                self.register_buffer(name, torch.from_numpy(arr).long(), persistent=False)
        self.cell = 2.0 * 16.13 / grid  # overwritten at forward from coords
        self.checkpoint_blocks = False  # recompute block intermediates in backward (training only)
        ts, tp = teacher_single_channels, teacher_pair_channels
        self.teacher_single_channels, self.teacher_pair_channels = int(ts), int(tp)
        self.in_proj = _mlp(in_channels + ts, width, width)
        self.pair_init = _mlp(2 * width + self.GEO_DIM + tp, pair_channels, width)
        self.geo_proj = nn.Linear(self.GEO_DIM, pair_channels)
        self.blocks = nn.ModuleList()
        for _ in range(max(1, layers)):
            blk = nn.ModuleDict({
                "pair_update": _mlp(pair_channels + 2 * width + self.GEO_DIM + tp, pair_channels, width),
                "pair2single": _mlp(pair_channels, width, width),
                "single_update": _mlp(2 * width + 3, width, width),
                "tri_pair": _mlp(2 * pair_channels + width, pair_channels, width),
            })
            self.blocks.append(blk)
        self.pair_out = _mlp(pair_channels, width, width)
        # final aggregation: singles absorb the (triangle-refined) pair states so
        # every pair update — including the triangle step of the last layer —
        # reaches the decoded output
        self.final_pair2single = _mlp(pair_channels, width, width)
        self.report = {"component": "sparse_pairformer", "grid": grid,
                       "edges": int(len(ei)), "axis_edges": int(len(self.axis_ei)),
                       "layers": int(layers), "triangle": bool(triangle),
                       "triples": int(self.ti.shape[0]) if triangle else 0}

    def _block(self, blk, p: torch.Tensor, h: torch.Tensor, geoB, coord_feat, deg_c, ei, ej, tp):
        """One pair/single/triangle block: a pure function of (p, h) and constants."""
        pin = [p, h[:, ei], h[:, ej], geoB]
        if self.teacher_pair_channels:
            pin.append(tp)
        p = p + 0.5 * blk["pair_update"](torch.cat(pin, dim=-1))
        ps = blk["pair2single"](p)
        msg = torch.zeros_like(h)
        msg.index_add_(1, ei, ps); msg.index_add_(1, ej, ps)
        h = h + 0.5 * blk["single_update"](torch.cat([h, msg / deg_c, coord_feat], dim=-1))
        if self.triangle and self.ti.shape[0]:
            tri = blk["tri_pair"](torch.cat([p[:, self.lij], p[:, self.ljk], h[:, self.tj]], dim=-1))
            tmsg = torch.zeros_like(p)
            tmsg.index_add_(1, self.lik, tri)
            p = p + 0.25 * tmsg / float(self.per_node_triangles)
        return p, h

    def forward(self, singles: torch.Tensor, coords: torch.Tensor,
                teacher_singles: Optional[torch.Tensor] = None,
                teacher_pairs: Optional[torch.Tensor] = None,
                feedback: Optional[torch.Tensor] = None,
                mode: ReasonerMode = ReasonerMode.STUDENT) -> dict:
        """Run sparse geometric reasoning.

        singles: (B, N, C_in) fused image features per cell.
        teacher_singles / teacher_pairs: privileged (B, N, C_t), (B, E, C_p)
            states — TEACHER_ASSISTED (training) only; raises in STUDENT mode.
        feedback: (B, N, C_f) recycling feedback features.
        Returns ``singles`` (B, N, W), ``pairs`` (B, E, P), ``pair_edges``.

        With ``checkpoint_blocks`` set, every block's pair/triangle intermediates
        (the dominant activation memory: they scale with the number of cell pairs
        and triangles, i.e. with grid^3) are recomputed in backward instead of
        being stored. The function and its gradients are unchanged.
        """
        if (teacher_singles is not None or teacher_pairs is not None) and \
                mode is not ReasonerMode.TEACHER_ASSISTED:
            raise ModalityError(
                "Teacher states received in STUDENT mode: privileged particle "
                "states are training-only information.")
        x = singles  # caller-concatenated image + feedback features
        B, N = x.shape[0], x.shape[1]
        if self.teacher_single_channels:
            # fixed-width privileged slot: zero-padded at Student inference
            ts = teacher_singles if teacher_singles is not None else \
                torch.zeros(B, N, self.teacher_single_channels, device=x.device, dtype=x.dtype)
            x = torch.cat([x, ts], dim=-1)
        use_ckpt = bool(getattr(self, "checkpoint_blocks", False)) and self.training \
            and torch.is_grad_enabled()
        coords = coords.to(x.dtype)
        ext = float(coords.abs().max()) + 1e-9
        cell = 2.0 * ext / self.grid
        geo = rbf_geometry(coords[self.ej] - coords[self.ei], cell).detach()
        geoB = geo.unsqueeze(0).expand(B, -1, -1)
        if self.teacher_pair_channels:
            tp = teacher_pairs if teacher_pairs is not None else \
                torch.zeros(B, len(self.ei), self.teacher_pair_channels, device=x.device, dtype=x.dtype)
        else:
            tp = None

        def front(x_in):
            """Input projection and pair initialisation (recomputed in backward when checkpointing)."""
            h0 = self.in_proj(x_in)
            p_in = [h0[:, self.ei], h0[:, self.ej], geoB]
            if self.teacher_pair_channels:
                p_in.append(tp)
            return h0, self.pair_init(torch.cat(p_in, dim=-1)) + self.geo_proj(geoB)

        if use_ckpt:
            h, p = torch.utils.checkpoint.checkpoint(front, x, use_reentrant=False)
        else:
            h, p = front(x)
        p = p.to(h.dtype)
        ei, ej = self.ei, self.ej
        deg = torch.zeros(N, 1, device=h.device, dtype=h.dtype)
        ones = torch.ones(len(ei), 1, device=h.device, dtype=h.dtype)
        deg.index_add_(0, ei, ones); deg.index_add_(0, ej, ones)
        coord_feat = coords.unsqueeze(0).expand(B, -1, -1) / ext
        deg_c = deg.clamp(min=1.0)
        # Activation checkpointing of the blocks (opt-in, training only): the pair and
        # triangle MLP intermediates dominate the activation memory and are recomputed
        # in backward instead of being kept. functools.partial binds the block so the
        # recomputation sees the same one.
        for blk in self.blocks:
            fn = functools.partial(self._block, blk, geoB=geoB, coord_feat=coord_feat, deg_c=deg_c,
                                   ei=ei, ej=ej, tp=tp)
            if use_ckpt:
                p, h = torch.utils.checkpoint.checkpoint(fn, p, h, use_reentrant=False)
            else:
                p, h = fn(p, h)
        fin = torch.zeros_like(h)
        fps = self.final_pair2single(p)
        fin.index_add_(1, ei, fps); fin.index_add_(1, ej, fps)
        h = h + 0.5 * fin / deg_c
        self.report.update({"cells": int(N), "pairs_active": int(len(ei)),
                            "params": int(sum(q.numel() for q in self.parameters()))})
        return {"singles": h, "pairs": self.pair_out(p), "coords": coords,
                "edges": (ei, ej)}

    @torch.no_grad()
    def scaling_report(self, grids=(8, 16, 32), width: int = 32, device: str = "cpu",
                       repeats: int = 2) -> dict:
        """Measure edge/triangle counts and forward time vs N (O(N) evidence).

        Builds fresh graphs for each grid (graphs are cached) and times a
        forward pass with ``width`` channels. Reported quantities scale
        linearly with N = G^3 if the reasoner is sparse.
        """
        rows = []
        for g in grids:
            m = SparsePairformer(g, 4, width=width, layers=1).to(device).eval()
            x = torch.randn(1, g ** 3, 4, device=device)
            c = torch.randn(g ** 3, 3, device=device)
            for _ in range(repeats):
                t0 = time.perf_counter(); m(x, c); rows.append(
                    {"grid": g, "N": g ** 3, "edges": m.report["edges"],
                     "triples": m.report["triples"], "time_s": time.perf_counter() - t0})
        return {"rows": rows,
                "edges_per_cell": [r["edges"] / r["N"] for r in rows],
                "triples_per_cell": [r["triples"] / r["N"] for r in rows]}

    def efficiency_report(self) -> dict:
        return dict(self.report)
