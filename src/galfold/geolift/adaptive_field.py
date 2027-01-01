"""Adaptive 1024^3 representation and queryable 4096^3 field.

The decoded hierarchy (G^3 cells, exact conservation) is embedded into a
sparse octree. ``SparseOctreeRefiner`` then performs *learned*, sparse,
mass-conserving refinement:

* level numbering: level ``L`` means ``2^L`` cells per axis across the
  full box (the decoded grid ``G = 2^g`` is level ``g``);
* the nominal representation is level 10 (1024^3); two further successive
  refinement levels reach 11 (2048^3) and 12 (4096^3). Only cells that
  pass traceable criteria are refined, so the cell count stays
  O(selected) and no dense 1024^3 / 4096^3 tensor is ever allocated;
* the child *fractions* of every split come from a shared
  :class:`~galfold.geolift.structure.SplitHead` applied to an **implicit
  neural field** ``F(parent feature, local position)`` — the sub-cell
  structure therefore varies spatially inside a parent cell and is learned
  from the hierarchical Teacher targets (particle-derived child fractions)
  wherever the particles resolve the level. Fractions are a softmax over
  the 8 children, so ``sum(children) == parent`` exactly;
* selection criteria (recorded per cell as a ``reason``): mass fraction
  above a level-dependent threshold, predicted uncertainty above a
  threshold, or a learned structure gate; a per-level cell cap bounds the
  memory;
* uncertainty: children inherit the parent's log-variance plus a
  ``sub_resolution_growth`` term once the cell size drops below the
  declared physical resolution floor (``phys_cell_kpc``): structure below
  the data resolution is a learned prior, and its uncertainty says so.

``AdaptiveMassField`` is the exported, queryable container: point density
and uncertainty, integrated mass in a box, subvolume extraction at any
level, cell lineage, conservation audit and memory statistics (cells vs
the dense equivalent).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .structure import SplitHead


def _morton(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, nbits: int) -> torch.Tensor:
    """Interleave three integer coordinate arrays into Morton codes."""
    out = torch.zeros_like(x)
    for b in range(nbits):
        out |= ((x >> b) & 1) << (3 * b)
        out |= ((y >> b) & 1) << (3 * b + 1)
        out |= ((z >> b) & 1) << (3 * b + 2)
    return out


def _unpack_morton(m: np.ndarray, level: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.zeros_like(m); y = np.zeros_like(m); z = np.zeros_like(m)
    for b in range(level):
        x |= ((m >> (3 * b)) & 1) << b
        y |= ((m >> (3 * b + 1)) & 1) << b
        z |= ((m >> (3 * b + 2)) & 1) << b
    return x, y, z


def fourier_pos(pos: torch.Tensor, n_freq: int = 4) -> torch.Tensor:
    """Fourier features of a position in [0, 1]^3 -> (.., 6 * n_freq)."""
    feats = []
    for k in range(1, n_freq + 1):
        feats.append(torch.sin(2 * math.pi * k * pos))
        feats.append(torch.cos(2 * math.pi * k * pos))
    return torch.cat(feats, dim=-1)


class ImplicitChildField(nn.Module):
    """Sub-cell feature field conditioned on the parent latent feature."""

    def __init__(self, channels: int, hidden: int = 64, n_freq: int = 4):
        super().__init__()
        self.n_freq = n_freq
        self.mlp = nn.Sequential(nn.LayerNorm(channels + 6 * n_freq),
                                 nn.Linear(channels + 6 * n_freq, hidden), nn.SiLU(),
                                 nn.Linear(hidden, channels))

    def forward(self, parent_feat: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([parent_feat, fourier_pos(pos, self.n_freq)], dim=-1))


class _Gate(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(channels + 3), nn.Linear(channels + 3, 32),
                                 nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.net[-1].bias, -2.0)  # gate starts mostly closed

    def forward(self, feat, pos):
        return torch.sigmoid(self.net(torch.cat([feat, pos], dim=-1))).squeeze(-1)


@dataclass
class RefinementRecord:
    """Traceable record of one sparse refinement run."""

    levels: Dict[int, dict] = field(default_factory=dict)
    max_level_reached: int = 0

    def to_dict(self):
        return {"levels": {str(k): v for k, v in self.levels.items()},
                "max_level_reached": self.max_level_reached}


class SparseOctreeRefiner(nn.Module):
    """Learned sparse mass-conserving refinement to nominal 1024^3 / 4096^3."""

    NOMINAL_LEVEL = 10
    QUERY_LEVEL = 12

    def __init__(self, latent_channels: int, hidden: int = 64,
                 split_head: Optional[SplitHead] = None):
        super().__init__()
        self.child_field = ImplicitChildField(latent_channels, hidden)
        self.split = split_head or SplitHead(2 * latent_channels, hidden)
        self.gate = _Gate(latent_channels)

    @staticmethod
    def child_positions(device, dtype) -> torch.Tensor:
        k = torch.arange(8, device=device)
        # octant (axis0, axis1, axis2) = ((k>>0)&1, (k>>1)&1, (k>>2)&1): CHILD_OCTANT_ORDER
        pos = torch.stack([(k >> 0) & 1, (k >> 1) & 1, (k >> 2) & 1], dim=-1).to(dtype)
        return (pos + 0.5) / 2.0  # child centres in the parent's unit cube (array-axis order)

    def split_children(self, parent_feat: torch.Tensor) -> torch.Tensor:
        """Fractions (P, 8) of 8 children for P parent cells (exact softmax).

        Child order k: octant (k & 1, (k >> 1) & 1, (k >> 2) & 1), the same
        ordering :meth:`refine` uses to place the children in the octree.
        """
        P, C = parent_feat.shape
        posB = self.child_positions(parent_feat.device, parent_feat.dtype).unsqueeze(0).expand(P, -1, -1)
        child = self.child_field(parent_feat.unsqueeze(1).expand(-1, 8, -1), posB)
        return self.split(parent_feat[:, None, :], child, 1, 2).squeeze(1)

    def selection(self, mass_frac: torch.Tensor, logvar: torch.Tensor, feat: torch.Tensor,
                  pos: torch.Tensor, level: int, cfg: dict) -> Tuple[torch.Tensor, List[str]]:
        """Traceable selection of the cells to refine at ``level``.

        Criteria (recorded per cell as a reason):

        * ``mass``: the cell's density exceeds ``density_threshold`` times
          the box mean density AND its absolute mass fraction is at least
          ``mass_fraction_floor`` — a level-independent overdensity
          criterion, so refinement follows structure rather than the
          trivial 1/8 dilution of every split;
        * ``uncertainty``: predicted density uncertainty >= ``uncertainty_threshold``;
        * ``gate``: learned structure gate >= ``gate_threshold``.

        At most ``max_cells_per_level`` cells are refined per level (the
        highest-density ones are kept when the cap binds).
        """
        # density / box-mean density == frac * n_cells(level); n_cells grows 8x per level
        n_base = cfg.get("n_base_cells", 8 ** cfg["base_level"])
        overdensity = mass_frac * n_base * (8.0 ** (level - cfg["base_level"]))
        sel_m = (overdensity >= cfg["density_threshold"]) & (mass_frac >= cfg["mass_fraction_floor"])
        unc = torch.exp(0.5 * logvar)
        g = self.gate(feat, pos)
        sel_u = unc >= cfg["uncertainty_threshold"]
        sel_g = g >= cfg["gate_threshold"]
        sel = sel_m | sel_u | sel_g
        cap = cfg["max_cells_per_level"]
        if int(sel.sum()) > cap:
            score = overdensity + g * 1e-3
            score = torch.where(sel, score, torch.full_like(score, -1.0))
            keep = score.topk(cap).indices
            sel = torch.zeros_like(sel); sel[keep] = True
        reasons = []
        for a, b, c in zip(sel_m.tolist(), sel_u.tolist(), sel_g.tolist()):
            reasons.append("mass" if a else ("uncertainty" if b else ("gate" if c else "none")))
        return sel, reasons

    def refine(self, masses: torch.Tensor, feats: torch.Tensor, logvar: torch.Tensor,
               base_level: int, target_level: int = QUERY_LEVEL,
               cfg: Optional[dict] = None, half_extent: float = 16.13,
               phys_cell_kpc: float = 0.31,
               logvar_growth_per_level: float = 0.5) -> dict:
        """Refine a dense level-``base_level`` field into a sparse octree.

        masses: (N,) positive masses at level ``base_level``; feats: (N, C);
        logvar: (N,). Returns a dict of stacked tensors describing every
        cell (base leaves + refined cells): ``level``, ``morton``, ``mass``,
        ``logvar``, ``parent`` (index into the cell list, -1 for base cells),
        ``is_leaf``, ``reason`` and a :class:`RefinementRecord`.
        """
        cfg = {"density_threshold": 1.0, "mass_fraction_floor": 1e-13, "n_base_cells": int(masses.numel()),
               "uncertainty_threshold": 2.0, "gate_threshold": 0.5,
               "max_cells_per_level": 4096, "base_level": base_level, **(cfg or {})}
        device = masses.device
        L = base_level
        lin = torch.arange(masses.numel(), device=device)
        n = 1 << L
        # array-axis coordinates of every base cell: (axis0, axis1, axis2)
        a0, a1, a2 = lin // (n * n), (lin // n) % n, lin % n
        levels = [torch.full_like(lin, L)]
        mortons = [_morton(a0, a1, a2, 12)]
        mass = [masses.reshape(-1)]
        lv = [logvar.reshape(-1)]
        parent = [torch.full_like(lin, -1)]
        leaf = [torch.ones_like(lin, dtype=torch.bool)]
        cur_idx = lin  # indices (in the stacked list) of the current frontier
        cur_mass, cur_lv, cur_feat = mass[0], lv[0], feats
        cur_xyz = torch.stack([a0, a1, a2], dim=-1)
        record = RefinementRecord()
        total = float(masses.sum().detach().clamp(min=1e-30))

        def centre(xyz, lvl):
            return (xyz.to(masses.dtype) + 0.5) / (1 << lvl) * 2 - 1

        n_base = masses.numel()
        n_stacked = n_base  # number of cells appended so far
        while L < target_level:
            pos = centre(cur_xyz, L) * 0.5 + 0.5  # in [0,1]^3
            sel, reasons = self.selection(cur_mass / total, cur_lv, cur_feat, pos, L, cfg)
            n_sel = int(sel.sum())
            record.levels[L] = {"frontier": int(cur_mass.numel()), "selected": n_sel,
                                "reasons": {r: reasons.count(r) for r in set(reasons)}}
            if n_sel == 0:
                break
            L += 1
            record.max_level_reached = L
            offs = torch.tensor([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)],
                                device=device, dtype=torch.long)  # (8, 3) in array-axis order
            sel_xyz = cur_xyz[sel]  # (S, 3)
            child_xyz = (sel_xyz.unsqueeze(1) * 2 + offs.unsqueeze(0)).reshape(-1, 3)
            parent_feat = cur_feat[sel].unsqueeze(1).expand(-1, 8, -1)  # (S, 8, C)
            child_pos = self.child_positions(device, feats.dtype).unsqueeze(0).expand(n_sel, -1, -1)
            frac = self.split_children(cur_feat[sel])  # (S, 8) exact softmax
            child_mass = (cur_mass[sel].unsqueeze(1) * frac).reshape(-1)
            cell_kpc = 2 * half_extent / (1 << L)
            growth = logvar_growth_per_level if cell_kpc < phys_cell_kpc else 0.0
            child_lv = (cur_lv[sel].unsqueeze(1) + growth).expand(-1, 8).reshape(-1)
            sel_parent = cur_idx[sel].unsqueeze(1).expand(-1, 8).reshape(-1)
            levels.append(torch.full((8 * n_sel,), L, device=device, dtype=torch.long))
            mortons.append(_morton(child_xyz[:, 0], child_xyz[:, 1], child_xyz[:, 2], 12))
            mass.append(child_mass); lv.append(child_lv); parent.append(sel_parent)
            n_stacked = sum(t.numel() for t in levels)
            cur_idx = torch.arange(n_stacked - 8 * n_sel, n_stacked, device=device)
            cur_mass, cur_lv = child_mass, child_lv
            cur_xyz = child_xyz
            # deeper levels carry an implicit-field feature that varies with position
            cur_feat = self.child_field(parent_feat, child_pos).reshape(-1, feats.shape[-1])
        # stacked representation: a cell is a leaf unless some later cell lists it as parent
        level_t = torch.cat(levels); morton_t = torch.cat(mortons)
        mass_t = torch.cat(mass); lv_t = torch.cat(lv); parent_t = torch.cat(parent)
        leaf_t = torch.ones_like(level_t, dtype=torch.bool)
        if parent_t.numel() > n_base:
            is_parent = torch.zeros_like(leaf_t)
            is_parent[parent_t[parent_t >= 0].long()] = True
            leaf_t = ~is_parent
        return {"level": level_t, "morton": morton_t, "mass": mass_t, "logvar": lv_t,
                "parent": parent_t, "is_leaf": leaf_t, "record": record,
                "base_level": base_level, "half_extent": half_extent}

    def efficiency_report(self) -> dict:
        return {"component": "sparse_octree_refiner", "params": int(sum(p.numel() for p in self.parameters()))}


@dataclass
class Cell:
    mass: float
    depth: int
    center: Tuple[float, float, float]
    size: float
    logvar_density: float = 0.0
    parent: Optional[int] = None
    children: Optional[List[int]] = None
    reason: str = ""


class AdaptiveMassField:
    """Queryable sparse octree mass field (numpy; nominal 1024^3, queryable 4096^3)."""

    NOMINAL_LEVEL = 10
    QUERY_LEVEL = 12

    def __init__(self, level: np.ndarray, morton: np.ndarray, mass: np.ndarray,
                 logvar: np.ndarray, parent: np.ndarray, half_extent: float,
                 record: Optional[dict] = None):
        order = np.lexsort((morton, level))
        self.level = np.asarray(level)[order]; self.morton = np.asarray(morton)[order]
        self.mass = np.asarray(mass, dtype=np.float64)[order]
        self.logvar = np.asarray(logvar, dtype=np.float64)[order]
        inv = np.empty_like(order); inv[order] = np.arange(len(order))
        parent = np.asarray(parent)[order].copy()
        has = parent >= 0
        parent[has] = inv[parent[has]]  # remap parent indices to the sorted order
        self.parent = parent
        self.half_extent = float(half_extent)
        x, y, z = _unpack_morton(self.morton.astype(np.int64), 12)
        self.ijk = np.stack([x, y, z], axis=-1)
        self.half_size = self.half_extent / np.power(2.0, self.level)
        self.center = (self.ijk + 0.5) * 2 * self.half_size[:, None] - self.half_extent
        self.is_leaf = np.ones(len(self.mass), bool)
        self.is_leaf[parent[has]] = False
        self.record = record or {}
        self._by_level = {int(L): np.flatnonzero(self.level == L) for L in np.unique(self.level)}

    @classmethod
    def from_refinement(cls, ref: dict) -> "AdaptiveMassField":
        return cls(to_numpy(ref["level"]), to_numpy(ref["morton"]), to_numpy(ref["mass"]),
                   to_numpy(ref["logvar"]), to_numpy(ref["parent"]), ref["half_extent"],
                   ref["record"].to_dict())

    # ---- conservation ------------------------------------------------------------------
    def conservation_error(self) -> float:
        """Max |sum(children) - parent| over every split, relative to the largest cell mass."""
        has = self.parent >= 0
        if not has.any():
            return 0.0
        pid = self.parent[has]
        csum = np.bincount(pid, weights=self.mass[has], minlength=len(self.mass))
        parents = np.unique(pid)
        err = float(np.abs(csum[parents] - self.mass[parents]).max())
        return err / max(float(self.mass.max()), 1e-30)

    def total_mass(self) -> float:
        return float(self.mass[self.is_leaf].sum())

    # ---- queries -----------------------------------------------------------------------
    def _leaf_index_for_points(self, pts: np.ndarray) -> np.ndarray:
        """Deepest stored cell containing each point (descend by Morton prefix)."""
        n = len(pts)
        out = np.full(n, -1)
        u = (pts + self.half_extent) / (2 * self.half_extent)  # [0, 1]^3
        for L in sorted(self._by_level, reverse=True):
            idx = self._by_level[L]
            q = np.minimum((u * (1 << L)).astype(np.int64), (1 << L) - 1)
            code = np.zeros(n, np.int64)
            for b in range(L):
                code |= ((q[:, 0] >> b) & 1) << (3 * b)
                code |= ((q[:, 1] >> b) & 1) << (3 * b + 1)
                code |= ((q[:, 2] >> b) & 1) << (3 * b + 2)
            pos = np.searchsorted(self.morton[idx], code)
            pos = np.clip(pos, 0, len(idx) - 1)
            hit = self.morton[idx[pos]] == code
            upd = (out < 0) & hit
            out[upd] = idx[pos[upd]]
            if (out >= 0).all():
                break
        return out

    def query_density(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        cid = self._leaf_index_for_points(pts)
        size = 2 * self.half_size[cid]
        return self.mass[cid] / size ** 3

    def query_uncertainty(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        cid = self._leaf_index_for_points(pts)
        return np.exp(0.5 * self.logvar[cid])

    def resolution_at(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        cid = self._leaf_index_for_points(pts)
        return 2 * self.half_size[cid]

    def integrated_mass(self, box: Tuple[Tuple[float, float, float], Tuple[float, float, float]]) -> float:
        (x0, y0, z0), (x1, y1, z1) = box
        c = self.center[self.is_leaf]
        m = self.mass[self.is_leaf]
        inside = (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 1] >= y0) & (c[:, 1] <= y1) & \
                 (c[:, 2] >= z0) & (c[:, 2] <= z1)
        return float(m[inside].sum())

    def extract_subvolume(self, box, level: int = 8) -> np.ndarray:
        (x0, y0, z0), (x1, y1, z1) = box
        n = 1 << level
        ext = 2 * self.half_extent
        # coordinates are in array-axis order (axis0, axis1, axis2); the output
        # array is indexed [axis0, axis1, axis2] like the dense decoded volume
        lo = np.array([np.floor((v + self.half_extent) / ext * n) for v in (x0, y0, z0)]).clip(0, n).astype(int)
        hi = np.array([np.ceil((v + self.half_extent) / ext * n) for v in (x1, y1, z1)]).clip(0, n).astype(int)
        dims = tuple(int(d) for d in (hi - lo))
        if min(dims) <= 0:
            return np.zeros((0, 0, 0))
        vol = np.zeros(dims)
        leaf = self.is_leaf
        g = ((self.center[leaf] + self.half_extent) / ext * n).astype(int) - lo
        ok = ((g >= 0) & (g < np.array(dims))).all(axis=1)
        np.add.at(vol, (g[ok, 0], g[ok, 1], g[ok, 2]), self.mass[leaf][ok])
        return vol

    def lineage(self, cell_id: int) -> List[int]:
        """Root -> cell chain of sorted cell indices."""
        out, cid = [], int(cell_id)
        while cid >= 0:
            out.append(cid)
            p = self.parent[cid]
            cid = int(p) if p >= 0 else -1
        return list(reversed(out))

    def stats(self) -> dict:
        leaves = int(self.is_leaf.sum())
        depth = int(self.level.max())
        return {"cells": int(len(self.mass)), "leaves": leaves, "max_level": depth,
                "max_resolution": 2 ** depth,
                "dense_equiv_cells_4096": 4096 ** 3,
                "cells_per_level": {int(L): int(len(i)) for L, i in self._by_level.items()},
                "total_mass": self.total_mass(),
                "conservation_error_rel": self.conservation_error(),
                "record": self.record}


def to_numpy(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def build_adaptive_field(field: dict, refiner: "SparseOctreeRefiner", base_level: int,
                         cfg: Optional[dict] = None, batch_index: int = 0) -> AdaptiveMassField:
    """Export sample ``batch_index`` of a decoded MassField through the refiner."""
    masses = field["masses"][batch_index].detach().cpu()
    feats = field["features"][batch_index].detach().cpu() if field.get("features") is not None else None
    lv = field["logvar_density"][batch_index].detach().cpu()
    with torch.no_grad():
        ref = refiner.refine(masses, feats, lv, base_level, cfg=cfg,
                             half_extent=field["half_extent"])
    return AdaptiveMassField.from_refinement(ref)
