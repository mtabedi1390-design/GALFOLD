"""Hierarchical Particle Encoder and Particle Teacher (Teacher path).

The Teacher consumes *particle* data — coordinates (kpc) and masses (Msun)
of genuine stars (PartType4, ``GFM_StellarFormationTime > 0``; wind-phase
particles excluded) — and produces privileged training-time supervision:

* **Teacher Single states** per cell and octree level: mass fraction,
  log-density, sub-cell centroid offset (3) and diagonal second moments
  (3) — geometric information the Student cannot observe directly;
* **Teacher Pair states** on the reasoner's sparse edge set: separation,
  both endpoint log-densities and the density contrast;
* **latent targets**: hierarchy mass-fraction maps per level;
* **refinement targets**: for every parent cell at level L the 8 child
  fractions at level L+1 (multinomial mass quanta), used to supervise the
  learned mass-conserving splits;
* **total mass**.

Data front-ends:

1. :class:`RawTNGCutoutReader` — streaming, read-only HDF5 reader for raw
   TNG cutouts (PartType4 + SFT > 0 filter, units from the snapshot
   header: x_kpc = x / h, M_msun = m * 1e10 / h);
2. :class:`ParticleArraySource` — in-memory arrays (synthetic-native
   populations or already-resident particles);
3. :func:`volume_macro_particles` — voxel-centre surrogate from a gridded
   volume (labelled as a surrogate in ``source``; used only when raw
   particles are unavailable).

The Teacher is *training-only*: ``TeacherStatus.student_inference_uses_teacher``
is False by contract and the reasoner raises if Teacher states reach it in
STUDENT mode.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# Per-galaxy Teacher encoding is numpy bincount work (GIL released inside
# numpy), so a batch of galaxies is encoded on a small thread pool. Kaggle GPU
# sessions expose 4 cores; GEOLIFT_TEACHER_THREADS overrides the pool size.
TEACHER_THREADS = max(1, min(4, int(os.environ.get("GEOLIFT_TEACHER_THREADS", os.cpu_count() or 1))))

from .contracts import TeacherStatus

HUBBLE_h = 0.6774
SINGLE_FEATURES = 8   # frac, log dens, centroid(3), moments(3)
PAIR_FEATURES = 4     # separation, log dens i, log dens j, contrast


@dataclass
class ParticleBatch:
    coords_kpc: np.ndarray  # (N, 3) physical kpc, volume frame (array-axis order)
    masses_msun: np.ndarray  # (N,) Msun
    n_stars: int = 0
    formation_time_filtered: int = 0  # particles removed by the SFT > 0 cut
    source: str = "array"
    meta: dict = field(default_factory=dict)

    def validate(self) -> None:
        assert self.coords_kpc.ndim == 2 and self.coords_kpc.shape[1] == 3
        assert self.masses_msun.ndim == 1
        assert self.coords_kpc.shape[0] == self.masses_msun.shape[0]
        assert self.coords_kpc.shape[0] > 0, "a genuine-star particle batch cannot be empty"
        assert np.isfinite(self.coords_kpc).all() and np.isfinite(self.masses_msun).all()
        assert (self.masses_msun > 0).all()
        if self.meta.get("genuine_star_filter") is not None:
            assert self.meta["genuine_star_filter"] == "GFM_StellarFormationTime>0"


class ParticleArraySource:
    def __init__(self, coords_kpc, masses_msun, source: str = "array", meta: Optional[dict] = None):
        self.batch = ParticleBatch(np.asarray(coords_kpc, np.float64),
                                   np.asarray(masses_msun, np.float64), source=source,
                                   n_stars=int(len(masses_msun)), meta=meta or {})
        self.batch.validate()

    def load(self) -> ParticleBatch:
        self.batch.validate()
        return self.batch


class RawTNGCutoutReader:
    """Streaming read-only reader for a raw TNG subhalo cutout (HDF5).

    Genuine-star filter: ``GFM_StellarFormationTime > 0``. The SFT dataset
    is *required* — a cutout without it cannot establish that wind-phase
    particles are excluded and is rejected (data-contract repair).
    """

    def __init__(self, path, chunk_rows: int = 1 << 16, h: Optional[float] = None):
        import h5py
        from pathlib import Path

        self._h5py = h5py
        self.path = Path(path)
        self.chunk_rows = int(chunk_rows)
        self._h = h

    @property
    def h(self) -> float:
        if self._h is None:
            with self._h5py.File(self.path, "r") as fh:
                self._h = float(fh["Header"].attrs["HubbleParam"])
        return float(self._h)

    def iter_batches(self) -> Iterator[ParticleBatch]:
        with self._h5py.File(self.path, "r") as fh:
            grp = fh["PartType4"]
            if "GFM_StellarFormationTime" not in grp:
                raise ValueError("cutout lacks GFM_StellarFormationTime: cannot enforce genuine-star filter")
            xyz, mass, sft = grp["Coordinates"], grp["Masses"], grp["GFM_StellarFormationTime"]
            n = xyz.shape[0]
            for start in range(0, n, self.chunk_rows):
                stop = min(start + self.chunk_rows, n)
                x = np.asarray(xyz[start:stop], np.float64) / self.h
                m = np.asarray(mass[start:stop], np.float64) * 1e10 / self.h
                keep = np.asarray(sft[start:stop], np.float64) > 0.0
                pb = ParticleBatch(x[keep], m[keep], n_stars=int(keep.sum()),
                                   formation_time_filtered=int((~keep).sum()), source=str(self.path),
                                   meta={"genuine_star_filter": "GFM_StellarFormationTime>0", "h": self.h})
                if pb.n_stars:
                    pb.validate()
                    yield pb

    def load(self) -> ParticleBatch:
        coords, masses, nstars, filt = [], [], 0, 0
        for pb in self.iter_batches():
            coords.append(pb.coords_kpc); masses.append(pb.masses_msun)
            nstars += pb.n_stars; filt += pb.formation_time_filtered
        return ParticleBatch(np.concatenate(coords), np.concatenate(masses), n_stars=nstars,
                             formation_time_filtered=filt, source=str(self.path),
                             meta={"genuine_star_filter": "GFM_StellarFormationTime>0", "h": self.h})


def volume_macro_particles(volume: np.ndarray, half_extent: float):
    """Voxel-centre macro-particles from CIC volume(s) — a *surrogate* source.

    Reproduces the gridded mass distribution exactly but carries no sub-cell
    information; ``source`` records the surrogate nature.
    """
    volume = np.asarray(volume)
    if volume.ndim == 4:
        return [volume_macro_particles(volume[b], half_extent) for b in range(volume.shape[0])]
    G = volume.shape[0]
    step = 2.0 * half_extent / G
    centers = (np.arange(G) + 0.5) * step - half_extent
    c0, c1, c2 = np.meshgrid(centers, centers, centers, indexing="ij")
    coords = np.stack((c0, c1, c2), axis=-1).reshape(-1, 3)
    masses = volume.reshape(-1).astype(np.float64)
    keep = masses > 0
    pb = ParticleBatch(coords[keep], masses[keep], n_stars=int(keep.sum()),
                       source=f"cic_volume_surrogate(G={G},E={half_extent})")
    pb.validate()
    return pb


def _cell_index(coords: np.ndarray, L: int, E: float) -> np.ndarray:
    g = (coords + E) / (2 * E) * L
    return np.clip(np.floor(g).astype(int), 0, L - 1)


def in_box(coords: np.ndarray, E: float) -> np.ndarray:
    """Boolean mask of particles strictly inside the cubic domain |x| < E."""
    return np.all(np.abs(coords) < E, axis=1)


def level_mass_grid(coords: np.ndarray, masses: np.ndarray, L: int, E: float) -> np.ndarray:
    """(L, L, L) particle-deposited masses (nearest-grid; array-axis order).

    Particles outside the domain are excluded, never clipped onto the edge
    cells (which would fabricate mass at the boundary of the reconstruction).
    """
    inside = in_box(coords, E)
    if not bool(inside.all()):
        coords, masses = coords[inside], masses[inside]
    if len(coords) == 0:
        return np.zeros((L, L, L))
    idx = _cell_index(coords, L, E)
    flat = (idx[:, 0] * L + idx[:, 1]) * L + idx[:, 2]
    return np.bincount(flat, weights=masses, minlength=L ** 3).reshape(L, L, L)


def level_single_states(coords: np.ndarray, masses: np.ndarray, L: int, E: float) -> np.ndarray:
    """(L^3, 8) teacher singles: frac, log dens, centroid offset (3), moments (3)."""
    idx = _cell_index(coords, L, E)
    flat = (idx[:, 0] * L + idx[:, 1]) * L + idx[:, 2]
    n = L ** 3
    grid = np.bincount(flat, weights=masses, minlength=n)
    total = max(grid.sum(), 1e-30)
    frac = grid / total
    cell = 2 * E / L
    centers = -E + (np.arange(L) + 0.5) * cell
    # local offset of each particle from its cell centre, in cell units
    ii = idx[:, 0]; jj = idx[:, 1]; kk = idx[:, 2]
    off = np.stack([coords[:, 0] - centers[ii], coords[:, 1] - centers[jj], coords[:, 2] - centers[kk]], axis=1) / cell
    mom = np.zeros((n, 6))
    for d in range(3):  # bincount is ~50x faster than np.add.at for large N
        mom[:, d] = np.bincount(flat, weights=masses * off[:, d], minlength=n)
        mom[:, 3 + d] = np.bincount(flat, weights=masses * off[:, d] ** 2, minlength=n)
    msum = np.maximum(grid, 1e-30)
    m1 = mom[:, :3] / msum[:, None]
    m2 = mom[:, 3:6] / msum[:, None]
    feats = np.zeros((n, SINGLE_FEATURES), np.float64)
    feats[:, 0] = frac
    feats[:, 1] = np.log1p(frac * n)
    feats[:, 2:5] = m1
    feats[:, 5:8] = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))
    return feats


def refinement_targets(coords: np.ndarray, masses: np.ndarray, L: int, E: float) -> Tuple[np.ndarray, np.ndarray]:
    """Child fractions of every level-L cell when split into 8 (level L+1).

    Returns ``(frac (L^3, 8), valid (L^3,))``; child order k ->
    octant (k & 1, (k >> 1) & 1, (k >> 2) & 1) in array-axis order, the
    same order as ``SparseOctreeRefiner.split_children``.
    """
    idx = _cell_index(coords, 2 * L, E)  # level 2L
    child_k = (idx[:, 0] & 1) | ((idx[:, 1] & 1) << 1) | ((idx[:, 2] & 1) << 2)
    parent = ((idx[:, 0] >> 1) * L + (idx[:, 1] >> 1)) * L + (idx[:, 2] >> 1)
    flat = parent * 8 + child_k
    grid = np.bincount(flat, weights=masses, minlength=L ** 3 * 8).reshape(L ** 3, 8)
    tot = grid.sum(axis=1)
    valid = tot > 0
    frac = np.zeros_like(grid)
    frac[valid] = grid[valid] / tot[valid, None]
    return frac, valid


@dataclass
class TeacherStates:
    singles: dict            # level -> (B, N_cells, 8) or (N_cells, 8)
    pairs: dict              # edge-set name -> (B, E, 4) or (E, 4)
    latent_targets: dict     # level -> (B, L^3) normalised mass fractions
    refinement_targets: dict  # level -> (frac (B, L^3, 8), valid (B, L^3))
    mass_total_msun: np.ndarray
    status: TeacherStatus = field(default_factory=TeacherStatus)


class HierarchicalParticleEncoder:
    """Aggregate particles onto octree levels; build Teacher states."""

    def __init__(self, half_extent: float, levels=(4, 8), grid: int = 16,
                 refinement_levels: Tuple[int, ...] = ()):
        self.half_extent = float(half_extent)
        self.levels = tuple(levels)
        self.grid = int(grid)
        self.refinement_levels = tuple(refinement_levels)

    def encode(self, batch: ParticleBatch, edges=None, cell_coords=None) -> dict:
        c, m = batch.coords_kpc, batch.masses_msun
        singles, targets, refine = {}, {}, {}
        for L in self.levels:
            singles[L] = level_single_states(c, m, L, self.half_extent)
            targets[L] = singles[L][:, 0].copy()
        for L in self.refinement_levels:
            refine[L] = refinement_targets(c, m, L, self.half_extent)
        pairs = {}
        if edges is not None:
            ei, ej = np.asarray(edges[0]), np.asarray(edges[1])
            L = self.levels[-1]
            fl = singles[L][:, 0].reshape(L, L, L)
            scale = self.grid // L
            def lookup(idx):
                if scale == 1:
                    return fl.reshape(-1)[idx]
                ii = np.minimum((idx // (self.grid * self.grid)) // scale, L - 1)
                jj = np.minimum(((idx // self.grid) % self.grid) // scale, L - 1)
                kk = np.minimum((idx % self.grid) // scale, L - 1)
                return fl[ii, jj, kk]
            fi, fj = lookup(ei), lookup(ej)
            sep = np.linalg.norm(cell_coords[ei] - cell_coords[ej], axis=1) / (2 * self.half_extent)
            pairs["default"] = np.stack([sep, np.log1p(fi * L ** 3), np.log1p(fj * L ** 3),
                                         np.log(np.maximum(fi, 1e-9) / np.maximum(fj, 1e-9))], axis=1)
        return {"singles": singles, "pairs": pairs, "latent_targets": targets,
                "refinement_targets": refine, "mass_total_msun": float(m.sum()),
                "source": batch.source}


class ParticleTeacher:
    """Teacher = hierarchical particle encoder + supervision targets."""

    def __init__(self, encoder: Optional[HierarchicalParticleEncoder] = None):
        self.encoder = encoder or HierarchicalParticleEncoder(half_extent=16.13)

    def supervise(self, batch: ParticleBatch, edges=None, cell_coords=None) -> dict:
        return self.encoder.encode(batch, edges=edges, cell_coords=cell_coords)

    def supervise_batch(self, batches: list, edges=None, cell_coords=None) -> TeacherStates:
        """Stack per-galaxy states into batched arrays (B, ...)."""
        if isinstance(batches, ParticleBatch):
            batches = [batches]
        n_threads = min(TEACHER_THREADS, len(batches))
        if n_threads > 1:
            with ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="teacher") as pool:
                states = list(pool.map(lambda b: self.encoder.encode(b, edges=edges, cell_coords=cell_coords), batches))
        else:
            states = [self.encoder.encode(b, edges=edges, cell_coords=cell_coords) for b in batches]
        singles = {L: np.stack([st["singles"][L] for st in states]) for L in states[0]["singles"]}
        targets = {L: np.stack([st["latent_targets"][L] for st in states]) for L in states[0]["latent_targets"]}
        refine = {}
        for L in states[0]["refinement_targets"]:
            refine[L] = (np.stack([st["refinement_targets"][L][0] for st in states]),
                         np.stack([st["refinement_targets"][L][1] for st in states]))
        pairs = {k: np.stack([st["pairs"][k] for st in states]) for k in states[0]["pairs"]}
        masses = np.array([st["mass_total_msun"] for st in states])
        src = states[0]["source"]
        return TeacherStates(singles=singles, pairs=pairs, latent_targets=targets,
                             refinement_targets=refine, mass_total_msun=masses,
                             status=TeacherStatus(enabled=True, data_source=f"batch({len(states)})|{src}"))
