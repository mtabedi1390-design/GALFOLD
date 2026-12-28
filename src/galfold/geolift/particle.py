"""Hierarchical Particle Encoder and Particle Teacher (Teacher path).

The Teacher consumes *particle* data (coordinates + masses, Msun and kpc in
the volume frame) and produces privileged supervision:

- Teacher Single states: per-cell aggregates of the target grid hierarchy
  (mass fraction, density, moments) at multiple octree levels;
- Teacher Pair states: relations on the sparse edge set the reasoner uses
  (mass ratio, density contrast, separation);
- latent supervision targets: hierarchy mass-fraction maps (coarse 4^3 and
  fine 8^3) for posterior distillation.

Two data front-ends are provided:

1. :class:`ParticleArraySource` — in-memory arrays (used when the raw
   particles are already resident, e.g. voxel-center macro-particles
   reconstructed from a retained CIC volume; documented surrogate);
2. :class:`RawTNGCutoutReader` — streaming, read-only HDF5 reader for raw
   TNG cutout files (PartType4 + GFM_StellarFormationTime > 0 filtering,
   unit conversion with h), for the canonical raw path.

The Teacher is *training-only*: the model asserts a
``TeacherStatus.student_inference_uses_teacher == False`` contract and the
integration test monkeypatches h5py to prove no file access at Student
inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np

from .contracts import TeacherStatus

HUBBLE_h = 0.6774


@dataclass
class ParticleBatch:
    coords_kpc: np.ndarray  # (N, 3) physical kpc, volume frame
    masses_msun: np.ndarray  # (N,) Msun
    n_stars: int = 0
    formation_time_filtered: int = 0  # particles removed by SFT > 0 cut
    source: str = "array"

    def validate(self) -> None:
        assert self.coords_kpc.ndim == 2 and self.coords_kpc.shape[1] == 3
        assert self.masses_msun.ndim == 1
        assert self.coords_kpc.shape[0] == self.masses_msun.shape[0]
        assert np.isfinite(self.coords_kpc).all() and np.isfinite(self.masses_msun).all()
        assert (self.masses_msun > 0).all()


class ParticleArraySource:
    """In-memory particle source (teacher data front-end)."""

    def __init__(self, coords_kpc: np.ndarray, masses_msun: np.ndarray,
                 source: str = "array"):
        self.batch = ParticleBatch(
            coords_kpc=np.asarray(coords_kpc, np.float64),
            masses_msun=np.asarray(masses_msun, np.float64),
            source=source,
        )
        self.batch.validate()

    def load(self) -> ParticleBatch:
        self.batch.validate()
        return self.batch


class RawTNGCutoutReader:
    """Streaming read-only reader for raw TNG subhalo cutout HDF5.

    Unit conversion: x_kpc = value / h ; M_msun = value * 1e10 / h.
    Genuine-star filter: GFM_StellarFormationTime > 0 (stars only; wind
    particles with SFT == 0 are excluded per the GeoLift invariant).
    """

    def __init__(self, path, chunk_rows: int = 1 << 16, h: float = HUBBLE_h):
        import h5py
        from pathlib import Path

        self._h5py = h5py
        self.path = Path(path)
        self.chunk_rows = int(chunk_rows)
        self.h = float(h)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    def iter_batches(self) -> Iterator[ParticleBatch]:
        with self._h5py.File(self.path, "r") as fh:
            grp = fh["PartType4"]
            xyz = grp["Coordinates"]
            mass = grp["Masses"]
            sft = grp.get("GFM_StellarFormationTime")
            n = xyz.shape[0]
            for start in range(0, n, self.chunk_rows):
                stop = min(start + self.chunk_rows, n)
                x = np.asarray(xyz[start:stop], np.float64) / self.h
                m = np.asarray(mass[start:stop], np.float64) * 1e10 / self.h
                keep = np.ones(stop - start, bool)
                filtered = 0
                if sft is not None:
                    keep = np.asarray(sft[start:stop], np.float64) > 0.0
                    filtered = int((~keep).sum())
                pb = ParticleBatch(x[keep], m[keep], n_stars=int(keep.sum()),
                                   formation_time_filtered=filtered,
                                   source=str(self.path))
                if pb.n_stars:
                    pb.validate()
                    yield pb

    def load(self) -> ParticleBatch:
        coords, masses, nstars, filt = [], [], 0, 0
        for pb in self.iter_batches():
            coords.append(pb.coords_kpc)
            masses.append(pb.masses_msun)
            nstars += pb.n_stars
            filt += pb.formation_time_filtered
        return ParticleBatch(np.concatenate(coords), np.concatenate(masses),
                             n_stars=nstars, formation_time_filtered=filt,
                             source=str(self.path))


def volume_macro_particles(volume: np.ndarray, half_extent: float):
    """Voxel-center macro-particles from CIC volume(s) (gridded surrogate).

    Accepts a single (G, G, G) volume -> :class:`ParticleBatch`, or a batched
    (B, G, G, G) array -> list of B batches. The retained npz dataset stores
    CIC volumes, not raw cutouts; feeding voxel centers with voxel masses
    reproduces each mass distribution exactly and is used as the Teacher
    particle source for the real-data run. The surrogate nature is recorded
    in the batch source string.
    """
    volume = np.asarray(volume)
    if volume.ndim == 4:  # (B, G, G, G)
        return [volume_macro_particles(volume[b], half_extent)
                 for b in range(volume.shape[0])]
    G = volume.shape[0]
    step = 2.0 * half_extent / G
    centers = (np.arange(G) + 0.5) * step - half_extent
    cz, cy, cx = np.meshgrid(centers, centers, centers, indexing="ij")
    coords = np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)
    masses = np.asarray(volume, np.float64).reshape(-1)
    keep = masses > 0
    pb = ParticleBatch(coords[keep], masses[keep], n_stars=int(keep.sum()),
                       source=f"cic_volume_surrogate(G={G},E={half_extent})")
    pb.validate()
    return pb


@dataclass
class TeacherStates:
    singles: dict  # level -> (N_cells, C_t) teacher single features
    pairs: dict     # edge key -> (E, C_p) teacher pair features
    latent_targets: dict  # level -> (L^3,) normalized mass-fraction maps
    mass_total_msun: float = 0.0
    status: TeacherStatus = field(default_factory=TeacherStatus)


class HierarchicalParticleEncoder:
    """Aggregate particles onto octree levels; build Teacher states."""

    def __init__(self, half_extent: float, levels=(4, 8), grid: int = 16):
        self.half_extent = float(half_extent)
        self.levels = tuple(levels)
        self.grid = int(grid)

    def _level_fractions(self, coords: np.ndarray, masses: np.ndarray, L: int) -> np.ndarray:
        g = (coords + self.half_extent) / (2 * self.half_extent) * L
        idx = np.clip(np.floor(g).astype(int), 0, L - 1)
        flat = (idx[:, 0] * L + idx[:, 1]) * L + idx[:, 2]
        frac = np.bincount(flat, weights=masses, minlength=L ** 3) / max(masses.sum(), 1e-30)
        return frac.reshape(L, L, L)

    def encode(self, batch: ParticleBatch, edges=None, cell_coords=None) -> TeacherStates:
        c, m = batch.coords_kpc, batch.masses_msun
        total = float(m.sum())
        singles, targets = {}, {}
        for L in self.levels:
            frac = self._level_fractions(c, m, L)
            dens = np.log1p(frac * 1e3)  # bounded density-like feature
            singles[L] = np.stack([frac.reshape(-1), dens.reshape(-1)], axis=1)
            targets[L] = frac
        pairs = {}
        if edges is not None and cell_coords is not None:
            i, j = edges
            ci, cj = cell_coords[i], cell_coords[j]
            sep = np.linalg.norm(ci - cj, axis=1)
            fi = _cell_frac_lookup(singles, self.levels[-1], self.grid, i)
            fj = _cell_frac_lookup(singles, self.levels[-1], self.grid, j)
            pairs["default"] = np.stack(
                [sep / (2 * self.half_extent),
                 np.log1p(fi * 1e3), np.log1p(fj * 1e3),
                 np.log1p(np.maximum(fi, 1e-9) / np.maximum(fj, 1e-9))], axis=1)
        status = TeacherStatus(enabled=True, data_source=batch.source)
        return TeacherStates(singles=singles, pairs=pairs,
                             latent_targets=targets, mass_total_msun=total,
                             status=status)


def _cell_frac_lookup(singles: dict, L: int, grid: int, idx: np.ndarray) -> np.ndarray:
    """Fine-level teacher fraction evaluated at grid-cell indices."""
    frac = singles[L][:, 0].reshape(L, L, L)
    scale = grid // L
    if scale == 1:
        return frac.reshape(-1)[idx]
    ii = np.minimum((idx // (grid * grid)) // scale, L - 1)
    jj = np.minimum(((idx // grid) % grid) // scale, L - 1)
    kk = np.minimum((idx % grid) // scale, L - 1)
    return frac[ii, jj, kk]


class ParticleTeacher:
    """Teacher = hierarchical particle encoder + supervision targets.

    ``supervise()`` handles one galaxy; ``supervise_batch()`` stacks a list
    of batches into batched teacher states (singles (B, N, 2), latent
    targets (B, L^3)). ``assisted()`` returns teacher states for the
    reasoner's TEACHER_ASSISTED mode; the caller must never construct or
    use the Teacher at Student inference time.
    """

    def __init__(self, encoder: Optional[HierarchicalParticleEncoder] = None):
        self.encoder = encoder or HierarchicalParticleEncoder(half_extent=16.13)

    def supervise(self, batch: ParticleBatch, edges=None, cell_coords=None) -> TeacherStates:
        return self.encoder.encode(batch, edges=edges, cell_coords=cell_coords)

    def supervise_batch(self, batches: list) -> TeacherStates:
        """Stack per-galaxy states into batched arrays (B, ...) shapes."""
        if isinstance(batches, ParticleBatch):
            batches = [batches]
        states = [self.encoder.encode(b) for b in batches]
        B = len(states)
        singles = {L: np.stack([st.singles[L] for st in states], axis=0)
                    for L in states[0].singles}
        targets = {L: np.stack([st.latent_targets[L].reshape(-1) for st in states],
                                 axis=0) for L in states[0].latent_targets}
        masses = [st.mass_total_msun for st in states]
        src = states[0].status.data_source
        return TeacherStates(singles=singles, pairs={}, latent_targets=targets,
                              mass_total_msun=float(np.sum(masses)),
                              status=TeacherStatus(enabled=True,
                                                      data_source=f"batch({B})|{src}"))
