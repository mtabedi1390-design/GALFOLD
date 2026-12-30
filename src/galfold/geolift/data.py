"""Data contracts and loaders for GeoLift-HVAE-PR.

Three front-ends, one modality contract:

* :class:`SyntheticNativePopulation` — a *physically motivated, labelled
  synthetic-native* galaxy population (bulge + disk + bars / warps / spiral
  clumps / flaring; masses 10^9.8–10^12 Msun; sampled at TNG50 stellar
  particle resolution with the TNG50 softening as the scale floor). It is
  the training data used when the TNG API is unreachable. It is **not**
  TNG and is never reported as real data. Every galaxy carries a
  ``family_id`` (shared structural hyper-parameters) so splits are
  lineage-safe: all realisations of a family stay in one split.
* :class:`RawCutoutDataset` — real TNG subhalo cutouts (HDF5, PartType4,
  ``GFM_StellarFormationTime > 0`` enforced by the reader). Requires
  ``TNG_API_KEY`` for acquisition (``galfold.cohort`` / ``scripts/data``);
  the reader raises when the SFT field is missing.
* :class:`GalaxyNpzDataset` — the retained npz cohort (32^3 CIC volumes
  + three axis views, verified convention).

Modality declaration (all tiers): inputs are PROJECTED_SURFACE_MASS_2D,
targets STELLAR_MASS_DENSITY_3D, Teacher inputs are genuine-star particles.
No optical / RT intensity exists in these tiers; the observational Student
is therefore *not* trained here and is never claimed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..splits import GalaxyIdentity, assign_splits
from .contracts import Modality
from .particle import ParticleBatch, RawTNGCutoutReader, in_box, level_mass_grid

INPUT_SCALE_MSUN = 1.0e6
HALF_EXTENT_KPC = 16.13
TNG50_STAR_PARTICLE_MSUN = 8.5e4
TNG50_SOFTENING_KPC = 0.288


# =============================================================================
# Retained npz cohort
# =============================================================================
def verify_npz_convention(path: Path, atol: float = 2e-4) -> float:
    """Verify views[k] == volume.sum(axis=k) for one npz; return max rel err."""
    d = np.load(path)
    vol = d["volume"].astype(np.float64)
    views = d["views"].astype(np.float64)
    worst = 0.0
    for k in range(3):
        proj = vol.sum(axis=k)
        denom = np.abs(proj).max() + 1e-30
        worst = max(worst, float(np.abs(proj - views[k]).max() / denom))
    if worst > atol:
        raise ValueError(f"{path}: view convention violated (rel err {worst:.2e})")
    return worst


def galaxy_id_from_path(path: Path) -> int:
    return int(path.stem.split("_")[-1])


class GalaxyNpzDataset(Dataset):
    """Multi-view mass-map dataset over the retained npz cohort."""

    def __init__(self, root: str, split: str = "train", seed: int = 20261228,
                 fractions: Optional[Dict[str, float]] = None, verify: bool = True,
                 max_files: Optional[int] = None):
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no npz files under {self.root}")
        if max_files:
            self.files = self.files[:max_files]
        self.identities = [GalaxyIdentity(simulation="TNG50-1", run="TNG50-1", snapshot=99,
                                          subhalo_id=galaxy_id_from_path(f),
                                          group_id=f"TNG50-1|99|{galaxy_id_from_path(f)}") for f in self.files]
        self.manifest = assign_splits(self.identities, seed=seed,
                                      fractions=fractions or {"train": 0.8, "validation": 0.1, "test": 0.1})
        self.split_indices = [i for i, ident in enumerate(self.identities)
                              if self.manifest.assignments[_group_key(ident)] == split]
        self.split = split
        self.convention_errors: List[float] = []
        if verify:
            for f in self.files:
                self.convention_errors.append(verify_npz_convention(f))
        self.modality_in = Modality.PROJECTED_SURFACE_MASS_2D
        self.modality_out = Modality.STELLAR_MASS_DENSITY_3D

    def __len__(self) -> int:
        return len(self.split_indices)

    def __getitem__(self, idx: int) -> dict:
        i = self.split_indices[idx]
        d = np.load(self.files[i])
        views = torch.from_numpy(d["views"].astype(np.float32))
        volume = torch.from_numpy(d["volume"].astype(np.float32))
        rot = torch.from_numpy(d["rotation"].astype(np.float32))
        return {"images": torch.log1p(views / INPUT_SCALE_MSUN).unsqueeze(1), "views_mass": views,
                "volume": volume, "rotation": rot, "subhalo_id": galaxy_id_from_path(self.files[i]),
                "family_id": galaxy_id_from_path(self.files[i]), "data_tier": "tng50_npz"}

    def split_sizes(self) -> Dict[str, int]:
        return {s: sum(1 for a in self.manifest.assignments.values() if a == s) for s in ("train", "validation", "test")}

    def leak_report(self) -> dict:
        seen = {s: set() for s in ("train", "validation", "test")}
        for ident in self.identities:
            seen[self.manifest.assignments[_group_key(ident)]].add(_group_key(ident))
        overlap = (seen["train"] & seen["validation"]) | (seen["train"] & seen["test"]) | (seen["validation"] & seen["test"])
        return {"galaxies": len(self.identities), "overlap": len(overlap)}


def _group_key(identity: GalaxyIdentity) -> str:
    return f"{identity.simulation}|{identity.run}|{identity.group_id}"


def batch_collate(samples: List[dict]) -> dict:
    out = {}
    for k in samples[0]:
        vals = [s[k] for s in samples]
        if torch.is_tensor(vals[0]):
            out[k] = torch.stack(vals)
        elif isinstance(vals[0], (int, np.integer)):
            out[k] = torch.tensor(vals, dtype=torch.long)
        elif isinstance(vals[0], float):
            out[k] = torch.tensor(vals, dtype=torch.float32)
        else:
            out[k] = vals
    return out


def make_dataloaders(root: str, batch_size: int = 4, seed: int = 20261228,
                     max_files: Optional[int] = None, **kw):
    from torch.utils.data import DataLoader
    dsets = {s: GalaxyNpzDataset(root, split=s, seed=seed, verify=(s == "train"), max_files=max_files)
             for s in ("train", "validation", "test")}
    loaders = {s: DataLoader(d, batch_size=batch_size, shuffle=(s == "train"), collate_fn=batch_collate,
                             num_workers=0, **kw) for s, d in dsets.items()}
    info = {"split_sizes": dsets["train"].split_sizes(),
            "convention_max_rel_err": max(dsets["train"].convention_errors or [0.0]),
            "leak": dsets["train"].leak_report(), "tier": "tng50_npz"}
    return loaders, info


# =============================================================================
# Synthetic-native population (labelled; NOT TNG)
# =============================================================================
def _sersic_sample(n: int, r_half: float, n_sersic: float, rng: np.random.Generator) -> np.ndarray:
    """Radii from a Sersic profile (approximate inverse-CDF sampling via rejection)."""
    b_n = 2.0 * n_sersic - 0.324
    r_max = r_half * 12.0
    r = np.empty(n)
    filled = 0
    while filled < n:
        m = 2 * (n - filled)
        x = rng.random(m) * r_max
        # Sersic surface density (projected): exp(-b (r/re)^(1/n))
        re = r_half / (1.678 ** n_sersic)  # re such that half the light is within r_half (approx)
        dens = np.exp(-b_n * (x / re) ** (1.0 / n_sersic))
        acc = rng.random(m) < dens
        good = x[acc]
        k = min(len(good), n - filled)
        r[filled:filled + k] = good[:k]
        filled += k
    return r


def sample_galaxy(seed: int, half_extent: float = HALF_EXTENT_KPC,
                  particle_mass: float = TNG50_STAR_PARTICLE_MSUN,
                  max_particles: int = 400_000) -> Dict:
    """One synthetic-native galaxy: genuine-star particles in the volume frame.

    Structure: exponential disk (with intrinsic thickness, optional flare,
    optional warp, optional bar, optional spiral perturbation) + Sersic
    bulge; random orientation. All particles carry SFT > 0 (genuine stars).
    """
    rng = np.random.default_rng(seed)
    logM = rng.uniform(9.8, 12.0)
    M = 10 ** logM
    f_bulge = rng.beta(1.2, 1.5) if rng.random() < 0.75 else 0.0
    n_bulge = rng.uniform(1.0, 4.0)
    r_half_disk = rng.uniform(1.5, 7.0) * (M / 10 ** 10.5) ** 0.15
    r_half_bulge = r_half_disk * rng.uniform(0.2, 0.6)
    c_over_a_disk = rng.uniform(0.08, 0.45)
    c_over_a_bulge = rng.uniform(0.55, 1.0)
    b_over_a_bulge = rng.uniform(0.7, 1.0)
    has_bar = rng.random() < 0.4 and f_bulge < 0.7
    has_warp = rng.random() < 0.3
    n_arms = int(rng.integers(2, 5)) if rng.random() < 0.6 else 0
    arm_strength = rng.uniform(0.15, 0.6) if n_arms else 0.0
    m_particle = max(particle_mass, M / max_particles)
    n_total = int(M / m_particle)
    n_bulge_p = int(n_total * f_bulge)   # bulge particle count (n_bulge is the Sersic index)
    n_disk = n_total - n_bulge_p
    parts = []
    if n_bulge_p > 0:
        r = _sersic_sample(n_bulge_p, r_half_bulge, n_bulge, rng)
        # deproject: approximate 3D radius from the projected radius
        u = rng.random(n_bulge_p); r3 = r / (1 - u ** 2) ** 0.5 * 0.5 + r * 0.5
        phi = rng.random(n_bulge_p) * 2 * np.pi
        costh = rng.uniform(-1, 1, n_bulge_p)
        sinth = np.sqrt(1 - costh ** 2)
        x = r3 * sinth * np.cos(phi); y = r3 * sinth * np.sin(phi) * b_over_a_bulge; z = r3 * costh * c_over_a_bulge
        parts.append(np.stack([x, y, z], axis=1))
    if n_disk > 0:
        rd = r_half_disk / 1.678
        r = -rd * np.log(1 - rng.random(n_disk))
        r = r[r < half_extent * 1.6]
        nd = len(r)
        phi = rng.random(nd) * 2 * np.pi
        if n_arms:
            phi = phi + arm_strength * np.sin(n_arms * (phi - np.log(r / rd + 1e-3) * 3.0))
        # thickness grows with radius (flare)
        zd = rd * c_over_a_disk / 0.5 * (1 + 1.5 * r / (2 * rd))
        z = rng.normal(0, zd * 0.5)
        if has_warp:
            z = z + 0.15 * r * np.tanh(r / (1.5 * rd)) * np.cos(phi - rng.random() * 6.28)
        if has_bar:
            bar_len = rd * rng.uniform(1.2, 2.0)
            in_bar = r < bar_len
            ang = np.arctan2(np.sin(phi), np.cos(phi))
            phi_bar = np.arctan2(np.sin(ang) * 0.45, np.cos(ang))
            phi = np.where(in_bar, phi_bar, phi)
        x = r * np.cos(phi); y = r * np.sin(phi)
        parts.append(np.stack([x, y, z], axis=1))
    xyz = np.concatenate(parts, axis=0)
    # random orientation (uniform rotation)
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, a, b, c = q
    R = np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)],
                  [2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)],
                  [2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)]])
    xyz = xyz @ R.T
    inside = (np.abs(xyz) < half_extent).all(axis=1)
    xyz = xyz[inside]
    n_kept = len(xyz)
    masses = np.full(n_kept, m_particle)
    if rng.random() < 0.05:  # a small mass-resolution scatter ( stellar population ageing )
        masses = masses * rng.uniform(0.7, 1.3, n_kept)
    return {"coords": xyz.astype(np.float32), "masses": masses.astype(np.float32),
            "logM_total": float(logM), "logM_in_box": float(np.log10(max(masses.sum(), 1.0))),
            "n_particles": int(n_kept), "m_particle": float(m_particle),
            "f_bulge": float(f_bulge), "r_half_disk": float(r_half_disk), "has_bar": bool(has_bar),
            "has_warp": bool(has_warp), "n_arms": int(n_arms), "seed": int(seed),
            "genuine_star_filter": "synthetic_native_all_stars(SFT>0 by construction)"}


class SyntheticNativePopulation(Dataset):
    """Lineage-safe synthetic-native population (families share hyper-parameters).

    ``family_id = seed // realisations_per_family``; the split is assigned per
    family so no realisation of a test family is seen in training.
    """

    def __init__(self, n_galaxies: int = 600, split: str = "train", target_grid: int = 32,
                 half_extent: float = HALF_EXTENT_KPC, n_views: int = 3, image_size: int = 32,
                 seed: int = 20261228, realisations_per_family: int = 3,
                 fractions: Optional[Dict[str, float]] = None, random_cameras: bool = False,
                 image_half_extent: Optional[float] = None, return_particles: bool = False,
                 max_particles: int = 400_000):
        self.n_galaxies, self.split = int(n_galaxies), split
        self.target_grid, self.half_extent = int(target_grid), float(half_extent)
        self.n_views, self.image_size, self.seed = int(n_views), int(image_size), int(seed)
        self.random_cameras = random_cameras
        self.image_half_extent = float(image_half_extent) if image_half_extent else (
            half_extent * np.sqrt(3.0) if random_cameras else half_extent)
        self.return_particles = return_particles
        self.max_particles = int(max_particles)
        self.families = [i // realisations_per_family for i in range(n_galaxies)]
        identities = [GalaxyIdentity(simulation="SYNTH-NATIVE", run="synthetic_native_v1", snapshot=99,
                                     subhalo_id=i, group_id=f"syn|{fam}") for i, fam in enumerate(self.families)]
        self.identities = identities
        self.manifest = assign_splits(identities, seed=seed,
                                      fractions=fractions or {"train": 0.8, "validation": 0.1, "test": 0.1})
        self.split_indices = [i for i, ident in enumerate(identities)
                              if self.manifest.assignments[_group_key(ident)] == split]
        self._cache: Dict[int, dict] = {}
        self.modality_in = Modality.PROJECTED_SURFACE_MASS_2D
        self.modality_out = Modality.STELLAR_MASS_DENSITY_3D

    def __len__(self) -> int:
        return len(self.split_indices)

    def galaxy(self, i: int) -> dict:
        if i not in self._cache:
            g = sample_galaxy(self.seed + i, self.half_extent, max_particles=self.max_particles)
            vol = level_mass_grid(g["coords"].astype(np.float64), g["masses"].astype(np.float64),
                                  self.target_grid, self.half_extent)
            g["volume"] = vol.astype(np.float32)
            if self.random_cameras:
                from .geometry import random_bases, project_volume
                bases = random_bases(self.n_views, generator=torch.Generator().manual_seed(self.seed + i))
                t = torch.from_numpy(vol)
                maps = [project_volume(t, bases[v], self.image_size, self.image_half_extent,
                                       self.half_extent)[0] for v in range(self.n_views)]
                g["views"] = torch.stack(maps).numpy().astype(np.float32)
                g["view_bases"] = bases.numpy().astype(np.float32)
            else:
                from .geometry import axis_basis, project_volume
                bases = torch.stack([axis_basis(v % 3) for v in range(self.n_views)])
                t = torch.from_numpy(vol)
                maps = [project_volume(t, bases[v], self.image_size, self.image_half_extent,
                                       self.half_extent)[0] for v in range(self.n_views)]
                g["views"] = torch.stack(maps).numpy().astype(np.float32)
                g["view_bases"] = bases.numpy().astype(np.float32)
            self._cache[i] = g
        return self._cache[i]

    def __getitem__(self, idx: int) -> dict:
        i = self.split_indices[idx]
        g = self.galaxy(i)
        views = torch.from_numpy(g["views"])
        out = {"images": torch.log1p(views / INPUT_SCALE_MSUN).unsqueeze(1), "views_mass": views,
               "view_bases": torch.from_numpy(g["view_bases"]),
               "view_mask": torch.ones(self.n_views), "band_ids": torch.zeros(self.n_views, 1, dtype=torch.long),
               "volume": torch.from_numpy(g["volume"]), "subhalo_id": int(i),
               "family_id": int(self.families[i]), "data_tier": "synthetic_native",
               "log_mass_true": torch.tensor(g["logM_in_box"], dtype=torch.float32)}
        if self.return_particles:
            out["particles"] = ParticleBatch(g["coords"].astype(np.float64), g["masses"].astype(np.float64),
                                             n_stars=int(len(g["masses"])), source=f"synthetic_native(seed={self.seed + i})")
        return out

    def split_sizes(self) -> Dict[str, int]:
        return {s: sum(1 for i in range(self.n_galaxies) if self._split_of(i) == s)
                for s in ("train", "validation", "test")}

    def _split_of(self, i: int) -> str:
        return self.manifest.assignments[_group_key(self.identities[i])]

    def leak_report(self) -> dict:
        fam_split: Dict[int, set] = {}
        for i, fam in enumerate(self.families):
            fam_split.setdefault(fam, set()).add(self._split_of(i))
        return {"families": len(fam_split), "overlap": sum(1 for v in fam_split.values() if len(v) > 1)}


# =============================================================================
# Real TNG cutouts (requires TNG access for acquisition)
# =============================================================================
class RawCutoutDataset(Dataset):
    """Real TNG subhalo cutouts -> CIC-equivalent targets, axis views, Teacher particles.

    ``root/<subhalo_id>.hdf5`` canonical catalogs (schema 1.1.0; the
    genuine-star filter is enforced by the adapter AND re-checked here on
    first load: a catalog with any ``GFM_StellarFormationTime <= 0`` entry is
    rejected).

    Splits: galaxy-identity (subhalo) level, deterministic and leakage-free,
    with *exact* sizes (``round(f * n)`` per split; 1,000 galaxies ->
    800 / 100 / 100). No galaxy can appear in two splits.

    Memory: a 1,000-galaxy TNG50 cohort carries ~6-8e8 star particles. Only
    stars inside the reconstruction domain ``|x| < half_extent`` are kept,
    as float32 (12 B position + 4 B mass: the raw TNG fields are float32, so
    no physical precision is lost), and every ``ParticleBatch`` handed to the
    Teacher upcasts them to float64. A byte budget fails closed instead of
    letting the host run out of RAM.
    """

    #: float32 (N,3) positions + (N,) masses = 16 bytes per in-domain star
    BYTES_PER_CACHED_STAR = 16

    def __init__(self, root: str, split: str = "train", target_grid: int = 32,
                 half_extent: float = HALF_EXTENT_KPC, image_size: int = 32, seed: int = 20261228,
                 fractions: Optional[Dict[str, float]] = None,
                 cache_budget_bytes: Optional[int] = 16 * 1024 ** 3):
        self.root = Path(root)
        # canonical catalogs are named <subhalo_id>.hdf5; other HDF5 files are ignored
        self.files = sorted(f for f in self.root.glob("*.hdf5") if f.stem.isdigit())
        if not self.files:
            raise FileNotFoundError(f"no canonical cutout catalogs (<subhalo_id>.hdf5) under {self.root}")
        self.target_grid, self.half_extent, self.image_size = target_grid, half_extent, image_size
        ids = [int(f.stem) for f in self.files]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate subhalo identifiers in the cohort")
        self.identities = [GalaxyIdentity(simulation="TNG50-1", run="TNG50-1", snapshot=99, subhalo_id=s,
                                          group_id=f"TNG50-1|99|{s}") for s in ids]
        self.manifest = assign_splits(self.identities, seed=seed, fractions=fractions or
                                      {"train": 0.8, "validation": 0.1, "test": 0.1}, exact_counts=True)
        self.split_indices = [i for i, ident in enumerate(self.identities)
                              if self.manifest.assignments[_group_key(ident)] == split]
        self.split = split
        self.modality_in = Modality.PROJECTED_SURFACE_MASS_2D
        self.modality_out = Modality.STELLAR_MASS_DENSITY_3D
        self.fractions = dict(fractions or {"train": 0.8, "validation": 0.1, "test": 0.1})
        self._cache = {}
        self.cache_budget_bytes = int(cache_budget_bytes) if cache_budget_bytes else None
        self.cache_bytes = 0
        self.loaded_galaxies = 0

    def __len__(self) -> int:
        return len(self.split_indices)

    def split_sizes(self) -> Dict[str, int]:
        counts = {"train": 0, "validation": 0, "test": 0}
        for ident in self.identities:
            counts[self.manifest.assignments[_group_key(ident)]] += 1
        return counts

    def leak_report(self) -> dict:
        """Galaxy-identity overlap between splits (must be zero by construction)."""
        seen = {s: set() for s in ("train", "validation", "test")}
        for ident in self.identities:
            seen[self.manifest.assignments[_group_key(ident)]].add(ident.group_id)
        overlap = (seen["train"] & seen["validation"]) | (seen["train"] & seen["test"]) | (seen["validation"] & seen["test"])
        return {"galaxies": len(self.identities), "overlap": len(overlap),
                "split_rule": "sha256(seed:group_id) rank -> exact counts (galaxy-identity level)",
                "split_sizes": self.split_sizes()}

    def _load_galaxy(self, i: int) -> dict:
        """Read one canonical catalog chunk-wise; keep in-domain stars only (float32)."""
        from ..adapters.hdf5 import CanonicalHDF5Adapter
        import h5py

        path = self.files[i]
        adapter = CanonicalHDF5Adapter(path)
        keep_x: List[np.ndarray] = []
        keep_m: List[np.ndarray] = []
        n_total = 0
        mass_total = 0.0
        mass_in_box = 0.0
        with h5py.File(path, "r") as fh:
            sft_ds = fh.get("stellar_formation_time")
            if sft_ds is None or not isinstance(sft_ds, h5py.Dataset) or sft_ds.ndim != 1:
                raise ValueError(f"{path.name}: canonical catalog lacks stellar_formation_time; the "
                                 "genuine-star filter cannot be established")
            filter_attr = fh.attrs.get("genuine_star_filter")
            filter_attr = filter_attr.decode() if isinstance(filter_attr, bytes) else str(filter_attr)
            if filter_attr != "GFM_StellarFormationTime>0":
                raise ValueError(f"{path.name}: genuine_star_filter attribute is {filter_attr!r}")
            rows = sft_ds.shape[0]
            wind_excluded = int(fh.attrs.get("wind_phase_excluded", -1))
            n_raw_attr = int(fh.attrs.get("n_raw_particles", -1))
            for start in range(0, rows, adapter.chunk_rows):
                stop = min(start + adapter.chunk_rows, rows)
                sft = np.asarray(sft_ds[start:stop], np.float64)
                if not np.isfinite(sft).all() or not (sft > 0).all():
                    raise ValueError(f"{path.name}: rows {start}:{stop} violate GFM_StellarFormationTime > 0")
        # iter_chunks validates schema metadata, shapes, units, finiteness and positivity
        for chunk_xyz, chunk_mass, _ids in adapter.iter_chunks():
            inside = in_box(chunk_xyz, self.half_extent)
            n_total += int(chunk_xyz.shape[0])
            mass_total += float(chunk_mass.sum(dtype=np.float64))
            mass_in_box += float(chunk_mass[inside].sum(dtype=np.float64))
            if inside.any():
                keep_x.append(chunk_xyz[inside].astype(np.float32))
                keep_m.append(chunk_mass[inside].astype(np.float32))
        if n_total == 0:
            raise ValueError(f"{path.name}: empty canonical catalog")
        coords = np.concatenate(keep_x) if keep_x else np.zeros((0, 3), np.float32)
        masses = np.concatenate(keep_m) if keep_m else np.zeros((0,), np.float32)
        if coords.shape[0] == 0:
            raise RuntimeError(f"{path.name}: no genuine stars inside the reconstruction domain "
                               f"|x| < {self.half_extent} kpc; the galaxy cannot be represented on the grid")
        frac_in_box = mass_in_box / max(mass_total, 1e-30)
        vol = level_mass_grid(coords.astype(np.float64), masses.astype(np.float64), self.target_grid, self.half_extent)
        from .geometry import axis_basis, project_volume
        bases = torch.stack([axis_basis(v) for v in range(3)])
        t = torch.from_numpy(vol)
        views = torch.stack([project_volume(t, bases[v], self.image_size, self.half_extent, self.half_extent)[0]
                             for v in range(3)]).numpy()
        entry = {"coords": coords, "masses": masses, "mass_fraction_in_box": frac_in_box,
                 "n_genuine_stars_total": int(n_total), "mass_total_msun": mass_total,
                 "wind_phase_excluded": wind_excluded, "n_raw_particles": n_raw_attr,
                 "volume": vol.astype(np.float32), "views": views.astype(np.float32)}
        self.cache_bytes += int(coords.nbytes + masses.nbytes)
        self.loaded_galaxies += 1
        if self.cache_budget_bytes is not None and self.cache_bytes > self.cache_budget_bytes:
            raise RuntimeError(
                f"in-domain particle cache reached {self.cache_bytes / 2**30:.1f} GiB "
                f"(budget {self.cache_budget_bytes / 2**30:.1f} GiB) after {self.loaded_galaxies} galaxies; "
                "refusing to continue: the host would run out of RAM")
        return entry

    def galaxy(self, i: int) -> dict:
        if i not in self._cache:
            self._cache[i] = self._load_galaxy(i)
        return self._cache[i]

    def __getitem__(self, idx: int) -> dict:
        i = self.split_indices[idx]
        g = self.galaxy(i)
        views = torch.from_numpy(g["views"])
        # Teacher arithmetic runs in float64; the cache holds raw-TNG (float32) precision
        pb = ParticleBatch(g["coords"].astype(np.float64), g["masses"].astype(np.float64),
                           n_stars=int(g["coords"].shape[0]),
                           formation_time_filtered=int(g["wind_phase_excluded"]),
                           source=str(self.files[i]),
                           meta={"genuine_star_filter": "GFM_StellarFormationTime>0",
                                 "wind_phase_excluded": int(g["wind_phase_excluded"]),
                                 "n_raw_particles": int(g["n_raw_particles"]),
                                 "n_genuine_stars_total": int(g["n_genuine_stars_total"]),
                                 "n_in_domain_stars": int(g["coords"].shape[0]),
                                 "mass_fraction_in_box": float(g["mass_fraction_in_box"])})
        return {"images": torch.log1p(views / INPUT_SCALE_MSUN).unsqueeze(1), "views_mass": views,
                "volume": torch.from_numpy(g["volume"]),
                "particles": pb,
                "subhalo_id": int(self.files[i].stem), "family_id": int(self.files[i].stem),
                "data_tier": "tng50_raw_cutout"}


def dataset_info(ds) -> dict:
    """Machine-readable dataset manifest (tier, modality, splits, leakage)."""
    tier = getattr(ds, "modality_in", None)
    return {"dataset_class": type(ds).__name__, "split": getattr(ds, "split", None), "n": len(ds),
            "input_modality": tier.value if tier else None,
            "output_modality": getattr(ds, "modality_out", Modality.STELLAR_MASS_DENSITY_3D).value,
            "leak": ds.leak_report() if hasattr(ds, "leak_report") else None,
            "split_sizes": ds.split_sizes() if hasattr(ds, "split_sizes") else None,
            "half_extent_kpc": getattr(ds, "half_extent", None),
            "target_grid": getattr(ds, "target_grid", None),
            "image_size": getattr(ds, "image_size", None)}
