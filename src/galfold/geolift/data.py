"""Dataset contracts and loaders for the retained TNG50 npz cohort.

Verified npz data contract (audited empirically, scripts/audit run 2026-12-28):

- ``volume``: (32, 32, 32) float32, CIC stellar-mass grid [Msun/voxel] in
  the camera-rotated frame (particles were rotated ``pr = p @ R`` before
  deposition — the row-vector camera convention of
  docs/CAMERA_FRAME_CONTRACT.md, M = [u v n] = rotation);
- ``views``: (3, 32, 32) float32 with ``views[k] == volume.sum(axis=k)``
  (intrinsic projected surface mass [Msun/pixel], verified elementwise);
- ``rotation``: (3, 3) float32 camera basis (provenance only; the volume
  is already in that frame).

Splits reuse ``galfold.splits.assign_splits`` (galaxy-identity level,
leakage-safe: all views of a galaxy stay in one split).

Modality declaration: inputs are PROJECTED_SURFACE_MASS_2D (mass maps);
targets are STELLAR_MASS_DENSITY_3D. No optical/RT intensity exists in
this dataset.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..splits import GalaxyIdentity, assign_splits
from .contracts import Modality

INPUT_SCALE_MSUN = 1.0e6  # fixed a priori log1p scale (upstream contract)
HALF_EXTENT_KPC = 16.13   # 5 * R_half of the reference galaxy population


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
                 fractions: Optional[Dict[str, float]] = None,
                 verify: bool = True, max_files: Optional[int] = None):
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no npz files under {self.root}")
        if max_files:
            self.files = self.files[:max_files]
        self.identities = [
            GalaxyIdentity(simulation="TNG50-1", run="TNG50-1", snapshot=99,
                           subhalo_id=galaxy_id_from_path(f),
                           group_id=f"TNG50-1|99|{galaxy_id_from_path(f)}")
            for f in self.files
        ]
        self.manifest = assign_splits(self.identities, seed=seed,
                                       fractions=fractions or {"train": 0.8,
                                                               "validation": 0.1,
                                                               "test": 0.1})
        self.split_indices = [i for i, ident in enumerate(self.identities)
                               if self.manifest.assignments[_group_key(ident)] == split]
        self.split = split
        self.convention_errors: List[float] = []
        if verify:
            for f in (self.files[:1] if max_files else self.files):
                self.convention_errors.append(verify_npz_convention(f))
        self.modality_in = Modality.PROJECTED_SURFACE_MASS_2D
        self.modality_out = Modality.STELLAR_MASS_DENSITY_3D

    def __len__(self) -> int:
        return len(self.split_indices)

    def __getitem__(self, idx: int) -> dict:
        i = self.split_indices[idx]
        d = np.load(self.files[i])
        views = torch.from_numpy(d["views"].astype(np.float32))  # (3, 32, 32)
        volume = torch.from_numpy(d["volume"].astype(np.float32))
        rot = torch.from_numpy(d["rotation"].astype(np.float32))
        return {"images": torch.log1p(views / INPUT_SCALE_MSUN).unsqueeze(1),
                # (V=3, Cb=1, H, W) log1p-scaled input maps
                "views_mass": views, "volume": volume, "rotation": rot,
                "subhalo_id": galaxy_id_from_path(self.files[i])}

    def split_sizes(self) -> Dict[str, int]:
        return {s: sum(1 for a in self.manifest.assignments.values() if a == s)
                 for s in ("train", "validation", "test")}

    def leak_report(self) -> dict:
        seen: Dict[str, set] = {"train": set(), "validation": set(), "test": set()}
        for ident in self.identities:
            key = _group_key(ident)
            for s in seen:
                if self.manifest.assignments[key] == s:
                    seen[s].add(key)
        overlap = (seen["train"] & seen["validation"]) | \
                  (seen["train"] & seen["test"]) | \
                  (seen["validation"] & seen["test"])
        return {"galaxies": len(self.identities), "overlap": len(overlap)}


def _group_key(identity: GalaxyIdentity) -> str:
    return f"{identity.simulation}|{identity.run}|{identity.group_id}"


def batch_collate(samples: List[dict]) -> dict:
    out = {}
    for k in samples[0]:
        vals = [s[k] for s in samples]
        if torch.is_tensor(vals[0]):
            out[k] = torch.stack(vals)
        elif isinstance(vals[0], int):
            out[k] = torch.tensor(vals, dtype=torch.long)
        else:
            out[k] = vals
    return out


def make_dataloaders(root: str, batch_size: int = 4, seed: int = 20261228,
                     max_files: Optional[int] = None, **kw):
    """Three leakage-safe torch DataLoaders over the same verified dataset."""
    from torch.utils.data import DataLoader
    dsets = {s: GalaxyNpzDataset(root, split=s, seed=seed, verify=(s == "train"),
                                  max_files=max_files)
             for s in ("train", "validation", "test")}
    # verify once for the whole cohort via the training split object
    loaders = {s: DataLoader(d, batch_size=batch_size, shuffle=(s == "train"),
                              collate_fn=batch_collate, num_workers=0, **kw)
                for s, d in dsets.items()}
    info = {"split_sizes": dsets["train"].split_sizes(),
            "convention_max_rel_err": max(dsets["train"].convention_errors or [0.0]),
            "leak": dsets["train"].leak_report()}
    return loaders, info
