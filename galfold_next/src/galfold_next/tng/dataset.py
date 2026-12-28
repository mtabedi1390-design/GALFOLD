"""GalaxyDataset for the retained TNG50 processed volumes (GALFOLD-NEXT).

RECONSTRUCTION NOTE (2026-12-24)
-------------------------------
The original ``galfold_next/tng/dataset.py`` was lost between sandbox
recycles. This rebuild follows the API used by the surviving modules
(``training.build_tensors``, ``scripts/evaluate.py``,
``scripts/inference_example.py``):

- ``GalaxyDataset(processed_dir, acquisition_jsonl)``
- attributes: ``galaxy_ids``, ``views`` (n,3,32,32) Msun/pixel,
  ``frac`` (n,32768) normalised target volume, ``target_summary``
  (n,8) coarse 2^3 block sums (upstream convention), ``log_mass``
  (n,) natural-log grid mass, plus catalogue metadata (``mstar``,
  ``r_half``, ``sfr``) and per-galaxy physical grid extents.
- methods: ``feature_views()`` = log1p(views / 1e6) (fixed a priori
  input scale, upstream ``input_features`` contract),
  ``split_indices(split)`` from dataset_manifest.json,
  ``identity_hash()``.

DATA STATE (honest disclosure): the acquisition manifest records 636
galaxies (445/95/96 split); after prior-session disk cleanup only 109
processed npz files remain (78 train / 12 validation / 19 test). This
class loads exactly what is on disk and reports missing ids via
``missing_ids``. All inference/evaluation in the cinematic sessions used
only the retained held-out TEST members; no metric is extrapolated to
the full split.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

INPUT_SCALE_MSUN = 1.0e6   # fixed a priori i0 for log1p input features


def _block_summary(frac: np.ndarray, n: int = 2) -> np.ndarray:
    """Coarse block sums of the normalised target volume (upstream exact)."""
    if frac.ndim == 1:
        frac = frac[None, :]
    D = int(round(frac.shape[1] ** (1.0 / 3.0)))
    vol = frac.reshape(-1, D, D, D)
    blocks = vol.reshape(-1, n, D // n, n, D // n, n, D // n)
    return blocks.sum(axis=(2, 4, 6)).reshape(frac.shape[0], n ** 3)


def block_summary(frac: np.ndarray, n: int = 2) -> np.ndarray:
    """Coarse block sums of ONE normalised target volume.

    Public wrapper of ``_block_summary`` for a single volume given as
    (D, D, D) or (D**3,); returns the ``n**3`` block sums (summing to
    ~1 for a normalised volume). Restored during repository integration
    (lost between sandbox recycles together with ``make_splits``).
    """
    a = np.asarray(frac, dtype=np.float64)
    if a.ndim == 3:
        a = a.reshape(-1)
    return _block_summary(a, n=n)[0]


def make_splits(ids, seed: int) -> Dict[str, List[int]]:
    """Deterministic galaxy-identity splits (70/15/15), disjoint by design.

    No galaxy — and therefore no view or projection of it — crosses
    splits; the same (ids, seed) pair always yields the same partition.
    Used at acquisition time to build ``dataset_manifest.json``.
    Restored during repository integration.
    """
    ids = list(ids)
    perm = list(np.random.default_rng(seed).permutation(len(ids)))
    shuffled = [ids[i] for i in perm]
    n_train = round(len(ids) * 0.70)
    n_val = round(len(ids) * 0.15)
    return {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


class GalaxyDataset:
    def __init__(self, processed_dir: Path, acquisition_jsonl: Path
                 ) -> None:
        processed_dir = Path(processed_dir)
        acquisition_jsonl = Path(acquisition_jsonl)

        manifest_path = acquisition_jsonl.parent / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.splits: Dict[str, List[int]] = {
            k: list(v) for k, v in manifest["splits"].items()
        }

        ids: List[int] = []
        volumes: List[np.ndarray] = []
        views_l: List[np.ndarray] = []
        rotations: List[np.ndarray] = []
        mstar, r_half, sfr = [], [], []
        half_ext, voxel_kpc = [], []
        self.missing_ids: List[int] = []

        with open(acquisition_jsonl) as fh:
            records = [json.loads(l) for l in fh if l.strip()]
        rec_by_id = {r["subhalo_id"]: r for r in records}

        manifest_ids = [i for sp in ("train", "validation", "test")
                        for i in self.splits[sp]]
        for sid in sorted(manifest_ids):
            rec = rec_by_id.get(sid)
            if rec is None or rec.get("status") != "ok":
                self.missing_ids.append(sid)
                continue
            npz = processed_dir / f"gal_{sid:06d}.npz"
            if not npz.exists():
                self.missing_ids.append(sid)
                continue
            d = np.load(npz)
            ids.append(sid)
            volumes.append(np.asarray(d["volume"], dtype=np.float64))
            views_l.append(np.asarray(d["views"], dtype=np.float64))
            rotations.append(np.asarray(d["rotation"], dtype=np.float64))
            mstar.append(float(rec.get("mstar_msun", np.nan)))
            r_half.append(float(rec.get("r_half_kpc", np.nan)))
            sfr.append(float(rec.get("sfr_msun_yr", np.nan)))
            half_ext.append(float(rec.get("half_extent_kpc", np.nan)))
            voxel_kpc.append(float(rec.get("voxel_kpc", np.nan)))

        self.galaxy_ids = ids
        self.n_galaxies = len(ids)
        self.volumes = np.stack(volumes).astype(np.float32) if ids else None
        self.views = np.stack(views_l).astype(np.float32) if ids else None
        self.rotation = np.stack(rotations).astype(np.float32) if ids else None
        self.mstar = np.asarray(mstar, dtype=np.float64)
        self.r_half = np.asarray(r_half, dtype=np.float64)
        self.sfr = np.asarray(sfr, dtype=np.float64)
        self.half_extent_kpc = np.asarray(half_ext, dtype=np.float64)
        self.voxel_kpc = np.asarray(voxel_kpc, dtype=np.float64)

        vol64 = np.stack(volumes) if volumes else np.zeros(0)
        tot = vol64.reshape(len(ids), -1).sum(axis=1)
        frac = vol64.reshape(len(ids), -1) / tot[:, None]
        self.frac = frac.astype(np.float32)
        self.log_mass = np.log(tot).astype(np.float32)
        self.target_summary = _block_summary(
            self.frac.astype(np.float64), n=2).astype(np.float32)
        self._features = np.log1p(
            np.maximum(self.views, 0.0) / INPUT_SCALE_MSUN
        ).astype(np.float32) if self.views is not None else None

    # -- accessors -----------------------------------------------------------
    def feature_views(self) -> np.ndarray:
        return self._features

    def split_indices(self, split: str) -> np.ndarray:
        if split not in self.splits:
            raise KeyError(f"unknown split {split!r}")
        want = set(self.splits[split])
        return np.asarray([i for i, gid in enumerate(self.galaxy_ids)
                            if gid in want], dtype=np.int64)

    def identity_hash(self) -> str:
        """Dataset identity digest (reconstructed formula).

        The original formula was lost with the source; this digest covers
        the loaded galaxy ids and grid size. It will NOT equal the hash
        recorded in checkpoints trained on the full 636-galaxy set; the
        cinematic pipeline reports both values and never asserts equality.
        """
        payload = ";".join([str(len(self.galaxy_ids)),
                            ",".join(map(str, self.galaxy_ids)),
                            "32"]).encode()
        return hashlib.sha256(payload).hexdigest()[:16]

    def split_report(self) -> Dict[str, dict]:
        out = {}
        for sp in ("train", "validation", "test"):
            idx = self.split_indices(sp)
            out[sp] = {"manifest": len(self.splits[sp]),
                       "on_disk": int(len(idx))}
        out["missing_total"] = len(self.missing_ids)
        return out
