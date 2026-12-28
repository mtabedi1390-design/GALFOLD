from .dataset import GalaxyDataset

__all__ = ["GalaxyDataset"]

# NOTE: the original ``galfold_next/tng/acquire.py`` (TNG API download
# helpers referenced by scripts/dr2_crosscheck.py) was also lost between
# sandbox recycles. It is not required for inference on the retained npz
# volumes; no new downloads were needed (19/96 test galaxies remain on
# disk, see dataset.py docstring).
