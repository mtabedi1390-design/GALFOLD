"""DR2 ingestion: SKIRT atlas images in, TNG50 PartType4 stellar mass out.

What the products actually are
------------------------------
Measured on real archives (subhaloes 184931, 220595, 229933): each atlas holds
294 FITS members named ``TNG<id>_<VIEW>_<BAND>[_nodust].fits``, each 800x800
with ``BUNIT = MJy/sr``. They are **SKIRT broadband intensity maps**. They are
not mass surface densities, and nothing in this module treats them as such:
images enter the network as intensity (log-scaled, self-normalised), and mass
enters only from the TNG50 PartType4 particles, in the 1e10 Msun/h code unit.

The camera assumption, stated plainly
------------------------------------
The FITS headers carry no WCS and no camera matrix, so the projection operator
between the simulation frame and the rendered frame is not published with the
data. This module therefore reconstructs a physically motivated frame from the
particles themselves: the face-on axis is the total stellar angular momentum
direction computed from PartType4 masses, coordinates and **velocities** (which
is why the cutout requests them), and the edge-on axis is perpendicular to it
within the plane of the disc. Projection consistency is consequently reported
as a correlation against observed intensity, never as a calibrated residual,
and the assumption is recorded in every result file.
"""

from __future__ import annotations

import io
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

VIEW_TOKENS = ("FO", "EO")

# Fixed band order. Channel k of every image tensor is always CANONICAL_BANDS[k],
# for every galaxy and every view, so a network channel means one physical band.
# A band absent for a galaxy is zero-filled and flagged in the band mask; bands
# are never averaged together into a grayscale image.
CANONICAL_BANDS = ("SDSS_u", "SDSS_g", "SDSS_r", "SDSS_i", "SDSS_z", "WISE_W1")


@dataclass(frozen=True)
class AtlasMember:
    name: str
    view: str
    band: str
    nodust: bool


def index_members(names: Iterable[str]) -> List[AtlasMember]:
    """Classify FITS member names into ``(view, band, nodust)``."""
    members: List[AtlasMember] = []
    for name in names:
        base = Path(name).name
        if not base.lower().endswith((".fits", ".fit")):
            continue
        stem = base.rsplit(".", 1)[0]
        nodust = stem.endswith("_nodust")
        if nodust:
            stem = stem[: -len("_nodust")]
        parts = stem.split("_")
        view = next((p for p in parts if p in VIEW_TOKENS), None)
        if view is None:
            continue
        index = parts.index(view)
        band = "_".join(parts[index + 1 :]) or "unknown"
        members.append(AtlasMember(name=name, view=view, band=band, nodust=nodust))
    return members


def is_broadband_intensity_band(band: str) -> bool:
    """True only for named DR2 broadband instruments, never physical map layers."""
    prefixes = (
        "GALEX_", "PACS_", "SCUBA2_", "SDSS_", "SPIRE_",
        "UKIDSS_", "WISE_", "2MASS_", "VISTA_",
    )
    return band.startswith(prefixes)


def select_members(
    members: Sequence[AtlasMember],
    views: Sequence[str] = VIEW_TOKENS,
    max_bands: int = 6,
    drop_nodust: bool = True,
) -> Dict[str, List[AtlasMember]]:
    """Select broadband *intensity* bands only, capped per view.

    Physical atlas layers (stellarmass, gasmass, SFR, metallicity, etc.) are
    intentionally excluded. Their units and meanings are different from the
    MJy/sr imaging inputs and they must never enter this image stack by rank.
    """
    if max_bands <= 0:
        raise ValueError("max_bands must be positive")
    chosen: Dict[str, List[AtlasMember]] = {}
    pool = [
        m for m in members
        if (not m.nodust or not drop_nodust) and is_broadband_intensity_band(m.band)
    ]
    # Prefer optical/NIR bands, which trace stellar mass most directly.
    preference = ("SDSS_", "WISE_", "2MASS_", "VISTA_", "UKIDSS_", "PACS_", "SPIRE_", "GALEX_", "SCUBA2_")

    def rank(member: AtlasMember) -> Tuple[int, str]:
        for position, token in enumerate(preference):
            if member.band.startswith(token):
                return (position, member.band)
        return (len(preference), member.band)

    for view in views:
        bands: Dict[str, AtlasMember] = {}
        for member in sorted(pool, key=rank):
            if member.view != view:
                continue
            bands.setdefault(member.band, member)
            if len(bands) >= max_bands:
                break
        if bands:
            chosen[view] = list(bands.values())
    return chosen


def read_fits_member(tar: tarfile.TarFile, name: str) -> np.ndarray:
    """Read a 2D broadband intensity image and enforce its physical BUNIT."""
    from astropy.io import fits

    handle = tar.extractfile(name)
    if handle is None:
        raise ValueError(f"cannot extract {name}")
    with fits.open(io.BytesIO(handle.read()), memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float64)
        bunit = str(hdul[0].header.get("BUNIT") or "").strip()
    normalized_bunit = "".join(bunit.lower().split())
    if normalized_bunit != "mjy/sr":
        raise ValueError(
            f"{name} has BUNIT={bunit!r}; expected SKIRT intensity in MJy/sr"
        )
    if data.ndim != 2:
        raise ValueError(f"{name} is not a 2D image (shape {data.shape})")
    return data


def downsample(image: np.ndarray, size: int) -> np.ndarray:
    """Block-average an image to ``size x size`` (crop then mean, mass preserving)."""
    if image.ndim != 2:
        raise ValueError("downsample expects a 2D image")
    h, w = image.shape
    if h < size or w < size:
        raise ValueError(f"cannot downsample {image.shape} to {size}x{size}")
    bh, bw = h // size, w // size
    cropped = image[: bh * size, : bw * size]
    return cropped.reshape(size, bh, size, bw).mean(axis=(1, 3))


def normalise_intensity(image: np.ndarray) -> np.ndarray:
    """Log-scale and self-normalise so only morphology and contrast survive.

    Self-normalisation is per image and therefore carries no information about
    the target mass, which is what keeps the mass prediction honest.
    """
    positive = np.clip(image, 0.0, None)
    peak_raw = float(positive.max())
    if not math.isfinite(peak_raw) or peak_raw <= 0:
        return np.zeros_like(positive)
    # Divide by the peak *before* log-compressing. Logging first would make the
    # result depend on the absolute intensity scale, i.e. on distance and
    # luminosity rather than on morphology.
    scaled = np.log1p(positive / peak_raw)
    peak = float(scaled.max())
    if not math.isfinite(peak) or peak <= 0:
        return np.zeros_like(scaled)
    out = scaled / peak
    out -= out.mean()
    std = float(out.std())
    return out / std if std > 0 else out


def read_parttype4(path: Path) -> Dict[str, np.ndarray]:
    """PartType4 masses, coordinates, velocities and formation times."""
    import h5py

    with h5py.File(path, "r") as handle:
        group = handle["PartType4"]
        masses = np.asarray(group["Masses"][:], dtype=np.float64)
        coords = np.asarray(group["Coordinates"][:], dtype=np.float64)
        out = {"mass": masses, "coord": coords}
        for key, field in (("velocity", "Velocities"), ("formation", "GFM_StellarFormationTime")):
            if field in group:
                out[key] = np.asarray(group[field][:], dtype=np.float64)
    if masses.size == 0 or masses.sum() <= 0:
        raise ValueError(f"{path} contains no positive stellar mass")
    return out


def mass_centroid(coords: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return (masses[:, None] * coords).sum(axis=0) / masses.sum()


def mass_radius(coords: np.ndarray, masses: np.ndarray, centre: np.ndarray, fraction: float = 0.9) -> float:
    """Radius enclosing ``fraction`` of the stellar mass (3D, code units)."""
    radii = np.linalg.norm(coords - centre, axis=1)
    order = np.argsort(radii)
    cumulative = np.cumsum(masses[order])
    target = fraction * masses.sum()
    index = int(np.searchsorted(cumulative, target))
    index = min(index, radii.size - 1)
    return float(radii[order][index])


def angular_momentum_frame(
    coords: np.ndarray, velocities: np.ndarray, masses: np.ndarray
) -> np.ndarray:
    """Right-handed ``(e1, e2, e3)`` frame: ``e1`` is the angular-momentum axis.

    Returned as rows, i.e. world -> frame. ``e1`` is the direction the face-on
    camera looks along; ``e2`` is the major axis of the disc in the plane; ``e3``
    completes the right-handed set and is the edge-on viewing direction.
    """
    centre = mass_centroid(coords, masses)
    relative = coords - centre
    momentum = (masses[:, None] * np.cross(relative, velocities)).sum(axis=0)
    norm = np.linalg.norm(momentum)
    if not np.isfinite(norm) or norm <= 0:
        return np.eye(3)
    e1 = momentum / norm

    # In-plane major axis: principal axis of the projected inertia tensor.
    projected = relative - np.outer(relative @ e1, e1)
    inertia = (masses[:, None, None] * np.einsum("ni,nj->nij", projected, projected)).sum(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(inertia)
    major = eigenvectors[:, int(np.argmax(eigenvalues))]
    major = major - (major @ e1) * e1
    major_norm = np.linalg.norm(major)
    e2 = major / major_norm if major_norm > 0 else _perpendicular(e1)
    e3 = np.cross(e1, e2)
    e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3])


def _perpendicular(axis: np.ndarray) -> np.ndarray:
    candidate = np.array([1.0, 0.0, 0.0])
    if abs(axis @ candidate) > 0.9:
        candidate = np.array([0.0, 1.0, 0.0])
    vector = candidate - (candidate @ axis) * axis
    return vector / np.linalg.norm(vector)


def voxelise_mass(
    coords: np.ndarray,
    masses: np.ndarray,
    centre: np.ndarray,
    side: float,
    n_vox: int,
) -> np.ndarray:
    """Mass per voxel on an ``n_vox^3`` grid indexed ``[z, y, x]``.

    The grid matches ``galfold.gcbpu.voxel_centres``: flatten order ``(z, y, x)``
    with components ``(x, y, z)``. Mass is conserved exactly apart from the
    particles falling outside the box, which are reported by the returned count.
    """
    if side <= 0 or n_vox <= 0:
        raise ValueError("side and n_vox must be positive")
    cell = side / n_vox
    relative = (coords - centre + 0.5 * side) / cell
    index = np.floor(relative).astype(np.int64)
    inside = np.all((index >= 0) & (index < n_vox), axis=1)
    volume = np.zeros((n_vox, n_vox, n_vox), dtype=np.float64)
    if inside.any():
        idx = index[inside]
        np.add.at(volume, (idx[:, 2], idx[:, 1], idx[:, 0]), masses[inside])
    return volume


def rotation_for_view(frame: np.ndarray, view: str) -> np.ndarray:
    """World->camera rotation for a named view of the reconstructed frame.

    ``FO`` looks along ``e1`` (the angular-momentum axis); ``EO`` looks along
    ``e3``, the in-plane axis perpendicular to it. The third row is the optical
    axis, which is the axis the projection integrates along.
    """
    e1, e2, e3 = frame
    if view == "FO":
        rows = [e2, e3, e1]
    elif view == "EO":
        rows = [e2, e1, e3]
    else:
        raise KeyError(view)
    rotation = np.stack([np.asarray(row, dtype=float) for row in rows])
    rotation = rotation / np.linalg.norm(rotation, axis=1, keepdims=True)
    # The frame is orthonormal by construction, and the declared optical axis is
    # the last row. If the parity works out negative, negate an *in-plane* row:
    # an SVD-based repair silently flips the optical axis instead, which would
    # hand the projection a mirrored depth orientation.
    if np.linalg.det(rotation) < 0:
        rotation[0] *= -1.0
    return rotation


def member_lookup(members: Sequence[AtlasMember], drop_nodust: bool = True) -> Dict[Tuple[str, str], str]:
    """``(view, band) -> member name`` for the dust-included (default) images."""
    lookup: Dict[Tuple[str, str], str] = {}
    for member in members:
        if drop_nodust and member.nodust:
            continue
        lookup.setdefault((member.view, member.band), member.name)
    return lookup


def band_stack(
    tar: tarfile.TarFile,
    lookup: Dict[Tuple[str, str], str],
    view: str,
    bands: Sequence[str],
    image_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed-order band stack plus its presence mask for one view.

    Returns ``images (C, S, S)`` and ``mask (C,)``. Channels follow ``bands``
    exactly; a missing band stays zero with mask 0, so absence is explicit
    rather than blended into an average.
    """
    images = np.zeros((len(bands), image_size, image_size), dtype=np.float32)
    mask = np.zeros((len(bands),), dtype=np.float32)
    for index, band in enumerate(bands):
        name = lookup.get((view, band))
        if name is None:
            continue
        image = read_fits_member(tar, name)
        images[index] = normalise_intensity(downsample(image, image_size)).astype(np.float32)
        mask[index] = 1.0
    return images, mask


def build_example(
    atlas_path: Path,
    cutout_path: Path,
    image_size: int = 32,
    n_vox: int = 32,
    bands: Sequence[str] = CANONICAL_BANDS,
    views: Sequence[str] = VIEW_TOKENS,
    box_radius_factor: float = 5.0,
) -> Dict[str, object]:
    """Assemble one training example from a verified pair of products.

    Images are SKIRT intensity in MJy/sr, log-scaled and self-normalised per
    band; the mass target comes only from PartType4. The two are never mixed.
    """
    particles = read_parttype4(cutout_path)
    coords, masses = particles["coord"], particles["mass"]
    centre = mass_centroid(coords, masses)
    r90 = mass_radius(coords, masses, centre, 0.9)
    side = box_radius_factor * r90
    volume = voxelise_mass(coords, masses, centre, side, n_vox)

    if "velocity" in particles:
        frame = angular_momentum_frame(coords, particles["velocity"], masses)
    else:
        frame = np.eye(3)

    images: Dict[str, np.ndarray] = {}
    masks: Dict[str, np.ndarray] = {}
    with tarfile.open(atlas_path, "r:gz") as tar:
        names = [m.name for m in tar.getmembers() if m.isfile()]
        lookup = member_lookup(index_members(names))
        for view in views:
            stack, mask = band_stack(tar, lookup, view, bands, image_size)
            if mask.sum() == 0:
                continue
            images[view] = stack
            masks[view] = mask

    if not images:
        raise ValueError(f"{atlas_path.name} has no member for any requested band/view")

    used_views = list(images)
    total_mass = float(masses.sum())
    return {
        "images": np.stack([images[v] for v in used_views]),      # (V, C, S, S)
        "band_mask": np.stack([masks[v] for v in used_views]),    # (V, C)
        "views": used_views,
        "bands": list(bands),
        "frame": frame,
        "rotation": {v: rotation_for_view(frame, v) for v in used_views},
        "volume": volume,
        "total_mass": total_mass,
        "box_side": float(side),
        "r90": r90,
        "n_particles": int(masses.size),
        "mass_in_box_fraction": float(volume.sum() / total_mass),
        "centre": centre,
    }
