"""R2 optical ingestion: O1-O4 dust-attenuated SDSS bands with train-only photometry.

Why this module exists separately from :mod:`galfold.dr2`:

* The GCBP-U / R1 baselines use ``FO``/``EO`` and normalise each image on its own
  (``log`` then self-normalise). That throws away photometric scale: a faint and
  a bright galaxy land on the same display range. R2 must keep the scale, so the
  statistics used for normalisation come from the *training* galaxies only and
  are applied unchanged to validation and test.
* R2's primary observations are the four independent orientations ``O1``-``O4``.
  ``O5`` is the antipodal control for ``O4``; ``FO``/``EO`` are angular-momentum
  frames from the previous experiment and must never enter the R2 input stack.

Nothing here falls back silently: if the optical views are absent the caller gets
an exception naming what was found, not a grayscale or FO/EO substitute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from galfold.dr2 import AtlasMember, downsample, is_broadband_intensity_band

# Primary R2 observations. O5 is the antipodal control for O4, not a fifth view.
R2_VIEWS: Tuple[str, ...] = ("O1", "O2", "O3", "O4")
R2_CONTROL_VIEW = "O5"
LEGACY_VIEWS: Tuple[str, ...] = ("FO", "EO")
# Fixed channel order: channel k is always R2_BANDS[k], for every galaxy and view.
R2_BANDS: Tuple[str, ...] = ("SDSS_u", "SDSS_g", "SDSS_r", "SDSS_i", "SDSS_z")
EXPECTED_BUNIT = "mjy/sr"


class OpticalViewUnavailable(RuntimeError):
    """Raised when the O1-O4 views cannot be assembled. Never substituted."""


class OpticalImageRejected(ValueError):
    """Raised when a FITS member fails its identity/units/shape/finiteness audit."""


# --------------------------------------------------------------------------- #
# member selection
# --------------------------------------------------------------------------- #
def index_optical_members(names: Iterable[str]) -> List[AtlasMember]:
    """Classify atlas member names into ``(view, band, nodust)``.

    Accepts every orientation token so the caller can *see* that FO/EO exist and
    still refuse to use them, rather than pretending they were never there.
    """
    tokens = set(R2_VIEWS) | {R2_CONTROL_VIEW} | set(LEGACY_VIEWS)
    members: List[AtlasMember] = []
    for name in names:
        base = Path(str(name)).name
        if not base.lower().endswith((".fits", ".fit")):
            continue
        stem = base.rsplit(".", 1)[0]
        nodust = stem.endswith("_nodust")
        if nodust:
            stem = stem[: -len("_nodust")]
        parts = stem.split("_")
        view = next((part for part in parts if part in tokens), None)
        if view is None:
            continue
        index = parts.index(view)
        band = "_".join(parts[index + 1:]) or "unknown"
        members.append(AtlasMember(name=str(name), view=view, band=band, nodust=nodust))
    return members


def select_optical_members(
    members: Sequence[AtlasMember],
    views: Sequence[str] = R2_VIEWS,
    bands: Sequence[str] = R2_BANDS,
    drop_nodust: bool = True,
) -> Tuple[Dict[str, Dict[str, AtlasMember]], Dict[str, List[str]]]:
    """Pick the dust-attenuated optical members, per view and per band.

    Returns ``(chosen, missing)`` where ``missing[view]`` lists the bands that are
    absent for that view. Missing bands are legal and must be flagged downstream;
    a missing *view* is not, and raises.
    """
    pool = [
        member for member in members
        if (not member.nodust or not drop_nodust) and is_broadband_intensity_band(member.band)
    ]
    chosen: Dict[str, Dict[str, AtlasMember]] = {}
    missing: Dict[str, List[str]] = {}
    for view in views:
        per_band: Dict[str, AtlasMember] = {}
        for member in pool:
            if member.view != view or member.band not in bands:
                continue
            per_band.setdefault(member.band, member)
        absent = [band for band in bands if band not in per_band]
        if len(absent) == len(bands):
            present = sorted({member.view for member in members})
            raise OpticalViewUnavailable(
                f"optical view {view} has none of the R2 bands {list(bands)}; "
                f"views present in the atlas: {present}. "
                "Refusing to substitute FO/EO, WISE-only or a grayscale stack."
            )
        chosen[view] = per_band
        missing[view] = absent
    return chosen, missing


# --------------------------------------------------------------------------- #
# per-member audit
# --------------------------------------------------------------------------- #
def verify_image(
    name: str,
    image: np.ndarray,
    bunit: Optional[str],
    expected_bunit: str = EXPECTED_BUNIT,
    expected_shape: Optional[Tuple[int, int]] = None,
    require_finite: bool = True,
) -> Dict[str, object]:
    """Audit one broadband FITS plane before it can enter a cache.

    The recorded values are what makes the audit re-checkable: identity, shape,
    units, finiteness and the fraction of usable pixels.
    """
    array = np.asarray(image)
    if array.ndim != 2:
        raise OpticalImageRejected(f"{name}: expected a 2D image, got shape {array.shape}")
    if expected_shape is not None and tuple(array.shape) != tuple(expected_shape):
        raise OpticalImageRejected(
            f"{name}: expected shape {tuple(expected_shape)}, got {tuple(array.shape)}"
        )
    normalised_bunit = "".join(str(bunit or "").lower().split())
    if normalised_bunit != expected_bunit:
        raise OpticalImageRejected(
            f"{name}: BUNIT {bunit!r} is not {expected_bunit!r}; mass-proxy or unitless "
            "planes must not enter the optical stack"
        )
    finite = np.isfinite(array)
    if require_finite and not finite.all():
        raise OpticalImageRejected(f"{name}: contains {int((~finite).sum())} non-finite pixels")
    positive = array[finite] > 0
    return {
        "name": name,
        "shape": [int(array.shape[0]), int(array.shape[1])],
        "bunit": bunit,
        "finite_fraction": float(finite.mean()) if array.size else 0.0,
        "positive_fraction": float(positive.mean()) if positive.size else 0.0,
        "sum": float(np.nansum(np.clip(array, 0, None))),
    }


# --------------------------------------------------------------------------- #
# train-only photometric normalisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BandNormalizer:
    """Robust per-band standardisation fitted on training galaxies only.

    ``value = log10(epsilon + max(pixel, 0))`` then ``(value - centre) / scale``
    per band, pooled across views. Identical transform for every galaxy, so a
    factor-of-ten brighter galaxy stays a factor of ten brighter in the input —
    exactly the information per-image self-normalisation destroys.
    """

    bands: Tuple[str, ...]
    centres: Tuple[float, ...]
    scales: Tuple[float, ...]
    log_epsilon: float = 1e-6
    n_images: int = 0
    n_pixels: int = 0
    percentile: Tuple[float, float] = (25.0, 75.0)
    fitted_on: str = "train"

    def _index(self, band: str) -> int:
        try:
            return self.bands.index(band)
        except ValueError:
            raise KeyError(f"band {band!r} is not in this normalizer: {self.bands}") from None

    def _log(self, image: np.ndarray) -> np.ndarray:
        return np.log10(np.clip(image, 0.0, None) + self.log_epsilon)

    def apply(self, image: np.ndarray, band_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Transform a ``(V, C, S, S)`` stack in band order with this normalizer."""
        stack = np.asarray(image, dtype=np.float32)
        if stack.ndim != 4:
            raise ValueError(f"expected (V, C, S, S), got shape {stack.shape}")
        if stack.shape[1] != len(self.bands):
            raise ValueError(
                f"stack carries {stack.shape[1]} channels but the normalizer has {len(self.bands)} bands"
            )
        output = np.empty_like(stack, dtype=np.float32)
        for channel in range(stack.shape[1]):
            centre = float(self.centres[channel])
            scale = float(self.scales[channel])
            output[:, channel] = (self._log(stack[:, channel]) - centre) / scale
        if band_mask is not None:
            mask = np.asarray(band_mask, dtype=np.bool_)[:, :, None, None]
            output = np.where(mask, output, 0.0)
        return output.astype(np.float32)

    def to_dict(self) -> Dict[str, object]:
        return {
            "bands": list(self.bands),
            "centres": [float(value) for value in self.centres],
            "scales": [float(value) for value in self.scales],
            "log_epsilon": float(self.log_epsilon),
            "n_images": int(self.n_images),
            "n_pixels": int(self.n_pixels),
            "percentile": [float(self.percentile[0]), float(self.percentile[1])],
            "fitted_on": self.fitted_on,
            "transform": "log10(epsilon + max(x,0)); (log - centre) / scale; per band, shared across views",
            "per_image_normalisation": False,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "BandNormalizer":
        return cls(
            bands=tuple(payload["bands"]),
            centres=tuple(float(v) for v in payload["centres"]),
            scales=tuple(float(v) for v in payload["scales"]),
            log_epsilon=float(payload.get("log_epsilon", 1e-6)),
            n_images=int(payload.get("n_images", 0)),
            n_pixels=int(payload.get("n_pixels", 0)),
            percentile=tuple(float(v) for v in payload.get("percentile", (25.0, 75.0))),  # type: ignore[arg-type]
            fitted_on=str(payload.get("fitted_on", "train")),
        )

    @classmethod
    def fit(
        cls,
        stacks: Iterable[Tuple[np.ndarray, np.ndarray]],
        bands: Sequence[str] = R2_BANDS,
        log_epsilon: float = 1e-6,
        percentile: Tuple[float, float] = (25.0, 75.0),
    ) -> "BandNormalizer":
        """Fit on ``(images (V, C, S, S), band_mask (V, C))`` pairs from training galaxies."""
        pools: List[List[np.ndarray]] = [[] for _ in bands]
        n_images = 0
        for images, band_mask in stacks:
            stack = np.asarray(images, dtype=np.float64)
            mask = np.asarray(band_mask, dtype=np.bool_)
            if stack.ndim != 4 or stack.shape[1] != len(bands):
                raise ValueError(f"expected (V, {len(bands)}, S, S), got {stack.shape}")
            for channel in range(len(bands)):
                present = mask[:, channel]
                if not present.any():
                    continue
                values = np.log10(np.clip(stack[present, channel], 0.0, None) + log_epsilon)
                pools[channel].append(values.reshape(-1))
            n_images += int(stack.shape[0])
        centres: List[float] = []
        scales: List[float] = []
        total = 0
        for channel, band in enumerate(bands):
            if not pools[channel]:
                raise ValueError(f"no training pixels for band {band}; cannot fit a normalizer")
            values = np.concatenate(pools[channel])
            low, high = np.percentile(values, percentile)
            centre = float(np.median(values))
            # Interquartile spread expressed as a Gaussian sigma.
            scale = float((high - low) / 1.349) if high > low else float(np.std(values) or 1.0)
            centres.append(centre)
            scales.append(scale if scale > 0 else 1.0)
            total += int(values.size)
        return cls(
            bands=tuple(bands), centres=tuple(centres), scales=tuple(scales),
            log_epsilon=float(log_epsilon), n_images=n_images, n_pixels=total,
            percentile=(float(percentile[0]), float(percentile[1])),
        )


# --------------------------------------------------------------------------- #
# stack assembly
# --------------------------------------------------------------------------- #
def assemble_optical_stack(
    view_images: Mapping[str, Mapping[str, np.ndarray]],
    normalizer: BandNormalizer,
    size: int = 128,
    views: Sequence[str] = R2_VIEWS,
    bands: Sequence[str] = R2_BANDS,
) -> Dict[str, object]:
    """Build the R2 input stack: fixed views, fixed bands, explicit masks.

    ``view_images[view][band]`` holds the raw ``MJy/sr`` plane. Missing bands and
    non-finite pixels are zero-filled and flagged; they are never imputed with
    another band's data.
    """
    absent_views = [view for view in views if view not in view_images or not view_images[view]]
    if absent_views:
        raise OpticalViewUnavailable(
            f"missing optical views {absent_views}; R2 requires {list(views)} and will not "
            f"substitute FO/EO or grayscale. Views supplied: {sorted(view_images)}"
        )
    n_views, n_bands = len(views), len(bands)
    raw = np.zeros((n_views, n_bands, size, size), dtype=np.float32)
    band_mask = np.zeros((n_views, n_bands), dtype=np.bool_)
    pixel_mask = np.zeros((n_views, n_bands, size, size), dtype=np.bool_)
    member_usage: Dict[str, Dict[str, object]] = {}
    for view_index, view in enumerate(views):
        for band_index, band in enumerate(bands):
            plane = view_images[view].get(band)
            if plane is None:
                continue
            array = np.asarray(plane, dtype=np.float32)
            usable = np.isfinite(array)
            if not usable.any():
                continue
            reduced = downsample(array, size) if array.shape[-1] != size else array
            reduced = np.where(np.isfinite(reduced), reduced, 0.0)
            usable_pixels = np.isfinite(reduced) & (reduced > 0)
            if not usable_pixels.any():
                # A plane that survived the finite check but carries no signal is
                # an absent band, not a present one made of zeros.
                continue
            raw[view_index, band_index] = np.clip(reduced, 0.0, None)
            band_mask[view_index, band_index] = True
            pixel_mask[view_index, band_index] = usable_pixels
    if not band_mask.any():
        raise OpticalViewUnavailable("no usable optical planes after masking; refusing an empty stack")
    images = normalizer.apply(raw, band_mask)
    return {
        "images": images,
        "band_mask": band_mask,
        "pixel_mask": pixel_mask,
        "views": list(views),
        "bands": list(bands),
        "valid_pixel_fraction": float(pixel_mask.mean()),
        "missing_bands": {
            view: [band for band, present in zip(bands, band_mask[index]) if not present]
            for index, view in enumerate(views)
        },
        "normalizer": normalizer.to_dict(),
        "member_usage": member_usage,
    }
