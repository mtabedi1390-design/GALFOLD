"""Interpret FITS pixel-scale units from declared metadata only.

CDELT is meaningless without CUNIT: it may be angular (deg/arcmin/arcsec/mas)
or physical (pc/kpc/Mpc). This module refuses to guess. Anything missing,
inconsistent or unsupported is reported as unresolved rather than coerced.
"""
from __future__ import annotations

# unit -> (kind, size in the canonical unit: degrees for angular, pc for physical)
_UNITS = {
    "deg": ("angular", 1.0), "degree": ("angular", 1.0), "degrees": ("angular", 1.0),
    "arcmin": ("angular", 1.0 / 60), "arcsec": ("angular", 1.0 / 3600),
    "mas": ("angular", 1.0 / 3_600_000), "milliarcsec": ("angular", 1.0 / 3_600_000),
    "pc": ("physical", 1.0), "parsec": ("physical", 1.0),
    "kpc": ("physical", 1e3), "mpc": ("physical", 1e6),
}
TOLERANCE = 1e-6


def _norm(value) -> str:
    return str(value or "").strip().lower().replace('"', "").replace("'", "")


def classify_scale(header: dict, n_pixels: int | None = None) -> dict:
    """Return {status, kind, pixel_scale, fov, reason} for a FITS header mapping.

    status: "ok" | "unresolved" | "rejected"
    pixel_scale/fov are in pc (physical) or arcsec (angular) when ok.
    """
    cunit = (_norm(header.get("CUNIT1")), _norm(header.get("CUNIT2")))
    cdelt = (header.get("CDELT1"), header.get("CDELT2"))
    ctype = (header.get("CTYPE1"), header.get("CTYPE2"))
    out: dict = {"cunit": list(cunit), "cdelt": list(cdelt), "ctype": list(ctype),
                 "crpix": [header.get("CRPIX1"), header.get("CRPIX2")],
                 "crval": [header.get("CRVAL1"), header.get("CRVAL2")]}
    if not any(cunit):
        out.update(status="unresolved", kind=None, pixel_scale=None, fov=None,
                   reason="CUNIT1/2 absent: CDELT units indeterminate")
        return out
    if not all(cunit):
        out.update(status="rejected", kind=None, pixel_scale=None, fov=None,
                   reason="only one of CUNIT1/CUNIT2 declared")
        return out
    if cunit[0] != cunit[1]:
        out.update(status="rejected", kind=None, pixel_scale=None, fov=None,
                   reason=f"inconsistent axis units {cunit[0]} vs {cunit[1]}")
        return out
    if cunit[0] not in _UNITS:
        out.update(status="unresolved", kind=None, pixel_scale=None, fov=None,
                   reason=f"unsupported unit {cunit[0]!r}")
        return out
    if cdelt[0] is None or cdelt[1] is None:
        out.update(status="unresolved", kind=None, pixel_scale=None, fov=None,
                   reason="CDELT1/CDELT2 absent")
        return out
    try:
        values = (abs(float(cdelt[0])), abs(float(cdelt[1])))
    except (TypeError, ValueError):
        out.update(status="rejected", kind=None, pixel_scale=None, fov=None,
                   reason="non-numeric CDELT")
        return out
    if min(values) <= 0:
        out.update(status="rejected", kind=None, pixel_scale=None, fov=None,
                   reason="non-positive CDELT")
        return out
    if abs(values[0] - values[1]) > TOLERANCE * max(values):
        out.update(status="rejected", kind=None, pixel_scale=None, fov=None,
                   reason=f"non-square pixels {values[0]} vs {values[1]}")
        return out
    if not any(ctype):
        out.update(status="unresolved", kind=None, pixel_scale=None, fov=None,
                   reason="CTYPE1/2 absent: cannot confirm an image plane")
        return out
    kind, to_canonical = _UNITS[cunit[0]]
    pixel = values[0] * to_canonical
    if kind == "physical":
        pixel_pc, fov = pixel, (pixel * n_pixels / 1e3 if n_pixels else None)
        out.update(status="ok", kind="physical", pixel_scale_pc=pixel_pc,
                   pixel_scale=None, fov_kpc=fov,
                   reason=f"{values[0]:g} {cunit[0]}/pixel")
    else:
        pixel_arcsec, fov = pixel * 3600, (pixel * 3600 * n_pixels if n_pixels else None)
        out.update(status="ok", kind="angular", pixel_scale_arcsec=pixel_arcsec,
                   pixel_scale=None, fov_arcsec=fov,
                   reason=f"{values[0]:g} {cunit[0]}/pixel = {pixel_arcsec:g} arcsec")
    return out
