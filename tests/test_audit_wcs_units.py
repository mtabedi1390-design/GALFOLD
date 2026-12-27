"""Tests for the audit WCS-unit interpreter: it must never guess a scale."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "audit"))

from wcs_units import classify_scale

BASE = {"CTYPE1": "LINEAR", "CTYPE2": "LINEAR", "CDELT1": 100.0, "CDELT2": 100.0,
        "CRPIX1": 400.5, "CRPIX2": 400.5, "CRVAL1": 0.0, "CRVAL2": 0.0}


def test_physical_pc_units():
    result = classify_scale({**BASE, "CUNIT1": "pc", "CUNIT2": "pc"}, n_pixels=800)
    assert result["status"] == "ok" and result["kind"] == "physical"
    assert result["pixel_scale_pc"] == pytest.approx(100.0)
    assert result["fov_kpc"] == pytest.approx(80.0)


def test_angular_units_converted_from_arcsec():
    result = classify_scale({**BASE, "CUNIT1": "arcsec", "CUNIT2": "arcsec"}, n_pixels=800)
    assert result["status"] == "ok" and result["kind"] == "angular"
    assert result["pixel_scale_arcsec"] == pytest.approx(100.0)
    assert result["fov_arcsec"] == pytest.approx(80_000.0)


def test_missing_cunit_is_unresolved():
    result = classify_scale(dict(BASE), n_pixels=800)
    assert result["status"] == "unresolved" and "CUNIT" in result["reason"]


def test_one_axis_only_is_rejected():
    assert classify_scale({**BASE, "CUNIT1": "pc"}, n_pixels=800)["status"] == "rejected"


def test_inconsistent_units_rejected():
    result = classify_scale({**BASE, "CUNIT1": "pc", "CUNIT2": "arcsec"}, n_pixels=800)
    assert result["status"] == "rejected"


def test_unsupported_unit_unresolved():
    assert classify_scale({**BASE, "CUNIT1": "m", "CUNIT2": "m"}, n_pixels=800)["status"] == "unresolved"


def test_non_square_pixels_rejected():
    header = {**BASE, "CUNIT1": "pc", "CUNIT2": "pc", "CDELT2": 150.0}
    assert classify_scale(header, n_pixels=800)["status"] == "rejected"


def test_zero_cdelt_rejected():
    header = {**BASE, "CUNIT1": "pc", "CUNIT2": "pc", "CDELT1": 0.0}
    assert classify_scale(header, n_pixels=800)["status"] == "rejected"


def test_missing_ctype_unresolved():
    header = {"CUNIT1": "pc", "CUNIT2": "pc", "CDELT1": 100.0, "CDELT2": 100.0}
    assert classify_scale(header, n_pixels=800)["status"] == "unresolved"
