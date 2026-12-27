"""Tests for the R2 optical ingestion path.

The properties under test are the ones the science depends on: O1-O4 only, a
fixed five-band order that never collapses to grayscale, no FO/EO substitution,
and photometric normalisation fitted on training galaxies and then frozen.
"""

from __future__ import annotations

import numpy as np
import pytest

from galfold import dr2_r2
from galfold.dr2_r2 import (
    R2_BANDS,
    R2_VIEWS,
    BandNormalizer,
    OpticalImageRejected,
    OpticalViewUnavailable,
    assemble_optical_stack,
    index_optical_members,
    select_optical_members,
    verify_image,
)


def _atlas_names() -> list[str]:
    names = []
    for view in ("FO", "EO", "O1", "O2", "O3", "O4", "O5"):
        for band in ("SDSS_u", "SDSS_g", "SDSS_r", "SDSS_i", "SDSS_z"):
            names.append(f"TNG99_{view}_{band}.fits")
        names.append(f"TNG99_{view}_WISE_W1.fits")
        names.append(f"TNG99_{view}_SDSS_r_nodust.fits")
    names.append("TNG99_O1_stellarmass.fits")      # physical map: must never be selected
    return names


def _stack(value: float = 1.0, size: int = 8, n_views: int = 4, n_bands: int | None = None) -> np.ndarray:
    bands = len(R2_BANDS) if n_bands is None else n_bands
    return np.full((n_views, bands, size, size), value, dtype=np.float32)


class TestSelectOpticalMembers:
    def test_only_o1_to_o4_enter_the_primary_stack(self):
        members = index_optical_members(_atlas_names())
        chosen, missing = select_optical_members(members)
        assert tuple(chosen) == R2_VIEWS
        assert all(not missing[view] for view in R2_VIEWS)

    def test_five_sdss_bands_in_fixed_order(self):
        chosen, _ = select_optical_members(index_optical_members(_atlas_names()))
        for view in R2_VIEWS:
            assert tuple(chosen[view]) == R2_BANDS
            assert chosen[view][R2_BANDS[0]].band == "SDSS_u"

    def test_wise_and_dust_free_products_are_excluded(self):
        chosen, _ = select_optical_members(index_optical_members(_atlas_names()))
        for view in R2_VIEWS:
            assert all(member.band != "WISE_W1" for member in chosen[view].values())
            assert all(member.nodust is False for member in chosen[view].values())

    def test_physical_property_maps_are_never_selected(self):
        chosen, _ = select_optical_members(index_optical_members(_atlas_names()))
        for view in R2_VIEWS:
            assert all("stellarmass" not in member.band for member in chosen[view].values())

    def test_legacy_only_atlas_raises_instead_of_falling_back(self):
        legacy = [n for n in _atlas_names() if "_FO_" in n or "_EO_" in n]
        with pytest.raises(OpticalViewUnavailable, match="Refusing to substitute FO/EO"):
            select_optical_members(index_optical_members(legacy))

    def test_view_with_no_r2_band_raises(self):
        names = [n for n in _atlas_names() if "_O3_" not in n]
        with pytest.raises(OpticalViewUnavailable, match="O3"):
            select_optical_members(index_optical_members(names))

    def test_missing_band_is_reported_not_invented(self):
        names = [n for n in _atlas_names() if not (n.endswith("O2_SDSS_z.fits"))]
        chosen, missing = select_optical_members(index_optical_members(names))
        assert missing["O2"] == ["SDSS_z"]
        assert "SDSS_z" not in chosen["O2"]


class TestImageAudit:
    def test_valid_plane_passes_and_is_described(self):
        record = verify_image("TNG99_O1_SDSS_r.fits", np.ones((8, 8)), "MJy/sr")
        assert record["shape"] == [8, 8] and record["bunit"] == "MJy/sr"
        assert record["positive_fraction"] == pytest.approx(1.0)

    def test_wrong_units_are_rejected(self):
        with pytest.raises(OpticalImageRejected, match="BUNIT"):
            verify_image("x.fits", np.ones((4, 4)), "erg/s/cm2")

    def test_missing_units_are_rejected(self):
        with pytest.raises(OpticalImageRejected, match="BUNIT"):
            verify_image("x.fits", np.ones((4, 4)), None)

    def test_non_finite_pixels_are_rejected(self):
        plane = np.ones((4, 4))
        plane[1, 2] = np.nan
        with pytest.raises(OpticalImageRejected, match="non-finite"):
            verify_image("x.fits", plane, "MJy/sr")

    def test_non_2d_plane_is_rejected(self):
        with pytest.raises(OpticalImageRejected, match="2D"):
            verify_image("x.fits", np.ones((2, 4, 4)), "MJy/sr")


class TestTrainOnlyNormalisation:
    def _pairs(self, value: float, size: int = 8):
        return (_stack(value, size), np.ones((4, len(R2_BANDS)), dtype=bool))

    def test_fit_then_round_trip_preserves_the_transform(self):
        normalizer = BandNormalizer.fit([self._pairs(1.0), self._pairs(3.0)])
        restored = BandNormalizer.from_dict(normalizer.to_dict())
        image = _stack(2.0)
        mask = np.ones((4, len(R2_BANDS)), dtype=bool)
        assert np.allclose(normalizer.apply(image, mask), restored.apply(image, mask))

    def test_normalisation_is_not_per_image(self):
        normalizer = BandNormalizer.fit([self._pairs(1.0)])
        dim = _stack(1.0)
        bright = _stack(10.0)
        mask = np.ones((4, len(R2_BANDS)), dtype=bool)
        # A self-normalising transform would map both to the same tensor.
        assert not np.allclose(normalizer.apply(dim, mask), normalizer.apply(bright, mask))
        assert normalizer.apply(bright, mask).mean() > normalizer.apply(dim, mask).mean()

    def test_relative_photometric_scale_survives(self):
        normalizer = BandNormalizer.fit([self._pairs(1.0), self._pairs(5.0)])
        mask = np.ones((4, len(R2_BANDS)), dtype=bool)
        faint = normalizer.apply(_stack(1.0), mask).mean()
        bright = normalizer.apply(_stack(50.0), mask).mean()
        assert bright > faint + 1.0  # a clear, monotone photometric ordering

    def test_zero_flux_is_handled_without_infinities(self):
        normalizer = BandNormalizer.fit([self._pairs(1.0)])
        transformed = normalizer.apply(_stack(0.0), None)
        assert np.isfinite(transformed).all()

    def test_masking_zeroes_absent_bands(self):
        normalizer = BandNormalizer.fit([self._pairs(1.0)])
        mask = np.ones((4, len(R2_BANDS)), dtype=bool)
        mask[:, 2] = False
        transformed = normalizer.apply(_stack(4.0), mask)
        assert np.all(transformed[:, 2] == 0.0)

    def test_channel_count_must_match_the_normalizer(self):
        normalizer = BandNormalizer.fit([self._pairs(1.0)])
        with pytest.raises(ValueError, match="channels"):
            normalizer.apply(_stack(1.0, n_bands=3), None)

    def test_record_is_explicit_about_what_was_done(self):
        payload = BandNormalizer.fit([self._pairs(1.0)]).to_dict()
        assert payload["per_image_normalisation"] is False
        assert payload["fitted_on"] == "train"
        assert payload["bands"] == list(R2_BANDS)


class TestAssembleStack:
    def _views(self, size: int = 16, value: float = 2.0):
        return {
            view: {band: np.full((size, size), value, dtype=np.float32) for band in R2_BANDS}
            for view in R2_VIEWS
        }

    def _normalizer(self):
        return BandNormalizer.fit([(_stack(2.0, 16), np.ones((4, len(R2_BANDS)), dtype=bool))])

    def test_stack_shape_and_metadata(self):
        stack = assemble_optical_stack(self._views(), self._normalizer(), size=16)
        assert stack["images"].shape == (4, 5, 16, 16)
        assert stack["band_mask"].shape == (4, 5)
        assert stack["pixel_mask"].shape == (4, 5, 16, 16)
        assert stack["views"] == list(R2_VIEWS) and stack["bands"] == list(R2_BANDS)
        assert stack["missing_bands"] == {view: [] for view in R2_VIEWS}

    def test_channel_identity_keeps_by_band(self):
        views = self._views()
        for view in R2_VIEWS:
            for band in R2_BANDS:
                views[view][band] = np.zeros((16, 16), dtype=np.float32)
        for view in R2_VIEWS:
            views[view]["SDSS_u"] = np.full((16, 16), 5.0, dtype=np.float32)
        stack = assemble_optical_stack(views, self._normalizer(), size=16)
        assert stack["band_mask"][:, 0].all()
        assert not stack["band_mask"][:, 1:].any()
        assert stack["images"][:, 0].mean() > 0

    def test_missing_band_is_flagged_and_zeroed(self):
        views = self._views()
        for view in R2_VIEWS:
            views[view].pop("SDSS_z")
        stack = assemble_optical_stack(views, self._normalizer(), size=16)
        assert stack["missing_bands"]["O1"] == ["SDSS_z"]
        assert not stack["band_mask"][:, 4].any()
        assert np.all(stack["images"][:, 4] == 0.0)

    def test_missing_view_raises_rather_than_substituting(self):
        views = self._views()
        views.pop("O4")
        with pytest.raises(OpticalViewUnavailable, match="will not substitute FO/EO"):
            assemble_optical_stack(views, self._normalizer(), size=16)

    def test_non_finite_pixels_are_masked_not_propagated(self):
        views = self._views()
        views["O1"]["SDSS_g"] = views["O1"]["SDSS_g"].copy()
        views["O1"]["SDSS_g"][0, 0] = np.nan
        stack = assemble_optical_stack(views, self._normalizer(), size=16)
        assert np.isfinite(stack["images"]).all()
        assert stack["pixel_mask"].shape == (4, 5, 16, 16)
        assert stack["valid_pixel_fraction"] < 1.0

    def test_downsampling_to_the_requested_size(self):
        stack = assemble_optical_stack(self._views(size=64), self._normalizer(), size=16)
        assert stack["images"].shape == (4, 5, 16, 16)
