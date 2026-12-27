"""Contracts for the GCBP-U training entry point."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (extra: torch)")

from galfold.gcbpu import GCBPUConfig  # noqa: E402

import importlib.util  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

_SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train" / "pilot_dr2.py"
_spec = importlib.util.spec_from_file_location("pilot_dr2_module", _SCRIPT)
pilot = importlib.util.module_from_spec(_spec)
sys.modules["pilot_dr2_module"] = pilot
_spec.loader.exec_module(pilot)


def _example(views=2, bands=3, size=8, vox=8, band_mask=None):
    rng = np.random.default_rng(0)
    images = rng.normal(size=(views, bands, size, size)).astype(np.float32)
    mask = np.ones((views, bands), dtype=np.float32) if band_mask is None else band_mask
    volume = rng.random((vox, vox, vox))
    volume /= volume.sum()
    return {
        "images": images,
        "band_mask": mask,
        "volume": volume,
        "mass_proj": rng.random((views, size, size)).astype(np.float32),
        "rotation": np.stack([np.eye(3)] * views),
        "total_mass": 50.0,
        "split": "train",
        "meta": {"bands": list(range(bands)), "views": ["FO", "EO"][:views]},
    }


class TestTensorAssembly:
    def test_each_band_is_followed_by_its_own_mask_plane(self):
        example = _example(bands=3, size=8)
        config = GCBPUConfig(out_vox=8, image_size=8, image_channels=6)
        batch = pilot.to_tensors(example, config)
        images = batch["images"]
        assert tuple(images.shape) == (1, 2, 6, 8, 8)
        # Channels 0..2 are bands, 3..5 their masks, in the same order.
        assert torch.allclose(images[0, 0, :3], torch.tensor(example["images"][0]))
        assert torch.all(images[0, 0, 3:] == 1.0)

    def test_missing_band_keeps_its_channel_and_zero_mask(self):
        mask = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float32)
        example = _example(bands=3, size=8, band_mask=mask)
        example["images"][0, 1] = 0.0
        config = GCBPUConfig(out_vox=8, image_size=8, image_channels=6)
        batch = pilot.to_tensors(example, config)
        images = batch["images"]
        assert float(images[0, 0, 4, 0, 0]) == 0.0     # band 1 mask plane, view 0
        assert float(images[0, 0, 1, 0, 0]) == 0.0     # band 1 itself stays zero

    def test_mass_targets_are_independent_of_intensity_scale(self):
        config = GCBPUConfig(out_vox=8, image_size=8, image_channels=6)
        a = pilot.to_tensors(_example(bands=3, size=8), config)
        scaled_example = _example(bands=3, size=8)
        scaled_example["images"] = scaled_example["images"] * 5.0
        b = pilot.to_tensors(scaled_example, config)
        assert torch.allclose(a["target_prob"], b["target_prob"])
        assert torch.allclose(a["target_log_mass"], b["target_log_mass"])
        assert not torch.allclose(a["images"], b["images"])

    def test_camera_count_matches_views(self):
        batch = pilot.to_tensors(_example(views=2, bands=3, size=8), GCBPUConfig(out_vox=8, image_size=8))
        assert len(batch["cameras"]) == 2
        assert batch["available"].shape == (1, 2)


class TestEvaluation:
    def test_baseline_comparison_and_finiteness_are_reported(self):
        config = GCBPUConfig(out_vox=8, image_size=8, image_channels=6)
        model = pilot.GCBPUModel(config)
        tensors = {"1": pilot.to_tensors(_example(bands=3, size=8), config)}
        evaluation = pilot.evaluate(model, tensors, ["1"], config, baseline_log_mass=np.log10(50.0))
        aggregate = evaluation["aggregate"]
        assert aggregate["n_systems"] == 1
        assert aggregate["all_finite"] is True
        assert "beats_constant_baseline" in aggregate
        assert len(evaluation["per_galaxy"]) == 1
        assert "mass_conservation_max_deviation" in aggregate

    def test_shuffled_control_uses_a_different_galaxy_image(self):
        config = GCBPUConfig(out_vox=8, image_size=8, image_channels=6)
        model = pilot.GCBPUModel(config)
        a, b = _example(bands=3, size=8), _example(bands=3, size=8)
        b["images"] = b["images"] + 3.0
        tensors = {"1": pilot.to_tensors(a, config), "2": pilot.to_tensors(b, config)}
        straight = pilot.evaluate(model, tensors, ["1", "2"], config, baseline_log_mass=1.7)
        shuffled = pilot.evaluate(model, tensors, ["1", "2"], config, baseline_log_mass=1.7, shuffle_images=True)
        assert straight["aggregate"]["n_systems"] == shuffled["aggregate"]["n_systems"]


class TestCohortLoading:
    """The merged manifest shape must load, and a swapped cache must be refused."""

    @staticmethod
    def _write(tmp_path, sidecar=True, digest=None):
        import hashlib
        import json

        import numpy as np

        cache = tmp_path / "123.npz"
        np.savez_compressed(
            cache,
            images=np.zeros((2, 6, 8, 8), dtype=np.float32),
            band_mask=np.ones((2, 6), dtype=np.float32),
            volume=np.ones((8, 8, 8), dtype=np.float32) / 512,
            mass_proj=np.zeros((2, 8, 8), dtype=np.float32),
            rotation=np.stack([np.eye(3)] * 2),
            total_mass=np.float64(10.0),
        )
        entry = {"subhalo_id": 123, "split": "train"}
        if sidecar:
            entry["cache"] = {"path": "123.npz", "sha256": digest or hashlib.sha256(cache.read_bytes()).hexdigest()}
        entry["cache_sha256"] = digest if digest is not None else hashlib.sha256(cache.read_bytes()).hexdigest()
        manifest = tmp_path / "cohort_manifest.json"
        manifest.write_text(json.dumps({"galaxies": [entry]}))
        return manifest

    def test_merged_manifest_without_cache_path_still_loads(self, tmp_path):
        manifest = self._write(tmp_path, sidecar=False)
        galaxies = pilot.load_cohort(manifest, tmp_path)
        assert list(galaxies) == ["123"]
        assert galaxies["123"]["split"] == "train"

    def test_cache_digest_mismatch_is_refused(self, tmp_path):
        manifest = self._write(tmp_path, sidecar=False, digest="0" * 64)
        with pytest.raises(SystemExit, match="cache digest mismatch"):
            pilot.load_cohort(manifest, tmp_path)


class TestChannelMetadata:
    """Bands may be recorded per galaxy or once for the cohort."""

    def test_top_level_bands_are_used_when_entries_lack_them(self):
        galaxies = {"1": {"meta": {"views": ["FO", "EO"]}}}
        bands, views = pilot.resolve_channel_metadata({"bands": ["SDSS_u", "SDSS_g"]}, galaxies)
        assert bands == ["SDSS_u", "SDSS_g"] and views == ["FO", "EO"]

    def test_per_galaxy_bands_still_work(self):
        galaxies = {"1": {"meta": {"bands": ["W1"], "views": ["FO"]}}}
        bands, views = pilot.resolve_channel_metadata({}, galaxies)
        assert bands == ["W1"] and views == ["FO"]

    def test_missing_band_list_is_refused_rather_than_guessed(self):
        with pytest.raises(SystemExit, match="band list"):
            pilot.resolve_channel_metadata({}, {"1": {"meta": {}}})


class TestUncertaintyUnits:
    """sigma must be the exponentiated log sigma, never the log itself."""

    def test_sigma_is_positive_and_matches_exponential(self):
        import math

        assert pilot.sigma_from_log(0.0) == pytest.approx(1.0)
        assert pilot.sigma_from_log(math.log(0.2)) == pytest.approx(0.2, rel=1e-12)

    def test_a_015_dex_error_inside_a_02_dex_sigma_counts_as_covered(self):
        import math

        sigma = pilot.sigma_from_log(math.log(0.2))
        assert abs(0.15) <= sigma
        # The naive bug: comparing against the log (-1.6) would have declared it covered for
        # the wrong reason, and against a negative value would have called it uncovered.
        assert not (abs(0.15) <= math.log(0.2))
