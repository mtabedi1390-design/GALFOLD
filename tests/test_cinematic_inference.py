"""Tests for the cinematic inference/render script.

The scientific weight sits in three places: the checkpoint must be accepted only
when its digest and every state dict key match, the three-dimensional metrics
must be honest about identical volumes, and the renderer must be a display
transform that cannot silently empty the field.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from galfold.gcbpu import GCBPUConfig, GCBPUModel  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]


def _load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, _REPO / relative)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cinematic = _load_script("cinematic_inference", "scripts/visualize/cinematic_inference.py")


def _tiny_checkpoint(tmp_path: Path, channels: int = 4) -> Path:
    config = GCBPUConfig(out_vox=8, image_size=8, image_channels=channels).validate()
    model = GCBPUModel(config)
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": config.to_dict(),
            "split_ids": {"train": ["1"], "validation": [], "test": ["2"]},
            "epoch": 0,
            "global_step": 0,
        },
        path,
    )
    return path


class TestCheckpointAcceptance:
    """A wrong digest or a partial state dict must stop the run, not warn."""

    def test_digest_mismatch_is_refused(self, tmp_path):
        path = _tiny_checkpoint(tmp_path)
        with pytest.raises(SystemExit, match="SHA-256 mismatch"):
            cinematic.load_checkpoint(path, "0" * 64)

    def test_matching_digest_loads_strictly(self, tmp_path):
        path = _tiny_checkpoint(tmp_path)
        digest = cinematic._sha256(path)
        model, config, checkpoint = cinematic.load_checkpoint(path, digest)
        assert model.training is False
        assert config.out_vox == 8
        assert checkpoint["split_ids"]["test"] == ["2"]

    def test_missing_state_dict_key_is_refused(self, tmp_path):
        path = _tiny_checkpoint(tmp_path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        dropped = sorted(payload["model"])[0]
        payload["model"].pop(dropped)
        torch.save(payload, path)
        with pytest.raises(SystemExit, match="strict state_dict load failed"):
            cinematic.load_checkpoint(path, cinematic._sha256(path))

    def test_missing_checkpoint_file_is_reported(self, tmp_path):
        with pytest.raises(SystemExit, match="checkpoint not found"):
            cinematic.load_checkpoint(tmp_path / "absent.pt", None)


class TestTrilinear:
    """Display interpolation must be correct where correctness is checkable."""

    def test_constant_volume_stays_constant(self):
        volume = torch.full((6, 6, 6), 0.37)
        coords = torch.tensor([[0.0, 0.0, 0.0], [-0.9, 0.4, 0.7], [0.5, -0.5, 0.1]])
        assert torch.allclose(cinematic._trilinear(volume, coords), torch.full((3,), 0.37), atol=1e-6)

    def test_linear_field_is_reproduced_exactly(self):
        axis = torch.linspace(-1, 1, 9)
        zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
        volume = 0.5 + 0.25 * zz - 0.15 * yy + 0.1 * xx          # trilinear is exact for linear fields
        coords = torch.tensor([[0.1, -0.3, 0.55], [-0.7, 0.2, 0.05]])
        expected = 0.5 + 0.25 * coords[:, 0] - 0.15 * coords[:, 1] + 0.1 * coords[:, 2]
        assert torch.allclose(cinematic._trilinear(volume, coords), expected, atol=1e-5)


class TestVolumetricMetrics:
    def test_identical_volumes_score_zero_difference(self):
        axis = torch.linspace(-1, 1, 16)
        zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
        blob = torch.exp(-(zz ** 2 + yy ** 2 + xx ** 2) * 3)
        blob = blob / blob.sum()
        metrics = cinematic.volume_metrics(blob, blob)
        assert metrics["normalized_3d_tv"] == pytest.approx(0.0, abs=1e-9)
        assert metrics["normalized_3d_cosine"] == pytest.approx(1.0, abs=1e-9)
        assert metrics["centroid_offset_voxels"] == pytest.approx(0.0, abs=1e-9)

    def test_disjoint_volumes_score_maximal_difference(self):
        first = torch.zeros(8, 8, 8)
        second = torch.zeros(8, 8, 8)
        first[0, 0, 0] = 1.0
        second[7, 7, 7] = 1.0
        metrics = cinematic.volume_metrics(first, second)
        assert metrics["normalized_3d_tv"] == pytest.approx(1.0, abs=1e-9)
        assert metrics["normalized_3d_cosine"] == pytest.approx(0.0, abs=1e-9)

    def test_metric_grid_follows_the_volume_size(self):
        assert cinematic.volume_grid(4).shape == (64, 3)


class TestRenderer:
    def _blob(self, size=16):
        axis = torch.linspace(-1, 1, size)
        zz, yy, xx = torch.meshgrid(axis, axis, axis, indexing="ij")
        blob = torch.exp(-(zz ** 2 + yy ** 2 + (xx * 1.8) ** 2) * 4)
        return blob / blob.max()

    def test_frame_is_finite_and_bounded(self):
        frame = cinematic.render_frame(self._blob(), azimuth=30, elevation=20, width=48, height=32, steps=16)
        assert frame.shape == (32, 48, 3)
        assert torch.isfinite(frame).all()
        assert float(frame.min()) >= 0.0 and float(frame.max()) <= 1.0

    def test_frame_is_not_an_empty_field(self):
        frame = cinematic.render_frame(self._blob(), azimuth=30, elevation=20, width=48, height=32, steps=16)
        assert float(frame.max()) > 0.2

    def test_empty_volume_is_refused_rather_than_rendered(self):
        with pytest.raises(SystemExit, match="no positive mass"):
            cinematic.render_frame(torch.zeros(8, 8, 8), azimuth=0, elevation=0, width=16, height=16, steps=8)

    def test_colour_map_runs_dark_to_bright(self):
        lut = cinematic._build_lut()
        luminance = lut.sum(dim=1)
        assert float(luminance[0]) < 0.3
        assert float(luminance[-1]) > 2.4
        assert bool((luminance[1:] >= luminance[:-1] - 1e-6).all())


class TestEvidenceGuard:
    def test_oversized_binary_is_left_to_the_artifact(self, tmp_path, monkeypatch):
        evidence = _load_script("record_evidence", "scripts/ci/record_evidence.py")
        payload = tmp_path / "still.png"
        payload.write_bytes(b"\x89PNG" + b"0" * 64)
        monkeypatch.setattr(evidence, "MAX_BINARY_BYTES", 8)
        monkeypatch.setenv("GITHUB_TOKEN", "unused")
        monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
        monkeypatch.setenv("EVIDENCE_BRANCH", "arena/25e818cd-galfold")
        assert evidence.main(["record_evidence.py", str(payload), "docs/evidence/still.png"]) == 4
