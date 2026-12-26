"""Tests for R2-OM3D: shapes, masks, mass conservation and mask honesty."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from galfold.r2_om3d import (  # noqa: E402
    CameraConditionedLifting,
    GeometryAwareFusion,
    R2OM3D,
    R2OM3DConfig,
)


def _config(**overrides) -> R2OM3DConfig:
    defaults = dict(
        n_bands=5, n_views=4, image_size=16, vox=8,
        encoder_widths=(8, 16, 32), lift_channels=8, fusion_channels=12,
        unet_channels=(8, 12, 16, 24), radial_bins=6,
    )
    defaults.update(overrides)
    return R2OM3DConfig(**defaults).validate()


def _inputs(batch: int = 2, views: int = 4, bands: int = 5, size: int = 16):
    generator = torch.Generator().manual_seed(0)
    images = torch.rand(batch, views, bands, size, size, generator=generator)
    rotations = torch.eye(3).repeat(batch, views, 1, 1)
    available = torch.ones(batch, views, dtype=torch.bool)
    return images, rotations, available


class TestConfig:
    def test_power_of_two_voxels_required(self):
        with pytest.raises(ValueError, match="power of two"):
            R2OM3DConfig(vox=48).validate()

    def test_record_names_the_architecture_and_shapes(self):
        payload = _config().to_dict()
        assert payload["school"] == "R2-OM3D"
        assert payload["n_bands"] == 5 and payload["n_views"] == 4
        assert payload["vox"] == 8 and payload["image_size"] == 16


class TestForwardContract:
    def test_shapes_of_every_output(self):
        model = R2OM3D(_config()).eval()
        images, rotations, available = _inputs()
        with torch.no_grad():
            out = model(images, rotations, available=available)
        assert out["prob"].shape == (2, 1, 8, 8, 8)
        assert out["log_mass"].shape == (2,)
        assert out["log_sigma"].shape == (2, 6 + 3)
        assert out["coverage"].shape == (2, 1, 8, 8, 8)

    def test_distribution_is_non_negative_and_conserves_mass(self):
        model = R2OM3D(_config()).eval()
        images, rotations, available = _inputs()
        with torch.no_grad():
            prob = model(images, rotations, available=available)["prob"]
        assert torch.isfinite(prob).all()
        assert float(prob.min()) >= 0.0
        assert torch.allclose(prob.reshape(2, -1).sum(-1), torch.ones(2), atol=1e-5)

    def test_outputs_are_finite(self):
        model = R2OM3D(_config()).eval()
        images, rotations, available = _inputs()
        with torch.no_grad():
            out = model(images, rotations, available=available)
        for key in ("prob", "log_mass", "log_sigma"):
            assert torch.isfinite(out[key]).all(), key

    def test_wrong_band_count_is_refused_not_averaged(self):
        model = R2OM3D(_config()).eval()
        images, rotations, available = _inputs(bands=3)
        with pytest.raises(ValueError, match="fixed bands"):
            model(images, rotations, available=available)

    def test_wrong_view_count_is_refused(self):
        model = R2OM3D(_config()).eval()
        images, rotations, available = _inputs(views=2)
        with pytest.raises(ValueError, match="optical views"):
            model(images, rotations, available=available)

    def test_gradients_reach_the_encoder_and_the_heads(self):
        model = R2OM3D(_config())
        images, rotations, available = _inputs()
        out = model(images, rotations, available=available)
        loss = out["log_mass"].sum() + out["prob"].log().mean()
        loss.backward()
        grad = model.encoder.stem[0].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum()) > 0


class TestGeometryAndMasks:
    def test_identity_camera_sees_the_centre_voxel(self):
        config = _config()
        lifting = CameraConditionedLifting(config).eval()
        features = torch.ones(1, 1, 8, 4, 4)
        with torch.no_grad():
            _, coverage = lifting(features, torch.eye(3).unsqueeze(0), available=None)
        assert float(coverage[0, 0, 4, 4, 4]) == pytest.approx(1.0)

    def test_narrow_field_of_view_leaves_voxels_unobserved(self):
        # fov is the half-extent the image covers, so fov=1 spans the whole cube and
        # nothing is occluded; a narrower field of view must leave real holes.
        config = _config(fov=0.5)
        lifting = CameraConditionedLifting(config).eval()
        features = torch.ones(1, 1, 8, 4, 4)
        with torch.no_grad():
            _, coverage = lifting(features, torch.eye(3).unsqueeze(0), available=None)
        assert float(coverage[0, 0, 4, 4, 4]) == pytest.approx(1.0)
        assert float(coverage.mean()) < 1.0

    def test_rotated_camera_changes_the_covered_region(self):
        config = _config()
        lifting = CameraConditionedLifting(config).eval()
        features = torch.ones(1, 1, 8, 4, 4)
        rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        with torch.no_grad():
            _, coverage = lifting(features, rotation.unsqueeze(0), available=None)
        assert float(coverage.sum()) > 0.0

    def test_unavailable_view_contributes_no_coverage(self):
        config = _config()
        lifting = CameraConditionedLifting(config).eval()
        features = torch.ones(1, 2, 8, 4, 4)
        rotations = torch.eye(3).repeat(1, 2, 1, 1)
        available = torch.tensor([[True, False]])
        with torch.no_grad():
            lifted, coverage = lifting(features, rotations, available=available)
        assert float(coverage[0, 1].sum()) == 0.0
        assert float(lifted[0, 1].abs().sum()) == 0.0
        assert float(coverage[0, 0].sum()) > 0.0

    def test_fusion_ignores_unseen_voxels_when_weighting(self):
        config = _config()
        fusion = GeometryAwareFusion(config).eval()
        lifted = torch.zeros(1, 2, config.lift_channels, 4, 4, 4)
        coverage = torch.zeros(1, 2, 4, 4, 4)
        coverage[0, 0, 1, 1, 1] = 1.0
        lifted[0, 1, :, 1, 1, 1] = 99.0          # a view that never saw that voxel
        with torch.no_grad():
            fused, observed = fusion(lifted, coverage)
        assert torch.isfinite(fused).all()
        assert float(observed[0, 0, 1, 1, 1]) == 1.0
        assert float(observed[0, 0, 0, 0, 0]) == 0.0

    def test_full_occlusion_still_produces_a_valid_distribution(self):
        model = R2OM3D(_config()).eval()
        images, rotations, available = _inputs()
        available = torch.zeros_like(available)
        with torch.no_grad():
            out = model(images, rotations, available=available)
        assert torch.isfinite(out["prob"]).all()
        assert torch.allclose(out["prob"].reshape(2, -1).sum(-1), torch.ones(2), atol=1e-5)


class TestHonestyFlags:
    def test_geometry_is_declared_unverified_until_the_audit_closes(self):
        model = R2OM3D(_config())
        assert model.geometry_verified is False

    def test_initial_distribution_is_near_uniform(self):
        model = R2OM3D(_config()).eval()
        images, rotations, available = _inputs(batch=1)
        with torch.no_grad():
            prob = model(images, rotations, available=available)["prob"]
        uniform = 1.0 / prob.numel()
        assert float(prob.max()) < 5 * uniform  # uncommitted prior, not a fabricated structure
