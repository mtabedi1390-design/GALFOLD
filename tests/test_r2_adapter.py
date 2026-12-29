"""Tests for the R2-OM3D adapter: views, cameras, axes, masks, and geometry.

The three decisive geometric tests here are the ones no existing suite covered
before this branch:

* the camera fed to R2 is the contract basis with columns permuted to
  ``(z, y, x)`` — an asymmetric-voxel projection check that fails for the
  naive unpermuted feed;
* the target handed to R2 is the stored cube transposed into the model's
  ``(z, y, x)`` axis order — verified through the model's own voxel centres;
* the full adapter (images + cameras + target) is geometrically self-consistent:
  the model's image sampling for the voxel that holds the target's mass lands
  on the image plane at the projection of that mass's true world position.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold import cohort_contract as CC  # noqa: E402
from galfold.canonical_adapter import to_gcbpu_inputs  # noqa: E402
from galfold.gcbpu import (  # noqa: E402
    CameraView,
    GCBPUConfig,
    voxel_centres,
    project_world_to_image,
)
from galfold.r2_adapter import (  # noqa: E402
    EXCLUDED_VIEWS,
    R2_VIEW_ORDER,
    camera_permutation,
    documented_plane_images,
    mass_convention,
    r2_camera_matrices,
    target_volume_model_axes,
    to_r2_inputs,
)
from galfold.r2_om3d import CameraConditionedLifting, R2OM3D, R2OM3DConfig  # noqa: E402

IMAGE = 100
N_VOX = 64


# --------------------------------------------------------------------- fakes
@dataclass
class FakeSample:
    galaxy_id: int = 8
    snapshot: int = CC.SNAPSHOT
    partition: str = "train"
    target_mass: np.ndarray = None
    metadata: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target_mass is None:
            cube = np.zeros((N_VOX, N_VOX, N_VOX), dtype=np.float32)
            cube[48, 32, 32] = 900.0          # (x, y, z) axes: a compact blob at +x
            cube[48, 32, 33] = 100.0
            self.target_mass = cube
        if not self.metadata:
            self.metadata = {
                "populations": {"genuine_mass_msun": 1030.0, "n_genuine": 900,
                                "n_particles_total": 902},
                "target_diagnostics": {
                    "out_of_domain_mass_msun": 30.0, "total_stellar_mass_msun": 1030.0,
                    "n_particles_in_domain": 898, "n_particles_out_of_domain": 2,
                },
            }


class FakeDataset:
    """Returns a deterministic plane per view, in MJy/sr-like normalised units."""

    def model_input(self, sample, view: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(view)) % (2**32))
        plane = rng.normal(size=(len(CC.BANDS), IMAGE, IMAGE)).astype(np.float32)
        return plane


def r2_config(**overrides) -> R2OM3DConfig:
    defaults = dict(n_bands=5, n_views=4, image_size=IMAGE, vox=N_VOX,
                   encoder_widths=(8, 16, 32), lift_channels=8, fusion_channels=12,
                   unet_channels=(8, 12, 16, 24), radial_bins=6, fov=1.0)
    defaults.update(overrides)
    return R2OM3DConfig(**defaults).validate()


# ------------------------------------------------------------ view selection
class TestViewSelection:
    def test_the_r2_input_is_the_four_independent_views(self):
        assert R2_VIEW_ORDER == ("O1", "O2", "O3", "O4")

    def test_o5_is_excluded_and_named(self):
        assert list(EXCLUDED_VIEWS) == ["O5"]

    def test_adapter_reports_the_exclusion_in_metadata(self):
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        assert inputs["metadata"]["views_used"] == ["O1", "O2", "O3", "O4"]
        assert inputs["metadata"]["views_excluded"] == ["O5"]

    def test_images_carry_only_the_four_views(self):
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        assert inputs["images"].shape == (1, 4, 5, IMAGE, IMAGE)

    def test_a_wrong_view_order_is_refused(self):
        with pytest.raises(ValueError, match="view_order"):
            r2_camera_matrices(("O1", "O2", "O3", "O5"))

    def test_band_mask_is_explicit_and_all_present(self):
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        assert inputs["band_mask"].shape == (1, 4, 5)
        assert (inputs["band_mask"] == 1.0).all()


# ------------------------------------------------------------------ cameras
class TestCameraConvention:
    def test_matrices_are_the_contract_basis_with_permuted_columns(self):
        cams = r2_camera_matrices().numpy()
        assert cams.shape == (4, 3, 3)
        for cam, view in zip(cams, R2_VIEW_ORDER):
            x_row, y_row, forward = CC.camera_frame(view)
            basis = np.stack([x_row, y_row, forward])
            assert np.allclose(cam, basis[:, camera_permutation()])
            assert np.allclose(cam @ cam.T, np.eye(3), atol=1e-12)
            # det -1 is by construction (odd component relabeling), and the
            # inverse permutation recovers the proper contract rotation.
            assert np.isclose(np.linalg.det(cam), -1.0, atol=1e-12)
            assert np.allclose(cam[:, camera_permutation()], basis, atol=1e-12)

    def test_permuted_columns_project_asymmetric_voxels_correctly(self):
        """The decisive asymmetric-voxel check for the R2 lifting."""
        config = r2_config(vox=8, image_size=16)
        lift = CameraConditionedLifting(config).eval()
        basis = np.stack(CC.camera_frame("O1"))
        lat = np.linspace(-1.0, 1.0, 8)
        # asymmetric voxel (i0=2, i1=4, i2=6) -> sim point (x=lat[6], y=lat[4], z=lat[2])
        point = np.array([lat[6], lat[4], lat[2]])
        expected = (basis @ point)[:2] / config.fov
        k = (2 * 8 + 4) * 8 + 6
        for label, rotation in (("permuted", basis[:, [2, 1, 0]]), ("naive", basis)):
            grid = lift._grid(torch.tensor(rotation, dtype=torch.float64), 8,
                              config.fov, torch.float64)[k].numpy()
            if label == "permuted":
                assert np.allclose(grid, expected, atol=1e-12), "permuted basis must project exactly"
            else:
                assert not np.allclose(grid, expected, atol=1e-3), \
                    "naive unpermuted feed must fail this check"

    def test_r2_model_accepts_the_adapter_cameras(self):
        config = r2_config()
        model = R2OM3D(config).eval()
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        images = torch.as_tensor(inputs["images"])
        cameras = inputs["cameras"]
        with torch.no_grad():
            out = model(images, cameras, available=torch.ones(1, 4, dtype=torch.bool),
                        band_mask=torch.as_tensor(inputs["band_mask"]))
        assert out["prob"].shape == (1, 1, N_VOX, N_VOX, N_VOX)
        assert torch.allclose(out["prob"].reshape(1, -1).sum(-1), torch.ones(1), atol=1e-5)


# -------------------------------------------------------------- target axes
class TestTargetAxes:
    def test_transpose_swaps_axes_zero_and_two(self):
        cube = np.arange(4 * 4 * 4).reshape(4, 4, 4).astype(np.float32)
        transposed = target_volume_model_axes(cube)
        assert transposed.shape == (4, 4, 4)
        assert transposed[3, 2, 1] == cube[1, 2, 3]
        assert transposed[1, 2, 3] == cube[3, 2, 1]

    def test_transpose_is_its_own_inverse(self):
        cube = np.random.default_rng(0).normal(size=(5, 5, 5))
        assert np.allclose(target_volume_model_axes(target_volume_model_axes(cube)), cube)

    def test_r2_target_matches_the_model_s_own_voxel_centres(self):
        """Array position (i, j, k) of the R2 target must be the sim voxel the
        model's (z, y, x) lifting associates with that position."""
        sample = FakeSample()
        inputs = to_r2_inputs(sample, r2_config(), dataset=FakeDataset())
        prob = inputs["target_prob"][0, 0]
        mass_xyz = np.asarray(sample.target_mass, dtype=np.float64) / float(
            np.asarray(sample.target_mass).sum())
        # The dominant mass sits at stored (x, y, z) = (48, 32, 32).
        # The model's (z, y, x) array position is (32, 32, 48).
        assert prob[32, 32, 48] == pytest.approx(mass_xyz[48, 32, 32], abs=1e-12)
        assert prob[48, 32, 32] == pytest.approx(mass_xyz[32, 32, 48], abs=1e-12)

    def test_gcbpu_target_matches_the_model_s_own_voxel_centres(self):
        """The shared GCBP-U adapter applies the same bridge."""
        config = GCBPUConfig(out_vox=N_VOX, image_size=IMAGE, image_channels=10,
                             width=24, fusion_channels=32, decoder_blocks=2,
                             radial_bins=8, uncertainty=True,
                             uncertainty_outputs="total_mass", lambda_proj=0.0)
        inputs = to_gcbpu_inputs(FakeSample(), FakeDataset(), config)
        prob = inputs["target_prob"][0, 0]
        sample_mass = np.asarray(FakeSample().target_mass, dtype=np.float64)
        mass_xyz = sample_mass / sample_mass.sum()
        assert prob[32, 32, 48] == pytest.approx(mass_xyz[48, 32, 32], abs=1e-12)

    def test_adapter_documents_the_transform(self):
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        assert "transpose(2, 1, 0)" in inputs["metadata"]["target_axis_transform"]


# -------------------------------------------------- full geometric consistency
class TestGeometricConsistency:
    def test_the_voxel_holding_the_mass_samples_its_own_projection(self):
        """End-to-end: a delta target at a known stored voxel; the model's
        sampling for that voxel's array position must land on the projection of
        the voxel's true world position, to within the existing R2 lattice
        offset (R2's ``_grid`` samples ``linspace(-1, 1, N)`` points, which are
        offset from the target's voxel centres by at most one lattice step at
        the cube boundary; documented, not fixed here)."""
        n = 32
        ix, iy, iz = 24, 17, 9                     # asymmetric stored (x, y, z) voxel
        w_center = np.array([(ix + 0.5) / n - 0.5,          # sim cube [-0.5, 0.5]
                             (iy + 0.5) / n - 0.5,
                             (iz + 0.5) / n - 0.5])
        basis = np.stack(CC.camera_frame("O1"))
        expected_uv = (basis @ w_center)[:2] / 0.5           # image covers the whole cube

        # the model's array position for that stored voxel is (z, y, x) = (iz, iy, ix)
        # and its sampling lattice is linspace(-1, 1, n) per axis (R2 cube units)
        lattice = np.linspace(-1.0, 1.0, n)
        p_r2 = np.array([lattice[iz], lattice[iy], lattice[ix]])   # (z, y, x) values

        rotation = basis[:, [2, 1, 0]]
        config = r2_config(vox=n, image_size=64, fov=1.0)
        lift = CameraConditionedLifting(config).eval()
        grid = lift._grid(torch.tensor(rotation, dtype=torch.float64), n, config.fov,
                          torch.float64)
        k = (iz * n + iy) * n + ix
        sampled = grid[k].numpy()
        assert np.allclose(sampled, expected_uv, atol=2.0 / (n - 1)), \
            "the model must sample the image at the projection of the voxel that holds the mass"

    def test_ingested_canonical_plane_is_not_flipped_again(self):
        sample = FakeSample()
        dataset = FakeDataset()
        planes = documented_plane_images(sample, dataset)
        assert planes.shape == (4, 5, IMAGE, IMAGE)
        raw = np.asarray(dataset.model_input(sample, "O1"))
        # The canonical tensor builder already applied the frozen x-mirror at
        # ingestion. R2 must consume the stored frame unchanged.
        assert np.allclose(planes[0], raw)
        assert not np.allclose(planes[0], raw[:, :, ::-1])
        inputs = to_r2_inputs(sample, r2_config(), dataset=dataset)
        assert inputs["metadata"]["image_transform_applied_by_adapter"] is False

    def test_model_forward_through_the_adapter_on_real_shapes(self):
        model = R2OM3D(r2_config()).eval()
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        with torch.no_grad():
            out = model(torch.as_tensor(inputs["images"]), inputs["cameras"],
                       available=torch.ones(1, 4, dtype=torch.bool),
                       band_mask=torch.as_tensor(inputs["band_mask"]))
        for key in ("prob", "log_mass", "log_sigma"):
            assert torch.isfinite(out[key]).all(), key
        assert out["prob"].shape == (1, 1, N_VOX, N_VOX, N_VOX)
        assert out["log_sigma"].shape == (1, r2_config().radial_bins + 3)

    def test_gradients_reach_the_encoder_through_the_adapter(self):
        model = R2OM3D(r2_config())
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        out = model(torch.as_tensor(inputs["images"]), inputs["cameras"],
                    available=torch.ones(1, 4, dtype=torch.bool),
                    band_mask=torch.as_tensor(inputs["band_mask"]))
        (out["log_mass"].sum() + out["prob"].log().mean()).backward()
        grad = model.encoder.stem[0].weight.grad
        assert grad is not None and torch.isfinite(grad).all()

    def test_mass_convention_is_natural_log(self):
        convention = mass_convention()
        assert "natural" in convention["target_log_mass"]
        inputs = to_r2_inputs(FakeSample(), r2_config(), dataset=FakeDataset())
        total = float(np.asarray(FakeSample().target_mass).sum())
        assert np.isclose(float(np.exp(inputs["target_log_mass"][0])), total, rtol=1e-9)


# ------------------------------------------------------------------ refusals
class TestRefusals:
    def test_wrong_image_size_is_refused(self):
        with pytest.raises(ValueError, match="image_size"):
            to_r2_inputs(FakeSample(), r2_config(image_size=128), dataset=FakeDataset())

    def test_wrong_band_count_is_refused(self):
        with pytest.raises(ValueError, match="n_bands"):
            to_r2_inputs(FakeSample(), r2_config(n_bands=3), dataset=FakeDataset())

    def test_wrong_view_count_is_refused(self):
        with pytest.raises(ValueError, match="n_views"):
            to_r2_inputs(FakeSample(), r2_config(n_views=5), dataset=FakeDataset())

    def test_wrong_vox_is_refused(self):
        with pytest.raises(ValueError, match="target shape"):
            to_r2_inputs(FakeSample(), r2_config(vox=32), dataset=FakeDataset())

    def test_non_cubic_target_is_refused(self):
        with pytest.raises(ValueError):
            target_volume_model_axes(np.zeros((2, 3, 4)))
