"""Tests for the canonical-tensor -> GCBP-U adapter.

These tests pin the three things that can silently ruin a reconstruction while every
tensor still looks fine: the parity of the plane the model samples, the camera basis,
and the mass convention that turns a unit-sum distribution into ``Msun`` per voxel.
"""

from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

torch = pytest.importorskip("torch")  # torch is an optional extra; the CI torch job runs this

from galfold import cohort_contract as CC  # noqa: E402
from galfold.canonical_adapter import (  # noqa: E402
    camera_views,
    documented_plane_images,
    mass_convention,
    to_gcbpu_inputs,
    undo_delivered_plane,
)
from galfold.gcbpu import (  # noqa: E402
    CameraConditionedSampler,
    GCBPUConfig,
    GCBPUModel,
    project_world_to_image,
)

N_VOX = 64
IMAGE = 100
CHANNELS = 2 * len(CC.BANDS)


class FakeSample:
    def __init__(self, galaxy_id=8, partition="train", mass_total=4.0e10,
                 shape=(N_VOX, N_VOX, N_VOX), n_genuine=1000, n_in=900):
        rng = np.random.default_rng(0)
        volume = rng.random(shape).astype(np.float64)
        self.target_mass = (volume / volume.sum() * mass_total).astype(np.float32)
        self.galaxy_id = galaxy_id
        self.partition = partition
        self.snapshot = 99
        self.input_images = {v: np.zeros((len(CC.BANDS), IMAGE, IMAGE), dtype=np.float32)
                             for v in CC.VIEWS}
        self.metadata = {
            "partition": partition,
            "populations": {"n_particles_total": n_genuine + 10, "n_genuine": n_genuine,
                            "n_wind": 10, "genuine_mass_msun": float(self.target_mass.sum()) / 0.97},
            "target_diagnostics": {
                "in_domain_mass_msun": float(self.target_mass.sum()),
                "out_of_domain_mass_msun": float(self.target_mass.sum()) * 0.03 / 0.97,
                "out_of_domain_fraction": 0.03,
                "n_particles_in_domain": n_in,
                "n_particles_out_of_domain": n_genuine - n_in,
            },
        }


class FakeDataset:
    """Stands in for ``CanonicalDataset``: returns the stored plane unchanged."""

    def model_input(self, sample, view):
        return sample.input_images[view]


def canonical_config():
    """The Version-1 configuration, including the projection term switched off."""
    return GCBPUConfig(out_vox=N_VOX, image_size=IMAGE, image_channels=CHANNELS,
                       lambda_proj=0.0)


# ----------------------------------------------------------------- geometry
def test_camera_views_come_from_the_contract_basis():
    cams = camera_views(image_size=IMAGE)
    assert len(cams) == 5
    for cam, view in zip(cams, CC.VIEWS):
        r = np.asarray(cam.rotation)
        assert np.allclose(r, np.asarray(CC.camera_frame(view)))
        assert np.isclose(np.linalg.det(r), 1.0, atol=1e-9)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9)
        assert cam.image_size == IMAGE and cam.fov == 1.0
        assert cam.parity == 1 and cam.depth_sign == 1


def test_field_of_view_maps_the_cube_onto_the_image_edges():
    cam = camera_views(image_size=IMAGE)[0]
    pixel_x = np.asarray(CC.camera_frame(CC.VIEWS[0]))[0]
    # 40 kpc (half the cube) along the pixel-x axis must land exactly on the image edge
    uv, _ = project_world_to_image(
        torch.tensor((0.5 * pixel_x)[None, :], dtype=torch.float64), cam)
    assert np.isclose(float(uv[0, 0]), 1.0, atol=1e-12)
    uv_y, _ = project_world_to_image(
        torch.tensor((0.5 * np.asarray(CC.camera_frame(CC.VIEWS[0]))[1])[None, :],
                     dtype=torch.float64), cam)
    assert np.isclose(float(uv_y[0, 1]), 1.0, atol=1e-12)


def test_documented_plane_geometry_is_recovered_after_one_flip():
    """The decisive check: sample an image that encodes its own column index.

    With the delivered plane undone exactly once, the feature sampled at a voxel whose
    ``pixel_x`` is ``u`` must equal the documented-frame column of ``u``. Without the
    flip it equals the mirrored column, which is the double-reflection failure mode.
    """
    columns = np.broadcast_to(np.arange(IMAGE, dtype=np.float64)[None, :],
                              (IMAGE, IMAGE)).copy()
    delivered = np.ascontiguousarray(columns[:, ::-1])   # what the dataset stores
    documented = undo_delivered_plane(delivered)         # what the model must see
    assert np.allclose(documented, columns)

    cam = camera_views(image_size=IMAGE)[0]
    points = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [-0.35, 0.0, 0.0]],
                          dtype=torch.float64)
    uv, _ = project_world_to_image(points, cam)
    sampler = CameraConditionedSampler()

    def sample(plane):
        feats = torch.tensor(plane[None, None], dtype=torch.float32)
        out, _ = sampler(feats, uv[None].float())
        return out[0, 0].numpy()

    got = sample(documented)
    expected = (uv[:, 0].numpy() + 1.0) / 2.0 * IMAGE - 0.5
    assert np.allclose(got, expected, atol=0.5)
    mirrored_got = sample(delivered)
    assert np.allclose(mirrored_got, (IMAGE - 1) - expected, atol=0.5)
    assert not np.allclose(got, mirrored_got)


def test_undo_is_an_involution_and_touches_only_columns():
    cube = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    once = undo_delivered_plane(cube)
    twice = undo_delivered_plane(once)
    assert np.array_equal(twice, cube)
    assert np.array_equal(once, np.flip(cube, axis=-1))
    assert np.array_equal(once[..., 0], cube[..., -1])


def test_documented_plane_images_flips_each_view_once():
    sample = FakeSample()
    for i, view in enumerate(CC.VIEWS):
        plane = np.zeros((len(CC.BANDS), IMAGE, IMAGE), dtype=np.float32)
        plane[:, :, 0] = i + 1.0                     # marker at column 0
        sample.input_images[view] = plane
    out = documented_plane_images(sample, FakeDataset())
    assert out.shape == (5, len(CC.BANDS), IMAGE, IMAGE)
    for i, view in enumerate(CC.VIEWS):
        assert np.allclose(out[i][:, :, -1], i + 1.0)   # marker moved to the last column
        assert np.allclose(out[i][:, :, 0], 0.0)


# -------------------------------------------------------------------- targets
def test_adapter_outputs_match_the_model_contract():
    sample = FakeSample()
    config = canonical_config()
    inputs = to_gcbpu_inputs(sample, FakeDataset(), config)
    assert inputs["images"].shape == (1, 5, CHANNELS, IMAGE, IMAGE)
    assert inputs["images"].dtype == np.float32
    assert len(inputs["cameras"]) == 5 and inputs["available"].all()
    prob = inputs["target_prob"]
    assert prob.shape == (1, 1, N_VOX, N_VOX, N_VOX)
    assert np.isclose(prob.sum(), 1.0, atol=1e-9)
    mass = float(np.asarray(sample.target_mass, dtype=np.float64).sum())
    assert np.isclose(float(np.exp(inputs["target_log_mass"][0])), mass, rtol=1e-9)
    meta = inputs["metadata"]
    assert meta["galaxy_id"] == 8 and meta["partition"] == "train"
    assert meta["n_particles_in_domain"] == 900
    assert abs(meta["out_of_domain_fraction"] - 0.03) < 1e-2
    assert meta["view_contract"] == CC.VIEW_CONTRACT_VERSION


def test_mass_convention_is_natural_log_and_volumes_invert_it():
    sample = FakeSample()
    config = canonical_config()
    inputs = to_gcbpu_inputs(sample, FakeDataset(), config)
    prob = torch.tensor(inputs["target_prob"], dtype=torch.float64)
    log_mass = torch.tensor(inputs["target_log_mass"], dtype=torch.float64)
    mass_volume = prob * torch.exp(log_mass).reshape(-1, 1, 1, 1, 1)
    assert np.isclose(float(mass_volume.sum()), float(sample.target_mass.sum()), rtol=1e-9)
    # the legacy pilot convention would be wrong by a large factor here
    legacy = float(10.0 ** float(inputs["target_log_mass"][0]))
    assert not math.isclose(legacy, float(sample.target_mass.sum()), rel_tol=1e-3)
    assert mass_convention()["not_log10"].startswith("the legacy pilot")


def test_adapter_refuses_configurations_that_do_not_describe_the_target():
    sample = FakeSample()
    with pytest.raises(ValueError, match="out_vox"):
        to_gcbpu_inputs(sample, FakeDataset(), GCBPUConfig(out_vox=32, image_size=IMAGE,
                                                           image_channels=CHANNELS,
                                                           lambda_proj=0.0))
    with pytest.raises(ValueError, match="image_size"):
        to_gcbpu_inputs(sample, FakeDataset(), GCBPUConfig(out_vox=N_VOX, image_size=64,
                                                           image_channels=CHANNELS,
                                                           lambda_proj=0.0))
    with pytest.raises(ValueError, match="image_channels"):
        to_gcbpu_inputs(sample, FakeDataset(), GCBPUConfig(out_vox=N_VOX, image_size=IMAGE,
                                                           image_channels=5,
                                                           lambda_proj=0.0))
    empty = FakeSample()
    empty.target_mass[:] = 0.0
    with pytest.raises(ValueError, match="zero in-domain mass"):
        to_gcbpu_inputs(empty, FakeDataset(), canonical_config())
    with pytest.raises(ValueError, match="view_order"):
        camera_views(image_size=IMAGE, view_order=("O1", "O2"))


def test_a_positive_projection_weight_is_refused_by_default():
    """The projection operator is unverified, so the adapter must not silently allow it."""
    sample = FakeSample()
    unguarded = GCBPUConfig(out_vox=N_VOX, image_size=IMAGE, image_channels=CHANNELS)
    assert unguarded.lambda_proj > 0          # the shipped default is unsafe for Version 1
    with pytest.raises(ValueError, match="unverified"):
        to_gcbpu_inputs(sample, FakeDataset(), unguarded)
    inputs = to_gcbpu_inputs(sample, FakeDataset(), unguarded,
                             allow_unverified_projection_loss=True)
    assert inputs["images"].shape[1] == 5


# ---------------------------------------------------------------- integration
def test_model_forward_accepts_the_adapter_and_output_is_nonnegative_mass():
    sample = FakeSample()
    config = canonical_config()
    inputs = to_gcbpu_inputs(sample, FakeDataset(), config)
    model = GCBPUModel(config)
    out = model(torch.tensor(inputs["images"]), inputs["cameras"],
                torch.tensor(inputs["available"]))
    prob = out["prob"]
    assert prob.shape == (1, 1, N_VOX, N_VOX, N_VOX)
    assert torch.all(prob >= 0) and torch.isfinite(out["log_mass"]).all()
    assert np.isclose(float(prob.detach().sum()), 1.0, atol=1e-4)
    volume = model.volumes(prob, out["log_mass"])
    assert torch.all(volume >= 0)
    assert np.isclose(float(volume.detach().sum()),
                      math.exp(float(out["log_mass"][0].detach())), rtol=1e-5)
    # the inference path cannot see the target
    assert "target" not in " ".join(inspect.signature(model.forward).parameters)


def test_objective_without_observed_images_has_no_projection_term():
    sample = FakeSample()
    config = canonical_config()
    inputs = to_gcbpu_inputs(sample, FakeDataset(), config)
    model = GCBPUModel(config)
    out = model(torch.tensor(inputs["images"]), inputs["cameras"])
    from galfold.gcbpu import gcbp_objective
    losses = gcbp_objective(out, torch.tensor(inputs["target_prob"], dtype=torch.float32),
                            torch.tensor(inputs["target_log_mass"], dtype=torch.float32),
                            config=config)
    assert "projection" not in losses
    assert torch.isfinite(losses["total"])


def test_objective_backpropagates_finite_gradients_through_the_adapter():
    """Gradients must flow from the canonical target back into every parameter.

    This is a gradient check, not an optimisation step: no optimizer is constructed and
    no weight is updated. It is the only evidence available this mission that the
    canonical -> model -> loss path is differentiable end to end.
    """
    sample = FakeSample()
    config = canonical_config()
    inputs = to_gcbpu_inputs(sample, FakeDataset(), config)
    model = GCBPUModel(config)
    out = model(torch.tensor(inputs["images"]), inputs["cameras"],
                torch.tensor(inputs["available"]))
    from galfold.gcbpu import gcbp_objective
    losses = gcbp_objective(out, torch.tensor(inputs["target_prob"], dtype=torch.float32),
                            torch.tensor(inputs["target_log_mass"], dtype=torch.float32),
                            config=config)
    losses["total"].backward()
    grads = [(name, p.grad) for name, p in model.named_parameters()]
    assert grads, "model exposed no parameters"
    missing = [name for name, g in grads if g is None]
    assert not missing, f"parameters received no gradient: {missing[:5]}"
    assert all(torch.isfinite(g).all() for _, g in grads)
    total_norm = float(torch.sqrt(sum((g ** 2).sum() for _, g in grads)))
    assert total_norm > 0
    assert model.training, "backward must not silently switch the model to eval"
