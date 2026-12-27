"""Regression tests for GCBP-U: geometry, mass accounting, and inference path.

These tests exist to catch the failure modes that make a 3D reconstruction
look plausible while being wrong: a non-SO(3) camera, a transposed rotation, a
projection that loses mass, a probability map compared against mass units, a
target leaking into inference, and an "unavailable" view that still influences
the prediction.
"""

from __future__ import annotations

import inspect
import math

import pytest

# torch is an optional extra (``.[torch]``); CI installs the package without it,
# so this module must skip rather than fail collection.
torch = pytest.importorskip("torch", reason="torch not installed (extra: torch)")

from galfold.gcbpu import (  # noqa: E402
    CameraView,
    Decoder3D,
    GCBPUConfig,
    GCBPUModel,
    gcbp_objective,
    mass_centres,
    mass_log_normal_nll,
    project_mass,
    project_world_to_image,
    projection_loss,
    rotate_volume_into_camera,
    shape_loss,
    voxel_centres,
)

I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
RZ90 = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))


def _tiny_model(uncertainty=True, out_vox=8, image_size=8):
    cfg = GCBPUConfig(
        out_vox=out_vox,
        image_size=image_size,
        width=8,
        fusion_channels=8,
        decoder_blocks=1,
        radial_bins=4,
        uncertainty=uncertainty,
    )
    return GCBPUModel(cfg).eval(), cfg


def _tiny_batch(b=2, k=2, size=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(b, k, 1, size, size, generator=g)
    cams = [CameraView(), CameraView(rotation=RZ90)]
    return images, cams


class TestCameraView:
    def test_identity_is_valid(self):
        cam = CameraView()
        r = torch.as_tensor(cam.rotation, dtype=torch.float64)
        assert torch.allclose(r @ r.T, torch.eye(3, dtype=torch.float64))
        assert float(torch.linalg.det(r)) == pytest.approx(1.0)

    def test_accepts_proper_rotation(self):
        cam = CameraView(rotation=RZ90)
        assert abs(float(torch.linalg.det(torch.as_tensor(cam.rotation, dtype=torch.float64))) - 1.0) < 1e-9

    def test_rejects_non_orthonormal(self):
        with pytest.raises(ValueError, match="orthonormal"):
            CameraView(rotation=((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))

    def test_rejects_reflection(self):
        # A reflection is a legitimate detector convention, but it must be
        # declared through parity, never smuggled in as a "rotation".
        with pytest.raises(ValueError, match="proper rotation"):
            CameraView(rotation=((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))

    def test_rejects_bad_shape(self):
        with pytest.raises(ValueError, match="3x3"):
            CameraView(rotation=((1.0, 0.0), (0.0, 1.0)))

    @pytest.mark.parametrize("field,value", [("fov", 0.0), ("fov", -1.0), ("image_size", 0)])
    def test_rejects_non_positive_scalars(self, field, value):
        with pytest.raises(ValueError):
            CameraView(**{field: value})

    @pytest.mark.parametrize("field,value", [("parity", 0), ("parity", 2), ("depth_sign", 0), ("depth_sign", -2)])
    def test_rejects_bad_discrete(self, field, value):
        with pytest.raises(ValueError):
            CameraView(**{field: value})

    def test_to_dict_roundtrip(self):
        cam = CameraView(rotation=RZ90, translation=(0.1, 0.2, 0.3), fov=0.8, image_size=16, parity=-1)
        d = cam.to_dict()
        assert CameraView(**d) == cam


class TestImageProjection:
    def test_centre_maps_to_origin(self):
        uv, depth = project_world_to_image(torch.zeros(1, 3), CameraView())
        assert torch.allclose(uv, torch.zeros(1, 2), atol=1e-7)
        assert torch.allclose(depth, torch.zeros(1), atol=1e-7)

    def test_parity_flips_only_v(self):
        p = torch.tensor([[0.25, 0.25, 0.0]])
        uv_pos, _ = project_world_to_image(p, CameraView(parity=1))
        uv_neg, _ = project_world_to_image(p, CameraView(parity=-1))
        assert torch.allclose(uv_pos[..., 0], uv_neg[..., 0])
        assert torch.allclose(uv_pos[..., 1], -uv_neg[..., 1])

    def test_depth_sign_flips_only_depth(self):
        p = torch.tensor([[0.1, 0.2, 0.3]])
        uv_a, d_a = project_world_to_image(p, CameraView(depth_sign=1))
        uv_b, d_b = project_world_to_image(p, CameraView(depth_sign=-1))
        assert torch.allclose(uv_a, uv_b)
        assert torch.allclose(d_a, -d_b)

    def test_rotation_moves_sampling_coordinate(self):
        p = torch.tensor([[0.25, 0.0, 0.0]])
        uv_id, _ = project_world_to_image(p, CameraView())
        uv_rz, _ = project_world_to_image(p, CameraView(rotation=RZ90))
        # 90 deg about z sends world +x onto +y, so u must become v.
        assert uv_id[0, 1].abs() < 1e-7
        assert uv_rz[0, 0].abs() < 1e-7
        assert uv_rz[0, 1] == pytest.approx(uv_id[0, 0].item())

    def test_outside_fov_is_not_clamped(self):
        # A clamped coordinate is indistinguishable from an observed one; the
        # projection must report |uv| > 1 so the sampler can mask it.
        uv, _ = project_world_to_image(torch.tensor([[0.4, 0.0, 0.0]]), CameraView(fov=0.4))
        assert float(uv.abs().max()) > 1.0

    def test_translation_shifts_coordinate(self):
        uv_a, _ = project_world_to_image(torch.zeros(1, 3), CameraView())
        uv_b, _ = project_world_to_image(torch.zeros(1, 3), CameraView(translation=(0.25, 0.0, 0.0)))
        assert uv_b[0, 0] == pytest.approx(uv_a[0, 0].item() + 0.5)


class TestMassProjection:
    def _volume(self, d=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        v = torch.rand(2, 1, d, d, d, generator=g)
        return v / v.sum()

    def test_identity_camera_conserves_mass(self):
        vol = self._volume()
        out = project_mass(vol, CameraView())
        rel = (out["retained_mass"] - out["input_mass"]).abs() / out["input_mass"]
        assert float(rel.max()) < 1e-5

    def test_quarter_turn_conserves_mass(self):
        vol = self._volume()
        out = project_mass(vol, CameraView(rotation=RZ90))
        rel = (out["retained_mass"] - out["input_mass"]).abs() / out["input_mass"]
        assert float(rel.max()) < 1e-5

    def _rot_z(self, degrees):
        a = math.radians(degrees)
        return CameraView(
            rotation=(
                (math.cos(a), -math.sin(a), 0.0),
                (math.sin(a), math.cos(a), 0.0),
                (0.0, 0.0, 1.0),
            )
        )

    def test_resampling_conserves_mass_on_the_enlarged_grid(self):
        # The operator samples a box large enough to contain the rotated cube,
        # so mass is conserved before the field-of-view crop.
        vol = self._volume()
        out = project_mass(vol, self._rot_z(11.25))
        rel = (out["on_grid_mass"] - out["input_mass"]).abs() / out["input_mass"]
        assert float(rel.max()) < 1e-3

    def test_fov_crop_loses_mass_for_oblique_cameras(self):
        # A rotated cube's corners fall outside the central FOV box. This is a
        # real observational truncation, reported rather than silently dropped.
        # Measured retention at D=16: 0.961 (5 deg), 0.921 (11.25 deg),
        # 0.820 (45 deg). These are recorded figures, not a hope.
        vol = self._volume()
        out = project_mass(vol, self._rot_z(45.0))
        retained = float(out["retained_mass"][0])
        total = float(out["input_mass"][0])
        assert retained < total
        assert 0.75 < retained / total < 0.90

    def test_retention_degrades_monotonically_with_obliquity(self):
        vol = self._volume()
        ratios = [float(project_mass(vol, self._rot_z(d))["retained_mass"][0]) for d in (0.0, 5.0, 11.25, 45.0)]
        assert all(a >= b - 1e-6 for a, b in zip(ratios, ratios[1:])), ratios

    def test_axis_aligned_retains_everything(self):
        vol = self._volume()
        out = project_mass(vol, CameraView())
        rel = (out["retained_mass"] - out["input_mass"]).abs() / out["input_mass"]
        assert float(rel.max()) < 1e-5

    def test_identity_rotation_is_identity_resampling(self):
        vol = self._volume()
        rot = rotate_volume_into_camera(vol, CameraView())
        assert torch.allclose(rot, vol, atol=1e-5)

    def test_projection_output_is_mass_not_probability(self):
        vol = self._volume() * 7.0
        out = project_mass(vol, CameraView())
        assert float(out["image"].sum()) == pytest.approx(float(vol.sum()), rel=1e-5)
        assert float(out["image"].sum()) != pytest.approx(1.0, rel=1e-3)

    def test_out_px_mismatch_is_refused(self):
        with pytest.raises(ValueError, match="silently change the physical scale"):
            project_mass(self._volume(d=8), CameraView(), out_px=16)

    def test_mass_centres_matches_manual(self):
        prob = torch.zeros(1, 1, 4, 4, 4)
        prob[0, 0, 0, 0, 0] = 1.0
        centres = voxel_centres(4)
        expected = centres[0]
        assert torch.allclose(mass_centres(prob)[0], expected, atol=1e-6)


class TestModelContracts:
    def test_config_validation(self):
        with pytest.raises(ValueError):
            GCBPUConfig(out_vox=0).validate()
        with pytest.raises(ValueError):
            GCBPUConfig(lambda_proj=-1.0).validate()

    def test_output_shapes_and_normalisation(self):
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        with torch.no_grad():
            out = model(images, cams)
        assert out["prob"].shape == (2, 1, cfg.out_vox, cfg.out_vox, cfg.out_vox)
        sums = out["prob"].sum(dim=(1, 2, 3, 4))
        assert torch.allclose(sums, torch.ones(2), atol=1e-5)
        assert out["log_mass"].shape == (2,)
        assert out["log_sigma"].shape == (2, cfg.radial_bins + 3)

    def test_net_variant_has_no_uncertainty_head(self):
        model, _ = _tiny_model(uncertainty=False)
        pnet = model.head_parameter_counts()
        assert pnet["uncertainty_head"] == 0 and "total" in pnet
        u_model, _ = _tiny_model(uncertainty=True)
        assert u_model.head_parameter_counts()["uncertainty_head"] > 0
        assert u_model.parameter_count() > model.parameter_count()

    def test_no_target_in_inference_signature(self):
        sig = inspect.signature(GCBPUModel.forward)
        assert set(sig.parameters) == {"self", "images", "cameras", "available"}
        for bad in ("target", "target_prob", "y", "label", "truth"):
            assert bad not in sig.parameters

    def test_missing_view_is_ignored(self):
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        avail = torch.tensor([[True, False], [True, False]])
        with torch.no_grad():
            a = model(images, cams, available=avail)
            images2 = images.clone()
            images2[:, 1] = torch.rand_like(images2[:, 1])  # trash the absent view
            b = model(images2, cams, available=avail)
        assert torch.allclose(a["prob"], b["prob"], atol=1e-6)
        assert torch.allclose(a["log_mass"], b["log_mass"], atol=1e-6)
        assert float(a["coverage"][0, 1]) == 0.0

    def test_geometry_changes_the_prediction(self):
        # Swapping image content without swapping cameras must change the
        # output: that is the observable proof that geometry conditions the
        # features rather than the view index doing the work.
        model, cfg = _tiny_model()
        # Break the zero-initialised decoder so the spatial field can respond;
        # at init every volume is uniform by design.
        torch.nn.init.normal_(model.decoder.out.weight, std=0.1)
        images, cams = _tiny_batch(size=cfg.image_size)
        with torch.no_grad():
            a = model(images, cams[:2])
            b = model(images[:, [1, 0]], cams[:2])
        assert not torch.allclose(a["prob"], b["prob"], atol=1e-5)

    def test_view_permutation_with_matched_cameras_is_invariant(self):
        # Permuting views *and* their cameras must not change the prediction:
        # fusion sums per-view projections, so the model cannot key off order.
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        perm = [1, 0]
        with torch.no_grad():
            a = model(images, cams)
            b = model(images[:, perm], [cams[i] for i in perm])
        assert torch.allclose(a["prob"], b["prob"], atol=1e-6)
        assert torch.allclose(a["log_mass"], b["log_mass"], atol=1e-6)

    def test_camera_count_mismatch_is_refused(self):
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        with pytest.raises(ValueError, match="refusing to guess"):
            model(images, cams[:1])

    def test_wrong_image_size_is_refused(self):
        model, _ = _tiny_model(image_size=8)
        images, cams = _tiny_batch(size=16)
        with pytest.raises(ValueError, match="No silent resize"):
            model(images, cams)

    def test_deterministic_in_eval(self):
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        with torch.no_grad():
            a = model(images, cams)
            b = model(images, cams)
        assert torch.equal(a["prob"], b["prob"])

    def test_gradients_reach_every_trainable_head(self):
        model, cfg = _tiny_model()
        torch.nn.init.normal_(model.decoder.out.weight, std=0.1)
        model.train()
        images, cams = _tiny_batch(size=cfg.image_size)
        out = model(images, cams)
        # prob.sum() is identically 1, so it has zero gradient by construction;
        # use a real target-dependent loss instead.
        target = torch.full_like(out["prob"], 1.0 / out["prob"][0].numel())
        loss = ((out["prob"] - target) ** 2).sum() + out["log_mass"].sum() + out["log_sigma"].sum()
        loss.backward()
        heads = {
            "encoder": model.encoder,
            "decoder": model.decoder,
            "mass_head": model.mass_head,
            "uncertainty_head": model.uncertainty_head,
        }
        for name, module in heads.items():
            assert any(p.grad is not None and torch.any(p.grad != 0) for p in module.parameters()), name

    def test_volumes_are_mass_units(self):
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        with torch.no_grad():
            out = model(images, cams)
        vol = model.volumes(out["prob"], out["log_mass"])
        assert torch.allclose(vol.sum(dim=(1, 2, 3, 4)), torch.exp(out["log_mass"]), rtol=1e-5)

    def test_zero_init_decoder_is_uniform_at_init(self):
        cfg = GCBPUConfig(out_vox=8, image_size=8, width=8, fusion_channels=8, decoder_blocks=1, radial_bins=4)
        model = GCBPUModel(cfg).eval()
        images, cams = _tiny_batch(size=8)
        with torch.no_grad():
            out = model(images, cams)
        expected = torch.full_like(out["prob"], 1.0 / (8 ** 3))
        assert torch.allclose(out["prob"], expected, atol=1e-6)


class TestObjective:
    def test_shape_loss_zero_for_identical(self):
        p = torch.full((2, 1, 4, 4, 4), 1.0 / 64)
        assert float(shape_loss(p, p)) == pytest.approx(0.0, abs=1e-7)

    def test_shape_loss_rejects_mass_units(self):
        p = torch.full((2, 1, 4, 4, 4), 1.0 / 64)
        target = torch.full((2, 1, 4, 4, 4), 5.0)  # mass units, not a distribution
        with pytest.raises(ValueError, match="unit-sum"):
            shape_loss(p, target)

    def test_shape_loss_max_for_disjoint(self):
        p = torch.zeros(1, 1, 2, 1, 1)
        t = torch.zeros(1, 1, 2, 1, 1)
        p[0, 0, 0, 0, 0] = 1.0
        t[0, 0, 1, 0, 0] = 1.0
        assert float(shape_loss(p, t)) == pytest.approx(1.0)

    def test_mass_nll_prefers_correct_prediction(self):
        true = torch.zeros(3)
        good = mass_log_normal_nll(torch.zeros(3), true, torch.full((3,), -3.0))
        bad = mass_log_normal_nll(torch.full((3,), 2.0), true, torch.full((3,), -3.0))
        assert float(good) < float(bad)

    def test_mass_nll_penalises_overconfidence_when_wrong(self):
        true = torch.zeros(1)
        confident = mass_log_normal_nll(torch.tensor([2.0]), true, torch.tensor([-6.0]))
        humble = mass_log_normal_nll(torch.tensor([2.0]), true, torch.tensor([0.0]))
        assert float(confident) > float(humble)

    def test_projection_loss_rejects_empty_image(self):
        vol = torch.rand(1, 1, 8, 8, 8)
        with pytest.raises(ValueError, match="positive total mass"):
            projection_loss(vol, torch.zeros(1, 8, 8), CameraView())

    def test_projection_loss_zero_when_consistent(self):
        vol = torch.rand(1, 1, 8, 8, 8)
        img = project_mass(vol, CameraView())["image"].squeeze(1)
        out = projection_loss(vol, img, CameraView())
        assert float(out["loss"]) < 1e-12

    def test_objective_components_sum(self):
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        target_prob = torch.full((2, 1, 8, 8, 8), 1.0 / 512)
        target_log_mass = torch.zeros(2)
        out = model(images, cams)
        vol = model.volumes(out["prob"], out["log_mass"])
        obs = [project_mass(vol, c)["image"].squeeze(1) for c in cams]
        parts = gcbp_objective(out, target_prob, target_log_mass, obs, cams, cfg)
        expected = parts["shape"] + cfg.lambda_mass * parts["mass"] + cfg.lambda_proj * parts["projection"]
        assert float(parts["total"]) == pytest.approx(float(expected), rel=1e-6)

    def test_objective_backpropagates(self):
        model, cfg = _tiny_model()
        model.train()
        images, cams = _tiny_batch(size=cfg.image_size)
        out = model(images, cams)
        vol = model.volumes(out["prob"], out["log_mass"])
        obs = [project_mass(vol.detach(), c)["image"].squeeze(1) for c in cams]
        parts = gcbp_objective(
            out, torch.full((2, 1, 8, 8, 8), 1.0 / 512), torch.zeros(2), obs, cams, cfg
        )
        parts["total"].backward()
        assert any(p.grad is not None for p in model.parameters())

    def test_objective_requires_cameras_for_projection(self):
        model, cfg = _tiny_model()
        images, cams = _tiny_batch(size=cfg.image_size)
        out = model(images, cams)
        obs = [torch.ones(2, 8, 8)]
        with pytest.raises(ValueError, match="needs the camera"):
            gcbp_objective(out, torch.full((2, 1, 8, 8, 8), 1.0 / 512), torch.zeros(2), obs, None, cfg)
