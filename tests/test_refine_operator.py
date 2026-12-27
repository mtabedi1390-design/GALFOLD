"""Contracts for the R1 observation operator and its adjoint.

The operator must be the one that actually generated the data, and the
adjoint must be its exact transpose — not an approximate backprojection
wearing the name. Everything here is checked in float64 where an exact
identity is being asserted.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.forward import gaussian_blur, project_volume  # noqa: E402
from galfold.refine import (  # noqa: E402
    AXES,
    NOISE_FLOOR,
    MultiViewOperator,
    ObservationOperator,
    ViewSpec,
    blur_adjoint,
    blur_batch,
    blur_batch_adjoint,
    joint_null_space_pair,
    noise_weight,
    project_volume_adjoint,
)
from galfold.synthetic import (  # noqa: E402
    build_dataset,
    gaussian_blur_numpy,
    project_volume_axes,
)

D = 8


def _volume(batch=2, d=D, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(batch, d, d, d, generator=gen, dtype=torch.float64)


def _surface(batch=2, d=D, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, d, d, generator=gen, dtype=torch.float64)


class TestAdjointness:
    """<A(X), r> == <X, A*(r)> — the definition, not an approximation."""

    @pytest.mark.parametrize("axis", AXES)
    def test_projection_adjoint_is_exact(self, axis):
        x = _volume()
        r = _surface()
        lhs = (project_volume(x, axis=axis) * r).sum()
        rhs = (x * project_volume_adjoint(r, axis, D)).sum()
        assert float(abs(lhs - rhs)) < 1e-12

    @pytest.mark.parametrize("sigma", [0.0, 0.5, 1.0, 1.5, 2.5])
    def test_blur_adjoint_is_exact(self, sigma):
        x = _surface()
        r = _surface(seed=2)
        lhs = (gaussian_blur(x, sigma) * r).sum()
        rhs = (x * blur_adjoint(r, sigma)).sum()
        assert float(abs(lhs - rhs)) < 1e-11

    def test_blur_adjoint_differs_from_blur_only_near_the_border(self):
        """Replicated padding makes the blur non-symmetric, so its adjoint is
        not the same blur — only near the border does that matter, and that is
        exactly where a projection residual is largest for an extended galaxy.

        The grid has to be wider than the kernel radius for "away from the
        border" to mean anything: sigma=1.0 truncates at radius 3, so a 32x32
        grid leaves a genuine interior.
        """
        x = torch.randn(2, 32, 32, generator=torch.Generator().manual_seed(3),
                        dtype=torch.float64)
        sigma = 1.0
        radius = 3
        naive = gaussian_blur(x, sigma)
        exact = blur_adjoint(x, sigma)
        assert float((naive - exact).abs().max()) > 1e-6
        inner = (naive[..., radius + 1:-(radius + 1), radius + 1:-(radius + 1)]
                 - exact[..., radius + 1:-(radius + 1), radius + 1:-(radius + 1)])
        assert float(inner.abs().max()) < 1e-12

    @pytest.mark.parametrize("sigmas", [(0.4, 0.9, 1.4), (1.0, 1.0, 1.0), (0.0, 1.0, 2.0)])
    def test_stacked_operator_adjoint_is_exact(self, sigmas):
        x = _volume()
        r = torch.randn(2, 3, D, D, dtype=torch.float64)
        sig = torch.tensor(sigmas, dtype=torch.float64)
        operator = MultiViewOperator(AXES, out_vox=D)
        lhs = (operator.forward_stack(x, sig) * r).sum()
        # The adjoint of view k takes that view's per-sample width.
        rhs = sum(
            (
                x
                * project_volume_adjoint(
                    blur_batch_adjoint(
                        r[:, k], sig[k].expand(x.shape[0])
                    ),
                    axis, D,
                )
            ).sum()
            for k, axis in enumerate(AXES)
        )
        assert float(abs(lhs - rhs)) < 1e-11

    def test_batched_blur_adjoint_is_exact(self):
        x = _surface(batch=3)
        r = _surface(batch=3, seed=4)
        sig = torch.tensor([0.3, 1.1, 2.0], dtype=torch.float64)
        lhs = (blur_batch(x, sig) * r).sum()
        rhs = (x * blur_batch_adjoint(r, sig)).sum()
        assert float(abs(lhs - rhs)) < 1e-11


class TestOperatorMatchesTheGenerator:
    """The operator must reproduce the synthetic pipeline, not something else."""

    @pytest.fixture(scope="class")
    @classmethod
    def dataset(cls):
        return build_dataset(n_systems=3, D=D, seed=11, noise_frac=0.0, psf_range=(1.0, 1.0))

    def test_clean_projection_matches_dataset_views(self, dataset):
        for i in range(3):
            volume = torch.as_tensor(dataset["volumes"][i], dtype=torch.float64)
            expected = project_volume_axes(dataset["volumes"][i])
            for k, axis in enumerate(AXES):
                got = ObservationOperator(ViewSpec(axis=axis), out_vox=D).forward(volume)
                assert float(np.abs(got.numpy() - expected[k]).max()) < 1e-9

    def test_psf_matches_the_numpy_generator_exactly(self, dataset):
        sigma = float(dataset["psf_sigma_px"][0])
        for i in range(3):
            volume = torch.as_tensor(dataset["volumes"][i], dtype=torch.float64)
            for k, axis in enumerate(AXES):
                got = ObservationOperator(
                    ViewSpec(axis=axis, psf_sigma_px=sigma), out_vox=D
                ).forward(volume)
                expected = gaussian_blur_numpy(dataset["clean_views"][i][k], sigma)
                assert float(np.abs(got.numpy() - expected).max()) < 1e-9

    def test_full_operator_reproduces_noise_free_observations(self):
        data = build_dataset(n_systems=2, D=D, seed=4, noise_frac=0.0, psf_range=(0.7, 1.3))
        operator = MultiViewOperator(AXES, out_vox=D)
        volumes = torch.as_tensor(data["volumes"], dtype=torch.float64)
        sigmas = torch.as_tensor(data["psf_sigma_px"], dtype=torch.float64)
        predicted = operator.forward_stack(volumes, sigmas)
        assert float((predicted - torch.as_tensor(data["images"])).abs().max()) < 1e-8

    def test_observation_noise_is_the_declared_level(self):
        data = build_dataset(n_systems=4, D=D, seed=9, noise_frac=0.1)
        operator = MultiViewOperator(AXES, out_vox=D)
        volumes = torch.as_tensor(data["volumes"], dtype=torch.float64)
        sigmas = torch.as_tensor(data["psf_sigma_px"], dtype=torch.float64)
        clean = operator.forward_stack(volumes, sigmas).numpy()
        residual = data["images"] - clean
        for i in range(4):
            expected = 0.1 * clean[i].mean()
            observed_std = residual[i].std()
            assert 0.5 * expected < observed_std < 2.0 * expected


class TestCoordinateFrame:
    """The three views must be the three axes of one frame, consistently."""

    def test_cyclic_axis_permutation_maps_the_views_exactly(self):
        """With ``W[i0,i1,i2] = V[i2,i0,i1]`` (``permute(1,2,0)``) the sums give

            M'_x[i1,i2] = Σ_i0 V[i2,i0,i1] = M_y[i2,i1] = M_y^T
            M'_y[i0,i2] = Σ_i1 V[i2,i0,i1] = M_z[i2,i0] = M_z^T
            M'_z[i0,i1] = Σ_i2 V[i2,i0,i1] = M_x[i0,i1] = M_x

        so each view of the permuted volume is an in-plane transpose of a
        cyclically shifted view of the original. Derived by hand, asserted
        here: this is the camera-frame consistency the residual depends on.
        """
        volume = torch.rand(1, D, D, D, generator=torch.Generator().manual_seed(7),
                            dtype=torch.float64)
        operator = MultiViewOperator(AXES, out_vox=D)
        base = operator.forward_stack(volume, 0.0)[0]
        moved = MultiViewOperator(AXES, out_vox=D).forward_stack(
            volume.permute(0, 2, 3, 1), 0.0
        )[0]
        assert float((moved[0] - base[1].transpose(-1, -2)).abs().max()) < 1e-12
        assert float((moved[1] - base[2].transpose(-1, -2)).abs().max()) < 1e-12
        assert float((moved[2] - base[0]).abs().max()) < 1e-12

    def test_in_plane_transpose_swaps_the_two_orthogonal_views(self):
        """Transposing the last two axes keeps the x view (up to a transpose)
        and *exchanges* the y and z views. A LOS-axis mix-up would break this."""
        volume = torch.rand(1, D, D, D, generator=torch.Generator().manual_seed(8),
                            dtype=torch.float64)
        operator = MultiViewOperator(AXES, out_vox=D)
        base = operator.forward_stack(volume, 0.0)[0]
        moved = MultiViewOperator(AXES, out_vox=D).forward_stack(
            volume.transpose(-1, -2), 0.0
        )[0]
        assert float((moved[0] - base[0].transpose(-1, -2)).abs().max()) < 1e-12
        assert float((moved[1] - base[2]).abs().max()) < 1e-12
        assert float((moved[2] - base[1]).abs().max()) < 1e-12

    def test_dataset_rotation_is_baked_into_the_volume(self):
        """The synthetic views are of the *rotated* volume; the operator adds no
        camera matrix of its own, so rotating the volume rotates the views."""
        data = build_dataset(n_systems=1, D=D, seed=21, noise_frac=0.0,
                             psf_range=(0.0, 0.0))
        volume = torch.as_tensor(data["volumes"][0], dtype=torch.float64)
        operator = MultiViewOperator(AXES, out_vox=D)
        predicted = operator.forward_stack(volume[None], 0.0)[0]
        expected = torch.as_tensor(
            project_volume_axes(data["volumes"][0]), dtype=torch.float64
        )
        assert float((predicted - expected).abs().max()) < 1e-9


class TestBatchedSemantics:
    def test_per_sample_sigmas_do_not_leak_across_the_batch(self):
        x = _surface(batch=3, seed=5)
        sig = torch.tensor([0.5, 1.0, 1.5], dtype=torch.float64)
        together = blur_batch(x, sig)
        for i in range(3):
            alone = blur_batch(x[i:i + 1], sig[i:i + 1])
            assert float((together[i] - alone[0]).abs().max()) < 1e-12

    def test_zero_sigma_is_identity(self):
        x = _surface()
        assert torch.equal(blur_batch(x, torch.zeros(2, dtype=torch.float64)), x)

    def test_sigma_matrix_accepts_documented_forms(self):
        operator = MultiViewOperator(AXES, out_vox=D)
        x = _volume()
        assert operator.forward_stack(x, 1.0).shape == (2, 3, D, D)
        assert operator.forward_stack(x, torch.tensor([1.0, 1.0])).shape == (2, 3, D, D)
        assert operator.forward_stack(x, torch.ones(2, 3)).shape == (2, 3, D, D)
        with pytest.raises(ValueError):
            operator.forward_stack(x, torch.ones(5))


class TestMasksAndWeights:
    def test_masked_view_contributes_nothing(self):
        operator = MultiViewOperator(AXES, out_vox=D, noise_fracs=(0.05, 0.05, 0.05))
        volume = _volume()
        observed = operator.forward_stack(volume, 1.0)
        mask = torch.ones(2, 3, dtype=torch.float64)
        mask[:, 1] = 0.0
        residual = operator.residuals(observed, volume, 1.0, view_mask=mask)
        assert float(residual[:, 1].abs().max()) == 0.0
        g, s = operator.backproject(residual, observed, 1.0, view_mask=mask)
        assert torch.isfinite(g).all() and torch.isfinite(s).all()
        # A perfectly predicted volume leaves no residual and full coverage.
        assert float(g.abs().max()) < 1e-9
        assert float((s > 0).float().mean()) > 0.0

    def test_all_views_masked_is_well_defined(self):
        operator = MultiViewOperator(AXES, out_vox=D)
        volume = _volume()
        observed = operator.forward_stack(volume, 1.0)
        mask = torch.zeros(2, 3, dtype=torch.float64)
        g, s = operator.backproject(
            operator.residuals(observed, volume, 1.0, view_mask=mask),
            observed, 1.0, view_mask=mask,
        )
        assert float(g.abs().max()) == 0.0 and float(s.abs().max()) == 0.0

    def test_noise_weight_penalises_noise(self):
        quiet = float(noise_weight(0.0))
        mild = float(noise_weight(0.05))
        loud = float(noise_weight(0.5))
        # Inverse-variance: cleaner views weigh more, and the noise-free view
        # is capped by the declared floor rather than diverging.
        assert quiet > mild > loud > 0.0
        assert quiet == pytest.approx(float(noise_weight(NOISE_FLOOR)))

    def test_observation_loss_zero_at_perfect_match(self):
        operator = MultiViewOperator(AXES, out_vox=D)
        volume = _volume()
        observed = operator.forward_stack(volume, 1.2)
        assert float(operator.observation_loss(volume, observed, 1.2)) < 1e-12

    def test_observation_loss_is_scale_invariant(self):
        operator = MultiViewOperator(AXES, out_vox=D)
        volume = _volume()
        observed = operator.forward_stack(volume, 1.0)
        base = float(operator.observation_loss(volume, observed * 1.0, 1.0))
        scaled = float(operator.observation_loss(volume * 3.0, observed * 3.0, 1.0))
        assert abs(base - scaled) < 1e-9


class TestValidation:
    def test_unknown_axis_rejected(self):
        with pytest.raises(ValueError):
            ViewSpec(axis="w")

    def test_negative_sigma_rejected(self):
        with pytest.raises(ValueError):
            ViewSpec(axis="z", psf_sigma_px=-1.0)
        with pytest.raises(ValueError):
            blur_batch(_surface(), torch.tensor([-1.0, 0.0]))

    def test_wrong_volume_shape_rejected(self):
        operator = MultiViewOperator(AXES, out_vox=D)
        with pytest.raises(ValueError):
            operator.forward_stack(torch.zeros(2, D, D, D + 1))
        with pytest.raises(ValueError):
            operator.forward_stack(torch.zeros(D, D, D))

    def test_observed_shape_mismatch_rejected(self):
        operator = MultiViewOperator(AXES, out_vox=D)
        with pytest.raises(ValueError):
            operator.residuals(torch.zeros(2, 2, D, D), _volume(), 1.0)


class TestJointMultiViewNullSpace:
    """A single-view permutation is not a multi-view ambiguity proof."""

    def test_pair_has_identical_projections_in_every_view(self):
        a, b, _ = joint_null_space_pair(D, seed=2, amplitude=0.5)
        operator = MultiViewOperator(AXES, out_vox=D)
        pa = operator.forward_stack(a[None], 0.0)
        pb = operator.forward_stack(b[None], 0.0)
        assert float((pa - pb).abs().max()) < 1e-12
        # also through the PSF, which cannot create or remove ambiguity
        pa_s = operator.forward_stack(a[None], 1.3)
        pb_s = operator.forward_stack(b[None], 1.3)
        assert float((pa_s - pb_s).abs().max()) < 1e-12

    def test_pair_is_non_negative_and_mass_matched(self):
        a, b, _ = joint_null_space_pair(D, seed=2, amplitude=0.5)
        assert float(a.min()) > 0 and float(b.min()) > 0
        assert abs(float(a.sum() - b.sum())) < 1e-12
        assert float(a.sum()) == pytest.approx(1.0, abs=1e-12)

    def test_pair_members_are_genuinely_different(self):
        a, b, _ = joint_null_space_pair(D, seed=2, amplitude=0.5)
        tv = 0.5 * float((a - b).abs().sum()) / float(a.sum())
        assert tv > 1e-3, f"pair is too similar to be a meaningful ambiguity (TV={tv})"

    def test_single_view_permutation_does_change_the_other_views(self):
        """Contrast case: the classical depth permutation is invariant in one
        view only, so it cannot bound multi-view ambiguity."""
        volume = _volume(batch=1)[0]
        permuted = volume.flip(-1)
        operator = MultiViewOperator(AXES, out_vox=D)
        before = operator.forward_stack(volume[None], 0.0)[0]
        after = operator.forward_stack(permuted[None], 0.0)[0]
        assert float((before[2] - after[2]).abs().max()) < 1e-9  # z-view invariant
        assert float((before[0] - after[0]).abs().max()) > 1e-3  # x-view changed
        assert float((before[1] - after[1]).abs().max()) > 1e-3  # y-view changed

    def test_construction_is_deterministic_and_rejects_bad_input(self):
        a1, b1, _ = joint_null_space_pair(D, seed=7)
        a2, b2, _ = joint_null_space_pair(D, seed=7)
        assert torch.equal(a1, a2) and torch.equal(b1, b2)
        with pytest.raises(ValueError):
            joint_null_space_pair(2)
        with pytest.raises(ValueError):
            joint_null_space_pair(D, amplitude=1.0)


class TestDifferentiability:
    def test_gradients_flow_and_are_finite(self):
        volume = torch.rand(2, D, D, D, dtype=torch.float64, requires_grad=True)
        observed = torch.rand(2, 3, D, D, dtype=torch.float64)
        operator = MultiViewOperator(AXES, out_vox=D)
        operator.observation_loss(volume, observed, 1.0).backward()
        assert volume.grad is not None
        assert bool(torch.isfinite(volume.grad).all())
        assert float(volume.grad.abs().max()) > 0
