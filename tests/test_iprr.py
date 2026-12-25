"""Contracts for GALFOLD-R1 (IPRR): constraints, sharing, and anti-shortcut.

These tests are deliberately adversarial about one thing: whether the
refiner actually consumes the multi-view geometric evidence, rather than
merely producing a plausible-looking volume. A decreasing projection loss is
not accepted as evidence anywhere here.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.models.iprr import (  # noqa: E402
    IPRRConfig,
    IPRRModel,
    RefinerNet,
    r1_parameter_counts,
)
from galfold.models.multiview_cvae3d import MultiviewCVAE3D, MultiviewConfig  # noqa: E402
from galfold.refine import AXES, MultiViewOperator, joint_null_space_pair  # noqa: E402
from galfold.r1_training import (  # noqa: E402
    R1TrainConfig,
    prepare_r1_tensors,
    train_refiner,
)
from galfold.synthetic import build_dataset, split_ids  # noqa: E402

D = 8


def tiny_vae(seed: int = 0) -> MultiviewCVAE3D:
    torch.manual_seed(seed)
    return MultiviewCVAE3D(
        MultiviewConfig(
            out_vox=D, decoder_coarse=2, latent=4, feat_dim=8,
            encoder_channels=(8, 8), decoder_base=2, head_hidden=8,
            summary_n=2, seed=seed,
        )
    )


@pytest.fixture(scope="module")
def tensors():
    data = build_dataset(n_systems=8, D=D, seed=3)
    splits = split_ids(data["system_ids"], seed=3)
    return prepare_r1_tensors(data, splits)


@pytest.fixture()
def model():
    return IPRRModel(tiny_vae(), IPRRConfig(iterations=2, channels=8, blocks=1))


@pytest.fixture()
def operator():
    return MultiViewOperator(AXES, out_vox=D, noise_fracs=(0.05, 0.05, 0.05))


def make_refiner_nonzero(model: IPRRModel, scale: float = 1e-3) -> None:
    """The output layer is zero-initialised; give it something to do."""
    with torch.no_grad():
        model.refiner.out_conv.weight.normal_(0.0, scale)
        model.refiner.out_conv.bias.fill_(scale)


class TestConfig:
    def test_defaults_are_two_iterations(self):
        assert IPRRConfig().iterations == 2

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"iterations": 0},
            {"iterations": 99},
            {"channels": 0},
            {"blocks": 0},
            {"gamma": 0.0},
            {"gamma": 5.0},
        ],
    )
    def test_invalid_config_rejected(self, kwargs):
        with pytest.raises(ValueError):
            IPRRConfig(**kwargs).validate()

    def test_model_uses_validated_config(self):
        with pytest.raises(ValueError):
            IPRRModel(tiny_vae(), IPRRConfig(iterations=0))


class TestInitialiserIsPreserved:
    def test_initialiser_parameters_are_frozen(self, model):
        assert all(not p.requires_grad for p in model.initializer.parameters())
        assert model.trainable_parameter_count() == model.refiner_parameter_count()

    def test_training_the_refiner_never_moves_the_initialiser(self, model, operator, tensors):
        before = [p.detach().clone() for p in model.initializer.parameters()]
        train_refiner(
            model, tensors["train"], operator,
            R1TrainConfig(steps=2, batch_size=4, lr=1e-2, seed=0),
        )
        after = [p.detach() for p in model.initializer.parameters()]
        assert all(torch.equal(a, b) for a, b in zip(before, after))

    def test_initialiser_stays_in_eval_mode(self, model):
        model.train()
        assert not model.initializer.training

    def test_posterior_path_is_never_used(self, model, operator, tensors):
        """q(z|x,target) must be unreachable from R1's inference."""

        def explode(*args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("posterior path used: target information leaked")

        model.initializer.posterior = explode  # type: ignore[assignment]
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        assert out["prob"].shape[1] == D ** 3

    def test_no_interface_can_carry_target_information(self):
        for fn in (
            IPRRModel.forward, IPRRModel.refine, IPRRModel.initial_state,
            RefinerNet.forward,
        ):
            params = set(inspect.signature(fn).parameters)
            assert not any("target" in name for name in params), (
                f"{fn.__qualname__} exposes target information: {params}"
            )


class TestLoopContracts:
    def test_first_update_is_zero_at_initialisation(self, model, operator, tensors):
        """Zero-initialised output layer: R1 starts as the baseline."""
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        p0, p1 = out["prob_history"][0], out["prob_history"][1]
        assert float((p1 - p0).abs().max()) < 1e-6

    def test_a_trained_refiner_actually_moves_mass(self, model, operator, tensors):
        make_refiner_nonzero(model)
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        assert float((out["prob_history"][1] - out["prob_history"][0]).abs().sum()) > 0

    def test_update_is_bounded_by_gamma(self, model, operator, tensors):
        make_refiner_nonzero(model, scale=10.0)  # saturate tanh
        batch = tensors["train"]
        state = model.initial_state(batch["images"], batch["view_mask"])
        out = model.refine(
            state, batch["observed"], operator, batch["sigmas"], batch["view_mask"]
        )
        u0 = state["logits"].reshape(state["logits"].shape[0], -1)
        u1 = out["prob_history"][1]
        # A bound on the logit step is what gamma promises; check it on logits.
        delta = (torch.log(u1.clamp_min(1e-30)) - torch.log(
            state["prob"].clamp_min(1e-30)
        )).abs().max()
        assert float(delta) <= model.config.gamma + 0.5  # softmax re-centring slack
        assert float(u0.abs().max()) > 0  # sanity: states are not degenerate

    def test_mass_is_non_negative_and_conserved(self, model, operator, tensors):
        make_refiner_nonzero(model)
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        for prob in out["prob_history"]:
            assert float(prob.min()) > 0.0
            assert float((prob.sum(dim=-1) - 1.0).abs().max()) < 1e-5

    def test_spatial_refinement_cannot_change_total_mass(self, model, operator, tensors):
        make_refiner_nonzero(model)
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        mass = out["mass"]
        d = model.out_vox
        totals = [
            (mass.view(-1, 1) * p).sum(dim=1) for p in out["prob_history"]
        ]
        for total in totals[1:]:
            assert float((total - totals[0]).abs().max()) < 1e-4

    def test_per_iteration_residuals_are_recorded(self, model, operator, tensors):
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        assert len(out["records"]) == model.iterations
        for k, record in enumerate(out["records"]):
            assert record["iteration"] == k + 1
            assert np.isfinite(record["observation_loss"])
            assert all(np.isfinite(v) for v in record["residual_rms"])
            # one RMS value per system in the batch
            assert len(record["residual_rms"]) == batch["images"].shape[0]

    def test_two_iterations_do_not_double_the_parameters(self):
        counts = r1_parameter_counts(tiny_vae(), iterations=(1, 2))
        one = counts["iterations_1"]["refiner"]
        two = counts["iterations_2"]["refiner"]
        assert one == two, "iteration weights must be shared"
        assert counts["iterations_2"]["trainable_total"] == counts["iterations_1"]["trainable_total"]

    def test_iterations_can_be_one(self, operator, tensors):
        model = IPRRModel(tiny_vae(), IPRRConfig(iterations=1, channels=8, blocks=1))
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        assert len(out["prob_history"]) == 2 and len(out["records"]) == 1


class TestDeterminism:
    def test_prior_mean_inference_is_deterministic(self, model, operator, tensors):
        batch = tensors["train"]
        first = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        second = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        assert torch.equal(first["prob"], second["prob"])

    def test_sampling_is_reproducible_with_a_seed(self, model, operator, tensors):
        batch = tensors["train"]
        outputs = []
        for _ in range(2):
            gen = torch.Generator().manual_seed(11)
            out = model(
                batch["images"], batch["view_mask"], batch["observed"],
                operator, batch["sigmas"], generator=gen,
            )
            outputs.append(out["prob"])
        assert torch.equal(outputs[0], outputs[1])


class TestMultiViewEvidence:
    """Does the refiner actually use all the views it is given?"""

    def _run(self, model, operator, batch, mask=None, sigmas=None, observed=None):
        return model(
            batch["images"],
            batch["view_mask"] if mask is None else mask,
            batch["observed"] if observed is None else observed,
            operator,
            batch["sigmas"] if sigmas is None else sigmas,
        )

    def test_consistent_view_permutation_is_a_no_op(self, model, operator, tensors):
        """Permuting views *together with their camera metadata* must not
        change the answer: the system is the same, only the order changed.

        The PSF width is a per-system property in this dataset (one draw per
        system, applied to all three of its views), so the metadata that must
        travel with the views is the view mask and, for correctness, the
        operator's own axis order — exercised here by permuting images,
        observed maps and mask consistently.
        """
        make_refiner_nonzero(model)
        batch = tensors["train"]
        perm = torch.tensor([2, 0, 1])
        base = self._run(model, operator, batch)
        out = model(
            batch["images"][:, perm],
            batch["view_mask"][:, perm],
            batch["observed"][:, perm],
            operator,
            batch["sigmas"],
        )
        assert float((out["prob"] - base["prob"]).abs().max()) < 1e-5

    def test_view_order_carries_no_information(self, model, operator, tensors):
        """The encoder pools views by masked mean and the operator sums over
        them, so a bare re-ordering of the images alone is a no-op. This is a
        designed invariance, and it is asserted rather than assumed: it is why
        a permutation of views can never be mistaken for new evidence."""
        make_refiner_nonzero(model)
        batch = tensors["train"]
        base = self._run(model, operator, batch)
        perm = torch.tensor([2, 0, 1])
        out = model(
            batch["images"][:, perm],
            batch["view_mask"],
            batch["observed"],
            operator,
            batch["sigmas"],
        )
        assert float((out["prob"] - base["prob"]).abs().max()) < 1e-6

    def test_observation_camera_mismatch_changes_the_output(self, model, operator, tensors):
        """The operator applies an axis-specific projection per view, so
        observations paired with the wrong axes must change the result. If
        this passed unchanged, the refiner would be ignoring geometry."""
        make_refiner_nonzero(model)
        batch = tensors["train"]
        base = self._run(model, operator, batch)
        perm = torch.tensor([2, 0, 1])
        out = model(
            batch["images"],
            batch["view_mask"],
            batch["observed"][:, perm],
            operator,
            batch["sigmas"],
        )
        assert float((out["prob"] - base["prob"]).abs().sum()) > 0.0

    def test_mismatched_camera_metadata_changes_the_result(self, model, operator, tensors):
        """Feeding images with the wrong PSF widths must change the output —
        otherwise the refiner is ignoring the camera metadata."""
        make_refiner_nonzero(model)
        batch = tensors["train"]
        base = self._run(model, operator, batch)
        wrong = self._run(
            model, operator, batch,
            sigmas=batch["sigmas"] * 3.0 + 1.0,
        )
        assert float((wrong["prob"] - base["prob"]).abs().sum()) > 0.0

    def test_view_count_changes_the_reconstruction(self, model, operator, tensors):
        make_refiner_nonzero(model)
        batch = tensors["train"]
        three = self._run(model, operator, batch)
        masks = {}
        for keep in (2, 1):
            mask = torch.zeros_like(batch["view_mask"])
            mask[:, :keep] = 1.0
            masks[keep] = mask
        two = self._run(model, operator, batch, mask=masks[2])
        one = self._run(model, operator, batch, mask=masks[1])
        assert float((three["prob"] - two["prob"]).abs().sum()) > 0.0
        assert float((two["prob"] - one["prob"]).abs().sum()) > 0.0
        for out in (three, two, one):
            assert torch.isfinite(out["prob"]).all()

    def test_missing_view_is_handled_and_finite(self, model, operator, tensors):
        batch = tensors["train"]
        mask = batch["view_mask"].clone()
        mask[:, 2] = 0.0
        out = self._run(model, operator, batch, mask=mask)
        assert torch.isfinite(out["prob"]).all()
        assert float((out["prob"].sum(dim=-1) - 1.0).abs().max()) < 1e-5

    def test_all_views_missing_does_not_crash(self, model, operator, tensors):
        batch = tensors["train"]
        mask = torch.zeros_like(batch["view_mask"])
        # The initialiser rejects a system with no views; that contract stays.
        with pytest.raises(ValueError):
            self._run(model, operator, batch, mask=mask)

    def test_null_space_pair_is_indistinguishable_to_the_operator(self, model, operator):
        a, b, _ = joint_null_space_pair(D, seed=1)
        pa = operator.forward_stack(a[None], 0.0)
        pb = operator.forward_stack(b[None], 0.0)
        assert float((pa - pb).abs().max()) < 1e-12
        # ... while the volumes themselves are different objects.
        assert 0.5 * float((a - b).abs().sum()) > 1e-3


class TestGradientsAndPrecision:
    def test_gradients_are_finite_through_the_whole_loop(self, model, operator, tensors):
        make_refiner_nonzero(model)
        batch = tensors["train"]
        out = model(
            batch["images"], batch["view_mask"], batch["observed"],
            operator, batch["sigmas"],
        )
        loss = (out["prob"] * batch["target_frac"]).sum()
        loss.backward()
        grads = [p.grad for p in model.refiner.parameters() if p.grad is not None]
        assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
        assert any(float(g.abs().max()) > 0 for g in grads)

    def test_fp16_is_refused_off_cuda(self, model, operator, tensors):
        report = train_refiner(
            model, tensors["train"], operator,
            R1TrainConfig(steps=1, batch_size=2, precision="fp16", seed=0),
        )
        # CPU has no FP16 autocast path; the loop must fall back, not pretend.
        assert report["precision_used"] == "fp32"

    def test_training_reduces_the_objective_it_optimises(self, model, operator, tensors):
        report = train_refiner(
            model, tensors["train"], operator,
            R1TrainConfig(steps=12, batch_size=8, lr=3e-3, lambda_proj=0.0, seed=0),
        )
        first = report["history"][0]["volume"]
        last = report["history"][-1]["volume"]
        assert np.isfinite(first) and np.isfinite(last)
        assert last < first, f"volume loss did not decrease: {first} -> {last}"
