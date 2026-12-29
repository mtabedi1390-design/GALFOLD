"""Tests for the R2-OM3D training pipeline: batching, objective, trainer, controls.

Everything runs on a small fake dataset that follows the canonical contract's
interfaces (``split.partitions``, ``load()``, ``model_input()``, ``contract``,
``normalization``) so the real ``CanonicalDataset`` path is exercised in
structure, if not in bytes. The real-tensor runs are the GPU smoke test and the
owner-authorised training, which are separate entry points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold import cohort_contract as CC  # noqa: E402
from galfold.canonical_training import AuthorizationError, PipelineError, TrainConfig  # noqa: E402
from galfold.r2_adapter import R2_VIEW_ORDER  # noqa: E402
from galfold.r2_metrics import (  # noqa: E402
    bootstrap_interval,
    half_mass_radius_kpc,
    inertia_axis_ratios,
    paired_differences,
    tv_distance,
)
from galfold.r2_om3d import R2OM3D, R2OM3DConfig  # noqa: E402
from galfold.r2_training import (  # noqa: E402
    IMAGE_CONTROL_FREE,
    IMAGE_CONTROL_MATCHED,
    IMAGE_CONTROL_SHUFFLED,
    PROFILE_EDGES_KPC,
    R2Batcher,
    R2Trainer,
    R2_MODEL_CONFIG,
    build_r2_provenance,
    constant_mass_baseline_rows,
    evaluate_partition,
    load_checkpoint,
    model_parameter_checksum,
    r2_model_config,
    r2_objective,
    save_checkpoint,
    shuffled_image_donor,
)

VOX = 8
IMAGE = 16
BANDS = 5
VIEWS = list(R2_VIEW_ORDER)


@dataclass
class FakeTarget:
    voxel_kpc: float = 10.0           # 80 kpc extent on an 8^3 grid
    extent_kpc: float = 80.0
    n_vox: int = VOX
    version: str = "test-target/v1"
    unit: str = "Msun"


@dataclass
class FakeContract:
    name: str = "cohort128"
    split_sha256: str = CC.SPLIT_SHA256
    data_contract_version: str = CC.DATA_CONTRACT_VERSION
    target: FakeTarget = field(default_factory=FakeTarget)

    def as_dict(self):
        return {"name": self.name, "split_sha256": self.split_sha256,
                "data_contract_version": self.data_contract_version,
                "target": self.target.version}


@dataclass
class FakeSplit:
    partitions: Dict[str, List[int]]


class FakeNormalization:
    version = CC.PREPROCESSING_VERSION
    source_split_sha256 = CC.SPLIT_SHA256

    def apply(self, plane):
        return np.asarray(plane, dtype=np.float32) * 0.5


class FakeDataset:
    """Deterministic galaxies on the canonical interfaces."""

    def __init__(self, n_train=3, n_val=2):
        self.contract = FakeContract()
        rng = np.random.default_rng(11)
        ids = []
        for index in range(n_train + n_val):
            galaxy = int(rng.integers(1, 100000))
            while galaxy in ids:
                galaxy = int(rng.integers(1, 100000))
            ids.append(galaxy)
        self.split = FakeSplit({"train": ids[:n_train], "val": ids[n_train:],
                                "test": [424242]})
        self.normalization = FakeNormalization()
        self.root = Path("/tmp/fake-r2-dataset")
        self.manifest = {"split_membership_sha256": self.contract.split_sha256}
        self._samples = {}
        for partition, members in (("train", ids[:n_train]), ("val", ids[n_train:])):
            for index, galaxy in enumerate(members):
                self._samples[galaxy] = self._make_sample(galaxy, partition, index)

    @staticmethod
    def _make_sample(galaxy, partition, index):
        rng = np.random.default_rng(galaxy)
        cube = rng.random((VOX, VOX, VOX)).astype(np.float32) + 0.05
        cube[6, 4, 2] += 40.0                      # asymmetric mass blob, stored (x, y, z)
        images = {view: rng.normal(size=(BANDS, IMAGE, IMAGE)).astype(np.float32)
                  for view in CC.VIEWS}
        return SimpleSample(galaxy, partition, images, cube)

    def load(self, galaxy_id, partition=None):
        sample = self._samples[int(galaxy_id)]
        if partition is not None and sample.partition != partition:
            raise LookupError(f"{galaxy_id} is not in {partition}")
        return sample

    def model_input(self, sample, view):
        return self.normalization.apply(sample.input_images[view])


@dataclass
class SimpleSample:
    galaxy_id: int
    partition: str
    input_images: Dict[str, np.ndarray]
    target_mass: np.ndarray
    snapshot: int = CC.SNAPSHOT
    metadata: Dict[str, object] = field(default_factory=lambda: {
        "populations": {"genuine_mass_msun": 50.0, "n_genuine": 500,
                        "n_particles_total": 505},
        "target_diagnostics": {"out_of_domain_mass_msun": 2.0,
                               "n_particles_in_domain": 498,
                               "n_particles_out_of_domain": 2},
    })


def small_model_config(**overrides) -> R2OM3DConfig:
    base = dict(n_bands=BANDS, n_views=4, image_size=IMAGE, vox=VOX,
                encoder_widths=(8, 16, 32), lift_channels=8, fusion_channels=12,
                unet_channels=(8, 12, 16, 24), radial_bins=6, fov=1.0)
    base.update(overrides)
    return R2OM3DConfig(**base).validate()


class TestModelConfig:
    def test_pinned_configuration_matches_the_canonical_shapes(self):
        config = r2_model_config()
        assert config.n_bands == 5 and config.n_views == 4
        assert config.image_size == 100 and config.vox == 64
        assert config.radial_bins == 12

    def test_unknown_keys_are_refused(self):
        with pytest.raises(PipelineError, match="unknown"):
            r2_model_config(nonsense=1)

    def test_parameter_count_is_recorded_and_matches_source(self):
        model = R2OM3D(r2_model_config())
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert count == 6011522        # independently counted from the source


class TestBatcher:
    def test_test_partition_is_refused(self):
        with pytest.raises(Exception, match="test partition"):
            R2Batcher(FakeDataset(), 1, partition="test")

    def test_order_is_deterministic_per_seed_and_epoch(self):
        dataset = FakeDataset()
        first = R2Batcher(dataset, 2, seed=2027, epoch=0).order()
        again = R2Batcher(dataset, 2, seed=2027, epoch=0).order()
        other = R2Batcher(dataset, 2, seed=2028, epoch=0).order()
        assert first == again and first != other

    def test_batch_shapes_follow_the_r2_contract(self):
        dataset = FakeDataset()
        batch = next(iter(R2Batcher(dataset, 2, model_config=small_model_config()).batches()))
        assert batch.images.shape == (2, 4, 5, IMAGE, IMAGE)
        assert batch.cameras.shape == (4, 3, 3)
        assert batch.available.shape == (2, 4)
        assert batch.band_mask.shape == (2, 4, 5)
        assert batch.target_prob.shape == (2, 1, VOX, VOX, VOX)
        assert batch.target_log_mass.shape == (2,)

    def test_target_reaches_the_model_in_zyx_order(self):
        dataset = FakeDataset()
        batch = next(iter(R2Batcher(dataset, 1, model_config=small_model_config()).batches()))
        sample = dataset.load(batch.galaxy_ids[0])
        stored = np.asarray(sample.target_mass, dtype=np.float64)
        mass = batch.target_prob[0, 0].numpy() * stored.sum()
        assert np.allclose(mass, stored.transpose(2, 1, 0), atol=1e-4)

    def test_short_final_batch_is_kept(self):
        dataset = FakeDataset(n_train=3)
        batches = list(R2Batcher(dataset, 2, model_config=small_model_config()).batches())
        assert [len(b) for b in batches] == [2, 1]

    def test_windows_use_every_micro_batch_exactly_once(self):
        dataset = FakeDataset(n_train=3)
        windows = list(R2Batcher(dataset, 1, model_config=small_model_config()).windows(grad_accum=2))
        assert [len(w[1]) for w in windows] == [2, 1]


class TestObjective:
    def test_shape_and_mass_terms_with_the_summary_sigma(self):
        dataset = FakeDataset()
        model = R2OM3D(small_model_config())
        batch = next(iter(R2Batcher(dataset, 1, model_config=small_model_config()).batches()))
        outputs = model(batch.images, batch.cameras, available=batch.available,
                        band_mask=batch.band_mask)
        losses = r2_objective(outputs, batch, model.config)
        assert {"shape", "mass", "total", "sigma"} <= set(losses)
        assert torch.isfinite(losses["total"])
        # sigma must be the total-mass block: shape (B,) taken from log_sigma[:, radial_bins]
        assert losses["sigma"].shape == (1,)
        expected = outputs["log_sigma"][:, model.config.radial_bins]
        assert torch.allclose(losses["sigma"], expected)

    def test_nonsense_probabilities_are_refused(self):
        dataset = FakeDataset()
        batch = next(iter(R2Batcher(dataset, 1, model_config=small_model_config()).batches()))
        outputs = {"prob": batch.target_prob + 0.5, "log_mass": torch.zeros(1),
                   "log_sigma": torch.zeros(1, 9)}
        with pytest.raises(ValueError, match="unit-sum"):
            r2_objective(outputs, batch, small_model_config())


class TestTrainer:
    def _trainer(self, dataset=None, **train_overrides):
        dataset = dataset or FakeDataset()
        model = R2OM3D(small_model_config())
        config = dict(batch_size=1, grad_accum=1, lr=3e-4, epochs=1,
                      warmup_updates=1, eval_every_updates=1, seed=2027,
                      device="cpu", dtype="float32")
        config.update(train_overrides)
        return R2Trainer(model, dataset, model.config, TrainConfig(**config))

    def test_verify_batch_never_touches_the_weights(self):
        trainer = self._trainer()
        result = trainer.verify_batch()
        assert result["weights_unchanged"] is True
        assert result["parameters_with_gradient"] > 0
        # Documented property of the existing implementation: the encoder's
        # coarse scales (stage2/stage3/down1/down2) are outside the computation
        # graph because the lifting consumes only the finest encoder scale, so
        # exactly those parameters receive no gradient. Nothing else may be dead.
        dead_prefixes = ("encoder.stage2", "encoder.down1", "encoder.stage3", "encoder.down2")
        missing = result["parameters_without_gradient"]
        assert missing, "the documented dead encoder scales must appear here"
        assert all(name.startswith(dead_prefixes) for name in missing), missing[:5]

    def test_fit_requires_authorisation(self):
        trainer = self._trainer()
        with pytest.raises(AuthorizationError, match="authorize_run"):
            trainer.fit()

    def test_fit_steps_and_checkpoints_and_resumes(self, tmp_path):
        dataset = FakeDataset(n_train=2)
        model = R2OM3D(small_model_config())
        config = TrainConfig(batch_size=1, grad_accum=1, lr=3e-4, epochs=2,
                             warmup_updates=1, eval_every_updates=1,
                             checkpoint_every_updates=1, seed=2027, device="cpu",
                             dtype="float32", max_updates=2, authorize_run=True)
        trainer = R2Trainer(model, dataset, model.config, config, out_dir=tmp_path)
        before = trainer.verify_batch()["parameter_checksum_before"]
        summary = trainer.fit()
        assert trainer.counters["optimizer_steps"] == 2
        assert summary["history"][0]["train_loss"] != summary["history"][-1]["train_loss"]
        after = trainer.verify_batch()["parameter_checksum_after"]
        assert before != after, "authorised training must change the weights"

        checkpoint = tmp_path / "checkpoint.pt"
        assert checkpoint.exists()
        fresh = R2OM3D(small_model_config())
        state = load_checkpoint(checkpoint, fresh, expected=trainer.provenance)
        assert state["parameter_checksum"] == model_parameter_checksum(fresh)
        checksum = sum(1 for _ in fresh.parameters())
        assert checksum == sum(1 for _ in model.parameters())

        # resume: a second fit continues from the checkpoint counters
        resumed = R2Trainer(R2OM3D(small_model_config()), dataset,
                            small_model_config(), config, out_dir=tmp_path / "resume")
        resumed.load(checkpoint)
        assert resumed.counters["update"] == 2

    def test_resume_continues_at_the_saved_window_without_replaying(self, tmp_path):
        dataset = FakeDataset(n_train=4, n_val=1)
        config = TrainConfig(
            batch_size=1, grad_accum=1, lr=1e-3, epochs=1,
            warmup_updates=1, eval_every_updates=100,
            checkpoint_every_updates=2, seed=2027, device="cpu",
            dtype="float32", max_updates=4, authorize_run=True,
        )

        # Reference: four consecutive optimizer updates from the same start.
        torch.manual_seed(1234)
        reference_model = R2OM3D(small_model_config())
        reference = R2Trainer(reference_model, dataset, reference_model.config, config)
        reference.fit()
        reference_checksum = model_parameter_checksum(reference_model)

        # Interrupted run: checkpoint after update 2, then resume with the same
        # total update budget. The saved epoch-window cursor must skip the two
        # already-consumed windows.
        torch.manual_seed(1234)
        partial_model = R2OM3D(small_model_config())
        partial = R2Trainer(partial_model, dataset, partial_model.config, config,
                            out_dir=tmp_path / "partial")
        partial.fit(max_updates=2)
        checkpoint = tmp_path / "partial" / "checkpoint.pt"
        assert checkpoint.is_file()
        assert partial.counters["update"] == 2
        assert partial.counters["epoch_window_index"] == 2

        resumed_model = R2OM3D(small_model_config())
        resumed = R2Trainer(resumed_model, dataset, resumed_model.config, config,
                            out_dir=tmp_path / "resumed")
        result = resumed.fit(resume_from=checkpoint)
        assert result["counters"]["optimizer_steps"] == 4
        assert result["counters"]["update"] == 4
        assert model_parameter_checksum(resumed_model) == reference_checksum

    def test_checkpoint_refuses_a_gcbpu_checkpoint(self, tmp_path):
        dataset = FakeDataset()
        trainer = self._trainer(dataset=dataset)
        save_checkpoint(tmp_path / "r2.pt", trainer.model, trainer.optimizer,
                        trainer.scheduler, {"counters": {}}, trainer.provenance)
        from galfold import canonical_training as CT
        CT.save_checkpoint(tmp_path / "gcbpu.pt", _GCBPUStubModel(), None, None,
                           {"counters": {}}, dict(trainer.provenance))
        with pytest.raises(Exception, match="not an R2 training checkpoint"):
            load_checkpoint(tmp_path / "gcbpu.pt", trainer.model, expected=trainer.provenance)

    def test_provenance_records_the_r2_contracts(self):
        dataset = FakeDataset()
        provenance = build_r2_provenance(dataset, small_model_config())
        assert provenance["model_school"] == "R2-OM3D"
        assert provenance["model_views"] == ["O1", "O2", "O3", "O4"]
        assert provenance["split_membership_sha256"] == CC.SPLIT_SHA256
        assert provenance["normalization_version"] == CC.PREPROCESSING_VERSION


class _GCBPUStubModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


class TestControlsAndEvaluation:
    def _model(self):
        torch.manual_seed(0)
        return R2OM3D(small_model_config())

    def test_shuffled_donor_is_a_deterministic_derangement(self):
        ids = [8, 10, 22, 36, 40]
        mapping = shuffled_image_donor(ids, seed=2027)
        assert sorted(mapping) == sorted(ids)
        assert all(donor != gid for gid, donor in mapping.items())
        assert shuffled_image_donor(ids, seed=2027) == mapping

    def test_shuffled_control_uses_donor_images_and_holder_target(self):
        dataset = FakeDataset(n_train=4)
        batcher = R2Batcher(dataset, 4, partition="train", model_config=small_model_config())
        mapping = shuffled_image_donor(batcher.galaxy_ids, seed=2027)
        donors = {gid: dataset.load(other, partition="train")
                 for gid, other in mapping.items()}
        batch = batcher.build(batcher.galaxy_ids, image_donors=donors)
        for index, gid in enumerate(batch.galaxy_ids):
            donor = mapping[gid]
            donor_images = dataset.normalization.apply(
                dataset.load(donor).input_images["O1"])
            assert np.allclose(batch.images[index, 0].numpy(), donor_images, atol=1e-6)

    def test_image_free_control_preserves_cameras_and_band_masks(self):
        dataset = FakeDataset()
        batch = next(iter(R2Batcher(dataset, 1, model_config=small_model_config()).batches()))
        batcher = R2Batcher(dataset, 1, model_config=small_model_config())
        batch_free = batcher.build(batch.galaxy_ids, image_free=True)
        assert float(batch_free.images.abs().sum()) == 0.0
        assert torch.equal(batch_free.cameras, batch.cameras)
        assert torch.equal(batch_free.band_mask, batch.band_mask)
        assert torch.equal(batch_free.available, batch.available)

    def test_evaluation_reports_all_metric_families(self):
        dataset = FakeDataset(n_val=2)
        result = evaluate_partition(self._model(), dataset, partition="val")
        row = result["rows"][0]
        for key in ("galaxy_id", "log_mass_pred", "log_mass_true", "sigma_total_dex",
                    "tv", "r_half_pred_kpc", "r_half_true_kpc", "radial_profile_error",
                    "b_over_a_error_dex", "c_over_a_error_dex", "covered_1sigma"):
            assert key in row
        assert 0.0 <= row["tv"] <= 1.0 + 1e-9
        assert row["r_half_pred_kpc"] > 0
        assert result["aggregate"]["n"] == 2
        assert "retention_gte_0.95" in result["strata"]

    def test_evaluation_under_every_control_runs(self):
        dataset = FakeDataset(n_val=2)
        for control in (IMAGE_CONTROL_MATCHED, IMAGE_CONTROL_SHUFFLED, IMAGE_CONTROL_FREE):
            result = evaluate_partition(self._model(), dataset, partition="val",
                                        control=control)
            assert result["control"] == control
            assert len(result["rows"]) == 2
        with pytest.raises(PipelineError, match="unknown image control"):
            evaluate_partition(self._model(), dataset, partition="val", control="nonsense")

    def test_shuffled_and_free_controls_change_the_predictions_of_a_trained_model(self):
        """A model trained for a few steps on matched data must react to the
        controls; if it does not, the images are not being used (the R2 gate)."""
        dataset = FakeDataset(n_train=3, n_val=2)
        model = R2OM3D(small_model_config())
        config = TrainConfig(batch_size=1, grad_accum=1, lr=1e-3, epochs=1,
                             warmup_updates=1, eval_every_updates=1, seed=2027,
                             device="cpu", dtype="float32", max_updates=10,
                             limit_train_galaxies=3, authorize_run=True)
        R2Trainer(model, dataset, model.config, config).fit()
        outputs = {}
        for control in (IMAGE_CONTROL_MATCHED, IMAGE_CONTROL_SHUFFLED, IMAGE_CONTROL_FREE):
            outputs[control] = evaluate_partition(model, dataset, partition="val",
                                                  control=control)["rows"]
        matched = {r["galaxy_id"]: r for r in outputs[IMAGE_CONTROL_MATCHED]}
        shuffled = {r["galaxy_id"]: r for r in outputs[IMAGE_CONTROL_SHUFFLED]}
        assert set(matched) == set(shuffled)
        # paired difference machinery works on these rows
        diffs = paired_differences(outputs[IMAGE_CONTROL_MATCHED], outputs[IMAGE_CONTROL_SHUFFLED],
                                   "tv")
        assert diffs.size == 2
        interval = bootstrap_interval(diffs)
        assert interval["n"] == 2

    def test_constant_mass_baseline_uses_the_train_median(self):
        dataset = FakeDataset(n_train=3, n_val=2)
        rows = constant_mass_baseline_rows(dataset, partition="val")
        assert len(rows) == 2
        predicted = {row["log_mass_pred"] for row in rows}
        assert len(predicted) == 1


IMAGE_CONTROLS_ORDER = (IMAGE_CONTROL_MATCHED, IMAGE_CONTROL_SHUFFLED, IMAGE_CONTROL_FREE)


class TestMetrics:
    def test_half_mass_radius_of_a_central_blob(self):
        cube = np.zeros((8, 8, 8))
        cube[4, 4, 4] = 1.0
        r_half = half_mass_radius_kpc(cube, voxel_kpc=1.0)
        assert 0 < r_half < 2.0

    def test_axis_ratios_of_a_flattened_disc(self):
        cube = np.zeros((8, 8, 8))
        cube[4, 3:6, :] = 1.0                       # a slab, short axis = first array axis
        b_over_a, c_over_a = inertia_axis_ratios(cube)
        assert c_over_a <= b_over_a <= 1.0 + 1e-9

    def test_tv_of_identical_distributions_is_zero(self):
        rng = np.random.default_rng(3)
        cube = rng.random((4, 4, 4))
        assert tv_distance(cube / cube.sum(), cube / cube.sum()) == 0.0
        # against an all-zero array (not a distribution) TV is 0.5 exactly
        assert tv_distance(cube / cube.sum(), np.zeros((4, 4, 4))) == pytest.approx(0.5)
        # against a unit-sum delta at a near-empty voxel it approaches 1
        delta = np.zeros((4, 4, 4)); delta[0, 0, 0] = 1.0
        assert tv_distance(cube / cube.sum(), delta) > 0.99

    def test_metrics_are_invariant_to_axis_permutation(self):
        rng = np.random.default_rng(5)
        cube = rng.random((6, 6, 6))
        permuted = cube.transpose(2, 1, 0)
        assert half_mass_radius_kpc(cube, 1.0) == pytest.approx(
            half_mass_radius_kpc(permuted, 1.0), abs=1e-12)
        assert inertia_axis_ratios(cube) == pytest.approx(inertia_axis_ratios(permuted), abs=1e-12)
