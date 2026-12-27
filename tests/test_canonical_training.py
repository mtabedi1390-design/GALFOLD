"""Tests for the canonical training pipeline.

Verification only: no test executes ``optimizer.step()``. The loop mechanics are
exercised through ``Trainer(step_fn=<no-op>)``, which proves that window arithmetic,
scheduling, early stopping and checkpointing work while the weights stay byte-identical
(asserted, not assumed).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

torch = pytest.importorskip("torch")

from galfold import cohort_contract as CC  # noqa: E402
from galfold.canonical_training import (  # noqa: E402
    ALLOWED_PARTITIONS,
    AuthorizationError,
    BandSumBaseline,
    CanonicalBatcher,
    CheckpointMismatch,
    ConstantMassBaseline,
    EarlyStopping,
    PartitionViolation,
    PipelineError,
    Trainer,
    TrainConfig,
    build_provenance,
    evaluate_partition,
    load_checkpoint,
    lr_scale,
    model_parameter_checksum,
    permuted_camera_control,
    rng_state,
    set_rng_state,
    shuffled_target_control,
    v1_model_config,
    v1_objective,
)
from galfold.gcbpu import (  # noqa: E402
    GCBPUConfig,
    GCBPUModel,
    split_uncertainty,
    total_mass_log_sigma,
)

N_BANDS = len(CC.BANDS)
N_VIEWS = len(CC.VIEWS)
IMAGE = 100


def plumbing_config(out_vox=16):
    """A cheap configuration with the same contract-relevant shape as Version 1."""
    return GCBPUConfig(out_vox=out_vox, image_size=IMAGE, image_channels=2 * N_BANDS,
                       width=8, fusion_channels=8, decoder_blocks=1, radial_bins=4,
                       uncertainty_outputs="total_mass", lambda_proj=0.0)


class SimpleSplit:
    def __init__(self, partitions):
        self.partitions = {k: tuple(v) for k, v in partitions.items()}

    def partition_of(self, galaxy_id):
        for name, ids in self.partitions.items():
            if galaxy_id in ids:
                return name
        raise CC.ContractError(f"{galaxy_id} not in split")


class SyntheticNormalization:
    version = "test-preproc/asinh-robust/v1"
    source_split_sha256 = CC.SPLIT_SHA256

    def apply(self, images):
        return (np.arcsinh(np.asarray(images, dtype=np.float64) / 0.01)).astype(np.float32)


class SyntheticDataset:
    """Protocol-compatible stand-in for ``CanonicalDataset``."""

    def __init__(self, partitions=None, out_vox=16, seed=7):
        self.split = SimpleSplit(partitions or {"train": [1, 2, 3], "val": [4, 5], "test": [6]})
        self.out_vox = out_vox
        self.split_sha = CC.SPLIT_SHA256
        self.normalization = SyntheticNormalization()
        self.manifest = {"data_contract_version": CC.DATA_CONTRACT_VERSION,
                         "split_membership_sha256": CC.SPLIT_SHA256}
        self.seed = seed
        self.loads = []

    def _rng(self, gid):
        return np.random.default_rng([self.seed, gid])

    def load(self, galaxy_id, partition=None):
        self.loads.append((int(galaxy_id), partition))
        true = self.split.partition_of(int(galaxy_id))
        if partition is not None and partition != true:
            raise CC.ContractError(f"{galaxy_id} is in {true}, not {partition}")
        rng = self._rng(int(galaxy_id))
        images = {view: (rng.random((N_BANDS, IMAGE, IMAGE)) * 1e-2).astype(np.float32)
                  for view in CC.VIEWS}
        target = rng.random((self.out_vox,) * 3).astype(np.float32)
        target *= float(10 ** (9 + (galaxy_id % 3)))
        mass = float(target.sum())
        meta = {
            "galaxy_id": int(galaxy_id), "partition": true, "snapshot": 99,
            "populations": {"genuine_mass_msun": mass / 0.98, "n_particles_total": 1000,
                            "n_genuine": 950, "n_wind": 50},
            "target_diagnostics": {"in_domain_mass_msun": mass,
                                   "out_of_domain_mass_msun": mass * 0.02 / 0.98,
                                   "out_of_domain_fraction": 0.02,
                                   "n_particles_in_domain": 940,
                                   "n_particles_out_of_domain": 10},
            "provenance": {"view_contract": CC.VIEW_CONTRACT_VERSION,
                           "split_membership_sha256": CC.SPLIT_SHA256},
        }
        return CC.TensorSample(galaxy_id=int(galaxy_id), snapshot=99, partition=true,
                               input_images=images, target_mass=target, metadata=meta)

    def model_input(self, sample, view):
        return self.normalization.apply(sample.input_images[view])


def train_config(**overrides):
    fields = dict(batch_size=1, grad_accum=2, epochs=1, warmup_updates=2, patience=5,
                  eval_every_updates=10, checkpoint_every_updates=10, seed=2027,
                  authorize_run=False)
    fields.update(overrides)
    return TrainConfig(**fields).validate()


def build_trainer(dataset=None, model_config=None, step_fn=None, **config_overrides):
    dataset = dataset or SyntheticDataset()
    model_config = model_config or plumbing_config()
    model = GCBPUModel(model_config)
    return Trainer(model, dataset, model_config, train_config(**config_overrides),
                   step_fn=step_fn)


# --------------------------------------------------------------- configuration
def test_v1_model_config_pins_the_contract():
    config = v1_model_config()
    assert config.out_vox == 64
    assert config.image_size == 100
    assert config.image_channels == 10
    assert config.uncertainty_outputs == "total_mass"
    assert config.lambda_proj == 0.0
    assert config.uncertainty_width == 1


@pytest.mark.parametrize("overrides,message", [
    ({"out_vox": 32}, "out_vox"),
    ({"image_size": 64}, "image_size"),
    ({"image_channels": 5}, "image_channels"),
    ({"uncertainty_outputs": "summary"}, "uncertainty"),
    ({"lambda_proj": 0.5}, "projection"),
    ({"not_a_field": 1}, "unknown"),
])
def test_v1_model_config_rejects_incompatible_overrides(overrides, message):
    with pytest.raises(PipelineError, match=message):
        v1_model_config(**overrides)


# ----------------------------------------------------------------- uncertainty
def test_total_mass_uncertainty_head_emits_one_value():
    config = plumbing_config()
    model = GCBPUModel(config)
    images = torch.zeros(2, N_VIEWS, 2 * N_BANDS, IMAGE, IMAGE)
    from galfold.canonical_adapter import camera_views
    cameras = camera_views(image_size=IMAGE)
    out = model(images, cameras)
    assert tuple(out["log_sigma"].shape) == (2, 1)


def test_total_mass_log_sigma_agrees_with_the_summary_layout():
    summary = torch.arange(2 * 7, dtype=torch.float32).reshape(2, 7)
    single = torch.tensor([[3.0], [-2.0]])
    assert torch.allclose(total_mass_log_sigma(summary, 4),
                          split_uncertainty(summary, 4)["total_mass"])
    assert torch.allclose(total_mass_log_sigma(single), single[:, 0])
    with pytest.raises(ValueError):
        total_mass_log_sigma(summary)          # summary layout needs radial_bins
    with pytest.raises(ValueError):
        total_mass_log_sigma(torch.zeros(2, 5), 4)


def test_objective_supervises_only_the_total_mass_sigma():
    dataset = SyntheticDataset()
    config = plumbing_config()
    model = GCBPUModel(config)
    batch = next(iter(CanonicalBatcher(dataset, config, 2).batches()))
    outputs = model(batch.images, batch.cameras, batch.available)
    outputs["log_sigma"].retain_grad()
    losses = v1_objective(outputs, batch, config)
    losses["total"].backward()
    sigma_grad = outputs["log_sigma"].grad
    assert sigma_grad is not None and torch.isfinite(sigma_grad).all()
    assert float(sigma_grad.abs().sum()) > 0, "the uncertainty head must receive a gradient"
    head_grads = [p.grad for p in model.uncertainty_head.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in head_grads)


def test_sigma_floor_keeps_the_likelihood_finite():
    from galfold.gcbpu import mass_log_normal_nll
    log_mass = torch.tensor([10.0, 12.0], dtype=torch.float64)
    truth = torch.tensor([9.0, 13.0], dtype=torch.float64)
    loss = mass_log_normal_nll(log_mass, truth, torch.tensor([-50.0, 50.0]))
    assert torch.isfinite(loss)
    assert float(loss) > 0


def test_objective_refuses_a_projection_term():
    dataset = SyntheticDataset()
    clean = plumbing_config()
    batch = next(iter(CanonicalBatcher(dataset, clean, 1).batches()))
    unguarded = GCBPUConfig(**{**clean.to_dict(), "lambda_proj": 0.5})
    model = GCBPUModel(unguarded)
    outputs = model(batch.images, batch.cameras, batch.available)
    with pytest.raises(PipelineError, match="lambda_proj"):
        v1_objective(outputs, batch, unguarded)


# ------------------------------------------------------------------- batching
def test_batch_carries_images_cameras_targets_and_metadata():
    dataset = SyntheticDataset()
    config = plumbing_config()
    batch = next(iter(CanonicalBatcher(dataset, config, 2).batches()))
    assert tuple(batch.images.shape) == (2, N_VIEWS, 2 * N_BANDS, IMAGE, IMAGE)
    assert len(batch.cameras) == N_VIEWS
    assert tuple(batch.available.shape) == (2, N_VIEWS)
    assert tuple(batch.target_prob.shape) == (2, 1, 16, 16, 16)
    assert float(batch.target_prob.sum()) == pytest.approx(2.0, abs=1e-5)
    assert batch.partitions == ("train", "train")
    assert all(meta["galaxy_id"] == gid for meta, gid in zip(batch.metadata, batch.galaxy_ids))
    assert float(batch.retention[0]) == pytest.approx(0.98)
    # cameras are the contract's, in view order
    frame = np.asarray(CC.camera_frame("O1"))
    assert np.allclose(np.asarray(batch.cameras[0].rotation), frame)


def test_partial_final_batch_is_kept():
    dataset = SyntheticDataset()
    config = plumbing_config()
    batches = list(CanonicalBatcher(dataset, config, 2).batches())
    assert [len(b) for b in batches] == [2, 1]
    seen = sorted(gid for b in batches for gid in b.galaxy_ids)
    assert seen == [1, 2, 3]


def test_accumulation_windows_cover_every_micro_batch_exactly_once():
    dataset = SyntheticDataset(partitions={"train": list(range(1, 8)), "val": [8], "test": [9]})
    config = plumbing_config()
    batcher = CanonicalBatcher(dataset, config, 2)
    windows = list(batcher.windows(3))
    assert [len(w) for _, w in windows] == [3, 1]
    seen = [gid for _, window in windows for batch in window for gid in batch.galaxy_ids]
    assert sorted(seen) == list(range(1, 8))
    assert all(idx == i for i, (idx, _) in enumerate(windows))


def test_every_batch_is_short_when_accumulation_is_one():
    dataset = SyntheticDataset()
    batcher = CanonicalBatcher(dataset, plumbing_config(), 2)
    windows = list(batcher.windows(1))
    assert [len(w) for _, w in windows] == [1, 1]


def test_batcher_refuses_the_test_partition():
    assert "test" not in ALLOWED_PARTITIONS
    with pytest.raises(PartitionViolation, match="test partition"):
        CanonicalBatcher(SyntheticDataset(), plumbing_config(), 1, partition="test")


def test_order_is_deterministic_and_epoch_dependent():
    dataset = SyntheticDataset(partitions={"train": list(range(1, 9)), "val": [9], "test": [10]})
    config = plumbing_config()
    first = CanonicalBatcher(dataset, config, 2, seed=2027, epoch=0).order()
    again = CanonicalBatcher(dataset, config, 2, seed=2027, epoch=0).order()
    later = CanonicalBatcher(dataset, config, 2, seed=2027, epoch=1).order()
    assert first == again
    assert first != later
    assert sorted(first) == list(range(1, 9))


# --------------------------------------------------------------- verification
def test_verification_leaves_weights_untouched():
    trainer = build_trainer()
    diagnostics = trainer.verify_batch()
    assert diagnostics["weights_unchanged"] is True
    assert diagnostics["parameter_checksum_before"] == diagnostics["parameter_checksum_after"]
    assert diagnostics["gradient_norm_total"] > 0
    assert diagnostics["parameters_with_gradient"] > 0
    assert diagnostics["shape"] >= 0 and math.isfinite(diagnostics["mass"])
    assert trainer.optimizer.state_dict()["state"] == {}


def test_fit_requires_explicit_authorization():
    trainer = build_trainer()
    with pytest.raises(AuthorizationError, match="authorize_run"):
        trainer.fit()
    assert trainer.counters["update"] == 0
    assert trainer.optimizer.state_dict()["state"] == {}


def test_loop_mechanics_run_without_any_optimizer_step(tmp_path):
    """Exercise the loop with a no-op step: windows, scheduling, eval, checkpointing."""
    trainer = build_trainer(authorize_run=True, eval_every_updates=1,
                            checkpoint_every_updates=1, epochs=1, grad_accum=2,
                            step_fn=lambda: None)
    trainer.out_dir = tmp_path
    before = trainer.checksum()
    result = trainer.fit(max_updates=2)
    assert result["counters"]["update"] == 2
    assert result["counters"]["optimizer_steps"] == 0
    assert result["counters"]["scheduler_steps"] == 2
    assert result["counters"]["micro_batches"] == 3      # 3 galaxies at batch 1 == 3 micro-batches
    assert len(result["history"]) == 2
    assert all("val" in record for record in result["history"])
    assert trainer.checksum() == before, "a no-op step must not change any weight"
    assert (tmp_path / "checkpoint.pt").exists()
    lrs = [record["lr"] for record in result["history"]]
    assert lrs[0] != lrs[1], "the scheduler must advance once per optimizer update"


def test_lr_schedule_warms_up_then_decays():
    warm = lr_scale(0, warmup_updates=10, total_updates=100, min_ratio=0.1)
    peak = lr_scale(10, warmup_updates=10, total_updates=100, min_ratio=0.1)
    end = lr_scale(100, warmup_updates=10, total_updates=100, min_ratio=0.1)
    assert 0 < warm < peak == pytest.approx(1.0)
    assert end == pytest.approx(0.1, abs=1e-6)
    assert lr_scale(55, 10, 100, 0.1) > end


def test_early_stopping_tracks_improvement_and_patience():
    stopper = EarlyStopping(patience=2, min_delta=1e-3)
    assert stopper.update(1.0) is True
    assert stopper.update(1.0) is False
    assert stopper.update(1.0) is False
    assert stopper.should_stop is True
    assert stopper.update(float("nan")) is False
    improved = EarlyStopping(patience=2, min_delta=1e-3)
    improved.update(1.0)
    assert improved.update(0.5) is True and improved.bad_epochs == 0


# ----------------------------------------------------------------- evaluation
def test_evaluation_reports_per_galaxy_rows_and_retention_strata():
    trainer = build_trainer()
    result = trainer.evaluate("val")
    assert result["partition"] == "val"
    assert len(result["per_galaxy"]) == 2
    row = result["per_galaxy"][0]
    assert set(row) >= {"galaxy_id", "log_mass_true", "log_mass_pred", "retention", "shape_tv"}
    aggregate = result["aggregate"]
    assert aggregate["n"] == 2
    assert aggregate["median_abs_log_mass_error"] >= 0
    assert "retention_ge_95pct" in aggregate["retention_strata"]
    assert "coverage_1sigma" in aggregate      # V1 has a total-mass sigma
    ids = {row["galaxy_id"] for row in result["per_galaxy"]}
    assert ids == {4, 5}                        # only validation galaxies


def test_evaluation_refuses_the_test_partition():
    with pytest.raises(PartitionViolation):
        evaluate_partition(GCBPUModel(plumbing_config()), SyntheticDataset(),
                           plumbing_config(), partition="test")


def test_evaluate_partition_does_not_change_weights_or_mode():
    dataset = SyntheticDataset()
    model = GCBPUModel(plumbing_config())
    model.train()
    before = model_parameter_checksum(model)
    evaluate_partition(model, dataset, plumbing_config(), partition="val")
    assert model.training is True
    assert model_parameter_checksum(model) == before


# ------------------------------------------------------------------- baselines
def test_constant_mass_baseline_predicts_the_training_median():
    dataset = SyntheticDataset()
    baseline = ConstantMassBaseline().fit(dataset, model_config=plumbing_config())
    assert baseline.n_fit == 3
    batch = next(iter(CanonicalBatcher(dataset, plumbing_config(), 2, partition="val").batches()))
    prediction = baseline.predict(batch)
    assert torch.allclose(prediction, torch.tensor(baseline.log_mass, dtype=torch.float64))
    assert baseline.as_dict()["name"] == "constant_mass"


def test_band_sum_baseline_fits_and_predicts():
    dataset = SyntheticDataset()
    baseline = BandSumBaseline().fit(dataset, model_config=plumbing_config())
    assert baseline.n_fit == 3
    assert baseline.coefficients.shape == (N_BANDS + 1,)
    batch = next(iter(CanonicalBatcher(dataset, plumbing_config(), 2, partition="val").batches()))
    prediction = baseline.predict(batch)
    assert prediction.shape == (2,)
    assert torch.isfinite(prediction).all()


def test_controls_actually_change_the_pairing_and_the_cameras():
    dataset = SyntheticDataset()
    config = plumbing_config()
    batch = next(iter(CanonicalBatcher(dataset, config, 3).batches()))
    shuffled = shuffled_target_control(batch, seed=2027)
    assert shuffled.shape == batch.target_prob.shape
    assert not torch.allclose(shuffled, batch.target_prob)
    cameras = batch.cameras
    permuted = permuted_camera_control(cameras, seed=1)
    assert len(permuted) == len(cameras)
    assert any(not np.allclose(np.asarray(a.rotation), np.asarray(b.rotation))
               for a, b in zip(cameras, permuted))


# ----------------------------------------------------------------- checkpoints
def test_checkpoint_roundtrip_restores_weights_counters_and_rng(tmp_path):
    trainer = build_trainer(authorize_run=True, epochs=1, grad_accum=1)
    trainer.fit(max_updates=1)
    trainer.counters["epoch"] = 3
    path = trainer.save(tmp_path / "checkpoint.pt")

    payload = torch.load(path, map_location="cpu", weights_only=False)
    torch.set_rng_state(payload["rng"]["torch"])
    expected_draw = torch.rand(4)

    fresh = build_trainer(authorize_run=True, epochs=4, grad_accum=1)
    assert fresh.checksum() != trainer.checksum()
    state = fresh.load(path)
    assert state["warnings"] == []
    assert fresh.checksum() == trainer.checksum()
    assert fresh.counters["epoch"] == 3
    assert fresh.counters["update"] == trainer.counters["update"]
    assert fresh.optimizer.state_dict()["param_groups"][0]["lr"] == pytest.approx(
        trainer.optimizer.state_dict()["param_groups"][0]["lr"])
    # load() restored the RNG state, so the next draw continues that stream
    assert torch.allclose(torch.rand(4), expected_draw)


def test_checkpoint_rejects_a_different_scientific_contract(tmp_path):
    trainer = build_trainer()
    path = trainer.save(tmp_path / "checkpoint.pt")
    other = SyntheticDataset()
    other.split_sha = "0" * 64
    fresh = build_trainer(dataset=other)
    with pytest.raises(CheckpointMismatch, match="scientific contract"):
        fresh.load(path)
    with pytest.raises(CheckpointMismatch):
        load_checkpoint(path, fresh.model, expected=build_provenance(other, fresh.model_config))


def test_checkpoint_rejects_a_different_model_configuration(tmp_path):
    trainer = build_trainer()
    path = trainer.save(tmp_path / "checkpoint.pt")
    wider = GCBPUConfig(**{**plumbing_config().to_dict(), "width": 16})
    model = GCBPUModel(wider)
    expected = build_provenance(SyntheticDataset(), wider)
    with pytest.raises(CheckpointMismatch, match="scientific contract"):
        load_checkpoint(path, model, expected=expected)


def test_checkpoint_rejects_tampered_or_mismatched_weights(tmp_path):
    trainer = build_trainer()
    path = trainer.save(tmp_path / "checkpoint.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    for tensor in payload["model"]["state_dict"].values():
        if tensor.dtype.is_floating_point:
            tensor.add_(0.01)
            break
    torch.save(payload, path)
    fresh = build_trainer()
    with pytest.raises(CheckpointMismatch, match="checksum"):
        fresh.load(path)


def test_checkpoint_write_is_atomic(tmp_path, monkeypatch):
    trainer = build_trainer()
    target = tmp_path / "checkpoint.pt"

    def boom(*args, **kwargs):
        raise OSError("simulated failure")

    monkeypatch.setattr(torch, "save", boom)
    with pytest.raises(OSError):
        trainer.save(target)
    assert not target.exists()
    assert not (tmp_path / "checkpoint.pt.tmp").exists()


def test_checkpoint_records_provenance_fields(tmp_path):
    trainer = build_trainer()
    path = trainer.save(tmp_path / "checkpoint.pt")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    provenance = payload["provenance"]
    for key in ("split_membership_sha256", "dataset_fingerprint", "normalization_version",
                "data_contract", "view_contract", "target_contract", "adapter_sha256",
                "model_config", "repo_sha", "mass_convention"):
        assert key in provenance, key
    assert provenance["split_membership_sha256"] == CC.SPLIT_SHA256
    assert provenance["normalization_version"] == SyntheticNormalization.version
    assert provenance["mass_convention"]["target_log_mass"].startswith("natural logarithm")


# ------------------------------------------------------------------- isolation
def test_pipeline_never_reads_the_test_partition():
    dataset = SyntheticDataset()
    trainer = build_trainer(dataset=dataset, authorize_run=True, grad_accum=1)
    trainer.verify_batch("train")
    trainer.evaluate("val")
    partitions = {partition for _, partition in dataset.loads}
    assert partitions == {"train", "val"}
    assert all(gid not in (6,) for gid, _ in dataset.loads)


def test_trainer_rejects_an_empty_partition():
    dataset = SyntheticDataset(partitions={"train": [1], "val": [], "test": [2]})
    trainer = build_trainer(dataset=dataset)
    with pytest.raises(PipelineError, match="empty"):
        trainer.evaluate("val")


# ------------------------------------------------------------------------ CLI
def test_cli_check_only_prints_and_exits(tmp_path, capsys, monkeypatch):
    cli = _load_cli()
    root, split = _write_on_disk_dataset(tmp_path / "data", SyntheticDataset(), monkeypatch, cli)
    code = cli.main(["--dataset", str(root), "--out", str(tmp_path / "out"), "--check-only"])
    assert code == 0
    assert (tmp_path / "out" / "run_config.json").exists()
    report = json.loads((tmp_path / "out" / "run_config.json").read_text())
    assert report["executed_optimizer_steps"] == 0
    assert report["test_partition_read"] is False
    assert capsys.readouterr().out.strip().startswith("{")


def test_cli_refuses_to_train_without_authorization(tmp_path, monkeypatch):
    cli = _load_cli()
    root, split = _write_on_disk_dataset(tmp_path / "data", SyntheticDataset(), monkeypatch, cli)
    code = cli.main(["--dataset", str(root), "--out", str(tmp_path / "out"),
                     "--preset", "smoke"])
    assert code == 2
    assert not (tmp_path / "out" / "train_summary.json").exists()


def test_cli_dry_run_uses_the_real_contract_and_never_steps(tmp_path, monkeypatch):
    """End-to-end on an on-disk ``CanonicalDataset`` with 64^3 targets and the V1 model."""
    cli = _load_cli()
    root, split = _write_on_disk_dataset(tmp_path / "data", SyntheticDataset(out_vox=64),
                                         monkeypatch, cli)
    code = cli.main(["--dataset", str(root), "--out", str(tmp_path / "out"), "--dry-run",
                     "--limit-train-galaxies", "1", "--max-updates", "1"])
    assert code == 0
    report = json.loads((tmp_path / "out" / "dry_run.json").read_text())
    assert report["weights_unchanged"] is True
    assert report["parameter_checksum_before"] == report["parameter_checksum_after"]
    assert report["gradient_norm_total"] > 0
    config = json.loads((tmp_path / "out" / "run_config.json").read_text())
    assert config["model_config"]["out_vox"] == 64
    assert config["model_config"]["lambda_proj"] == 0.0
    assert config["model_config"]["uncertainty_outputs"] == "total_mass"


def test_cli_reports_a_contract_violation_with_exit_code_three(tmp_path):
    cli = _load_cli()
    root = tmp_path / "empty"
    root.mkdir()
    assert cli.main(["--dataset", str(root), "--out", str(tmp_path / "out")]) == 3


# --------------------------------------------------------------------- fixtures
def _load_cli():
    """Import ``scripts/train/canonical_pilot.py`` without requiring ``scripts`` to be a package."""
    import importlib.util
    path = REPO / "scripts" / "train" / "canonical_pilot.py"
    spec = importlib.util.spec_from_file_location("canonical_pilot_cli", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_on_disk_dataset(root: Path, source: SyntheticDataset, monkeypatch, cli):
    """Materialise a contract-shaped dataset and wire the CLI to it.

    The split membership hash is a contracted constant, so a fabricated split cannot be
    written to a split file without falsifying it. The fixture therefore builds a real
    ``CanonicalDataset`` with an explicit ``CanonicalSplit`` and injects it through the
    CLI's documented ``_open_dataset`` seam; everything else (manifest, normalization,
    npz layout, loader validation) is the production path.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "galaxies").mkdir(exist_ok=True)
    ids = {name: list(galaxy_ids) for name, galaxy_ids in source.split.partitions.items()}
    normalization = {
        "version": SyntheticNormalization.version,
        "transform": "asinh(x/scale); then (f - centre)/spread",
        "bands": list(CC.BANDS),
        "scale_mjy_sr": {band: 0.01 for band in CC.BANDS},
        "centre": {band: 0.0 for band in CC.BANDS},
        "spread": {band: 1.0 for band in CC.BANDS},
        "source_split_sha256": CC.SPLIT_SHA256,
        "fit_partitions": ["train"],
        "unit_in": "MJy/sr", "unit_out": "dimensionless",
        "n_images_fitted": 5 * len(ids["train"]),
    }
    (root / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n")
    manifest = {
        "schema": "galfold.cohort128_loader.dataset/v1",
        "data_contract_version": CC.DATA_CONTRACT_VERSION,
        "split_membership_sha256": CC.SPLIT_SHA256,
        "view_contract_version": CC.VIEW_CONTRACT_VERSION,
        "normalization_version": normalization["version"],
        "target_contract": {"version": CC.TARGET_CONTRACT.version,
                            "extent_kpc": CC.TARGET_CONTRACT.extent_kpc,
                            "n_vox": CC.TARGET_CONTRACT.n_vox,
                            "voxel_kpc": CC.TARGET_CONTRACT.voxel_kpc,
                            "axis_order": list(CC.TARGET_CONTRACT.axis_order)},
        "partitions": ids,
    }
    (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for partition, galaxy_ids in ids.items():
        for galaxy_id in galaxy_ids:
            sample = source.load(galaxy_id, partition=partition)
            arrays = {f"images_{view}": sample.input_images[view] for view in CC.VIEWS}
            arrays["target"] = sample.target_mass.astype(np.float32)
            np.savez_compressed(root / "galaxies" / f"{galaxy_id}.npz",
                                meta=np.array(json.dumps(dict(sample.metadata))), **arrays)
    split = CC.CanonicalSplit(partitions={k: tuple(v) for k, v in ids.items()},
                              membership_sha256=CC.SPLIT_SHA256, seed=2027,
                              source_path=str(root / "dataset_manifest.json"))
    dataset = CC.CanonicalDataset(root, split=split)
    monkeypatch.setattr(cli, "_open_dataset", lambda path: dataset)
    return root, split
