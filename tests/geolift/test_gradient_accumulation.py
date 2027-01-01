"""Gradient accumulation keeps the optimisation semantics of the configured batch.

When the accelerator cannot hold the configured batch, the GPU batch fit shrinks the
micro-batch and accumulates micro-batches into one optimiser update. These tests pin
that such an update equals the update of the full batch (same samples, same order),
that the number of updates per epoch and the schedule horizon follow the grouping,
and that recovery checkpoints only fall on update boundaries.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for the GeoLift training contracts")

REPO = Path(__file__).resolve().parents[2]


def _cli():
    spec = importlib.util.spec_from_file_location("geolift_train_cli", REPO / "scripts/experiments/geolift_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup(tmp_path, seed: int = 3):
    from galfold.geolift.data import SyntheticNativePopulation, batch_collate
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cfg = _cli().smoke_config()
    cfg.use_sample, cfg.w_refiner = False, 0.0  # deterministic; the refiner term subsamples valid cells batch-wide
    torch.manual_seed(seed)
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    ds = SyntheticNativePopulation(n_galaxies=7, split="train", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                   n_views=3, return_particles=True, seed=5,
                                   fractions={"train": 1.0, "validation": 0.0, "test": 0.0})
    trainer = GeoLiftTrainer(model, cfg, str(tmp_path), device="cpu", train_ds=ds, val_ds=None)
    samples = [ds[i] for i in range(7)]
    return trainer, cfg, samples


def test_accumulated_update_equals_the_full_batch_update(tmp_path):
    from galfold.geolift.data import batch_collate
    full, cfg, samples = _setup(tmp_path / "full")
    acc, _, _ = _setup(tmp_path / "acc")
    assert all(torch.equal(a, b) for a, b in zip(full.model.parameters(), acc.model.parameters()))
    full.cfg.batch_size, full.cfg.grad_accum = 4, 1
    acc.cfg.batch_size, acc.cfg.grad_accum = 2, 2
    whole = batch_collate(samples[:4])
    halves = [batch_collate(samples[:2]), batch_collate(samples[2:4])]
    full.run_group([(whole, None)], 0)
    acc.run_group([(halves[0], None), (halves[1], None)], 0)
    assert full.step == acc.step == 1 and full.grad_finite_steps == acc.grad_finite_steps == 1
    diff_sq = sum_sq = 0.0
    for (name, pa), (_, pb) in zip(full.model.named_parameters(), acc.model.named_parameters()):
        assert (pa.grad is None) == (pb.grad is None), name
        if pa.grad is None:
            continue
        torch.testing.assert_close(pa.grad, pb.grad, rtol=3e-4, atol=2e-7,
                                   msg=lambda m, name=name: f"{name}: {m}")
        diff_sq += float((pa.grad - pb.grad).double().pow(2).sum())
        sum_sq += float(pa.grad.double().pow(2).sum())
    assert (diff_sq / max(sum_sq, 1e-30)) ** 0.5 < 1e-3  # relative error of the whole gradient


def test_updates_per_epoch_and_checkpoint_boundaries_follow_the_grouping(tmp_path):
    trainer, cfg, _ = _setup(tmp_path)
    cfg.batch_size, cfg.grad_accum = 2, 2  # 7 galaxies -> 4 micro-batches -> 2 updates (2 + 2, then 2 + 1)
    assert _cli().optimizer_steps_per_epoch(7, cfg) == 2
    seen = []
    real_save = trainer.save_checkpoint

    def spy(tag="last"):
        seen.append((trainer.step, trainer._epoch_batches_done))
        return real_save(tag)

    trainer.save_checkpoint = spy
    trainer.checkpoint_every_s = 0.0  # checkpoint after every update
    ep = trainer.run_epoch(0)
    assert trainer.step == 2 and ep["batches"] == 4 and ep["grad_accum"] == 2
    assert seen == [(1, 2), (2, 4)]  # only on update boundaries; the last group holds the odd micro-batch
    # a single micro-batch per update is the plain training step
    cfg.grad_accum = 1
    trainer2, cfg2, _ = _setup(tmp_path / "b")
    cfg2.batch_size, cfg2.grad_accum = 2, 1
    trainer2.run_epoch(0)
    assert trainer2.step == 4


def test_nonfinite_micro_batch_discards_only_its_own_update(tmp_path):
    from galfold.geolift.data import batch_collate
    trainer, cfg, samples = _setup(tmp_path)
    cfg.batch_size, cfg.grad_accum = 2, 2
    good = batch_collate(samples[:2])
    poisoned = batch_collate(samples[2:4])
    real_losses = trainer._losses
    calls = {"n": 0}

    def loss_with_nan(out, batch, teacher_states, epoch, stage, teacher_singles=None):
        loss, parts = real_losses(out, batch, teacher_states, epoch, stage, teacher_singles=teacher_singles)
        calls["n"] += 1
        if batch is poisoned and teacher_singles is None:  # the privileged-branch loss of the second micro-batch
            loss = loss * float("nan")
        return loss, parts

    trainer._losses = loss_with_nan
    trainer.run_group([(good, None), (poisoned, None)], 0)
    assert trainer.step == 1 and trainer.grad_finite_steps == 0 and trainer.grad_nonfinite_skipped == 1
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in trainer.model.parameters())
    calls["n"] = 0
    trainer.run_group([(good, None), (batch_collate(samples[4:6]), None)], 0)
    assert trainer.step == 2 and trainer.grad_finite_steps == 1 and trainer.grad_nonfinite_skipped == 1
