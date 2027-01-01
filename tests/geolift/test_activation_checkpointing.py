"""Activation checkpointing must not change the model's function or its gradients.

The production profile cannot keep every activation of its three reasoner passes
and three 64^3 decodes (plus the teacher-assisted duplicate) on a 16 GB device.
Checkpointing recomputes those intermediates in backward; these tests pin that
the loss, every parameter gradient and the evaluation outputs are unchanged.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for the GeoLift model contracts")

REPO = Path(__file__).resolve().parents[2]


def _cli():
    spec = importlib.util.spec_from_file_location("geolift_train_cli", REPO / "scripts/experiments/geolift_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _trainer(tmp_path, checkpointing: bool, seed: int = 7):
    from galfold.geolift.data import SyntheticNativePopulation
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cfg = _cli().smoke_config()
    cfg.recycling_iterations, cfg.pair_layers, cfg.use_sample = 2, 2, False
    torch.manual_seed(seed)
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    model.activation_checkpointing = checkpointing
    model.reasoner.checkpoint_blocks = checkpointing
    ds = SyntheticNativePopulation(n_galaxies=3, split="train", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                   n_views=3, return_particles=True, seed=11,
                                   fractions={"train": 1.0, "validation": 0.0, "test": 0.0})
    trainer = GeoLiftTrainer(model, cfg, str(tmp_path), device="cpu", train_ds=ds, val_ds=None)
    from galfold.geolift.data import batch_collate
    return trainer, cfg, batch_collate([ds[i] for i in range(2)])


def _loss_and_grads(trainer, cfg, batch):
    from galfold.geolift.contracts import ReasonerMode
    model = trainer.model
    model.train()
    ts = trainer._teacher_states(batch)
    out = model(batch["images"], observed=batch["views_mass"], teacher_states=ts,
                mode=ReasonerMode.TEACHER_ASSISTED, use_sample=False)
    loss, _ = trainer._losses(out, batch, ts, 0, "teacher_assisted")
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return float(loss.detach()), grads


def test_checkpointing_preserves_loss_gradients_and_evaluation(tmp_path):
    plain, cfg, batch = _trainer(tmp_path / "plain", checkpointing=False)
    ckpt, _, _ = _trainer(tmp_path / "ckpt", checkpointing=True)
    assert all(torch.equal(a, b) for a, b in zip(plain.model.parameters(), ckpt.model.parameters()))
    loss_p, grads_p = _loss_and_grads(plain, cfg, batch)
    loss_c, grads_c = _loss_and_grads(ckpt, cfg, batch)
    assert loss_p == pytest.approx(loss_c, rel=1e-6, abs=1e-7)
    assert grads_p.keys() == grads_c.keys() and len(grads_p) > 20
    worst = 0.0
    for name, g in grads_p.items():
        torch.testing.assert_close(g, grads_c[name], rtol=1e-4, atol=1e-7, msg=lambda m, name=name: f"{name}: {m}")
        worst = max(worst, float((g - grads_c[name]).abs().max()))
    assert all(torch.isfinite(g).all() for g in grads_c.values())
    # evaluation (no grad) is untouched by the flags
    plain.model.eval(); ckpt.model.eval()
    with torch.no_grad():
        a = plain.model.infer_student(batch["images"], observed=batch["views_mass"])
        b = ckpt.model.infer_student(batch["images"], observed=batch["views_mass"])
    assert torch.equal(a["volume"], b["volume"])
    # the checkpointed path really is in use during training: fewer tensors are kept
    kept = {"n": 0}

    def pack(t):
        kept["n"] += 1
        return t

    ckpt.model.train()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        _loss_and_grads(ckpt, cfg, batch)
    n_ckpt = kept["n"]
    plain.model.train()
    kept["n"] = 0
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        _loss_and_grads(plain, cfg, batch)
    assert n_ckpt < 0.7 * kept["n"]


def test_config_profile_enables_checkpointing_for_the_gpu_run():
    from galfold.geolift.config import GeoLiftConfig, kaggle_gpu, smoke_config
    assert GeoLiftConfig().activation_checkpointing is False  # off unless requested
    assert kaggle_gpu().activation_checkpointing is True
    assert smoke_config().activation_checkpointing is False
