"""Training-system tests on SYNTHETIC npz data (labelled; no real cohort).

The synthetic fixture reproduces the verified npz contract exactly
(volume (G,G,G); views (3,G,G) with views[k] == volume.sum(axis=k);
rotation (3,3)) so the trainer path is the real code path end-to-end.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.config import GeoLiftConfig, cpu_small, kaggle_gpu, \
    smoke_config
from galfold.geolift.model import GeoLiftHVAEPR
from galfold.geolift.training import (
    GeoLiftTrainer, nll_density, normalized_fraction,
)

G = 32  # real-cohort volume/view resolution


def _write_synthetic_npz(root, n=12, seed=0):
    root = root / "synthetic_npz"
    root.mkdir(exist_ok=True)
    for i in range(n):
        rng = np.random.default_rng(seed + i)
        r = np.sqrt(((rng.random((G, G, G, 3)) - 0.5) ** 2).sum(-1))
        vol = (1.0 / (r + 0.2) ** 3)
        vol = (vol / vol.sum() * 1e10).astype(np.float32)
        views = np.stack([vol.sum(axis=k) for k in range(3)]).astype(np.float32)
        np.savez(root / f"galaxy_{1000 + i}.npz",
                 volume=vol, views=views,
                 rotation=np.eye(3, dtype=np.float32))
    return root


def _cfg(**kw):
    cfg = GeoLiftConfig(grid=8, target_grid=G, width=16, latent_channels=8,
                        pair_layers=1, recycling_iterations=1, batch_size=2,
                        epochs=1, max_files=12, use_teacher=True,
                        use_sample=False, log_every=1)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_normalized_fraction_and_nll():
    v = torch.rand(2, 4, 4, 4) * 1e9
    f = normalized_fraction(v)
    assert torch.allclose(f.sum(dim=(-3, -2, -1)), torch.ones(2), atol=1e-5)
    pred = torch.full((2, 64), 1.0 / 64)
    tgt = torch.full((2, 64), 1.0 / 64)
    lv = torch.zeros(2, 64)
    nll = nll_density(pred, tgt, lv)
    assert float(nll) == pytest.approx(0.5 * float(np.log(2 * np.pi)), rel=1e-3)
    assert float(nll_density(pred, tgt + 0.1, lv)) > float(nll)


def test_config_presets_are_distinct_and_complete():
    smoke, cpu, gpu = smoke_config(), cpu_small(), kaggle_gpu()
    assert smoke.target_grid < cpu.target_grid < gpu.target_grid
    for cfg in (smoke, cpu, gpu):
        kw = cfg.model_kwargs()
        assert {"image_size", "grid", "width", "latent_channels", "coarse",
                "fine", "target_grid", "half_extent"} <= set(kw)


def test_trainer_runs_end_to_end(tmp_path):
    """Full teacher-assisted training loop: forward, losses, backward,
    checkpoint, JSONL event log — on synthetic npz with the real code path."""
    root = _write_synthetic_npz(tmp_path)
    cfg = _cfg()
    model = GeoLiftHVAEPR(**cfg.model_kwargs())
    trainer = GeoLiftTrainer(model, str(root), cfg, str(tmp_path / "run"))
    hist = trainer.train(epochs=1, quiet=True)
    # JSONL event log written with train_start + epoch records
    events = [json.loads(l) for l in
              (tmp_path / "run" / "events.jsonl").read_text().splitlines()]
    kinds = {e["event"] for e in events}
    assert "train_start" in kinds and "epoch" in kinds
    start = [e for e in events if e["event"] == "train_start"][0]
    assert start["leak"]["overlap"] == 0
    # loss decomposition logged per component
    ep = [e for e in events if e["event"] == "epoch"][0]
    for key in ("loss", "nll", "logmass", "kl", "view_rel_mse", "teacher",
                "conservation_err"):
        assert key in ep and np.isfinite(ep[key])
    # conservation monitored, never penalized: exact by construction
    assert ep["conservation_err"] < 1e-4
    assert np.isfinite(ep["loss"])
    # checkpoint saved and reloadable
    ck_path = tmp_path / "run" / "checkpoint.pt"
    assert ck_path.is_file()
    model2 = GeoLiftHVAEPR(**cfg.model_kwargs())
    ck = GeoLiftTrainer.load_checkpoint(model2, ck_path)
    assert ck["epochs_done"] == 1 and ck["steps"] >= 3
    assert model2(torch.rand(1, 3, 1, 32, 32))["volume"].shape[-1] == G


def test_teacher_distillation_logged_when_enabled(tmp_path):
    root = _write_synthetic_npz(tmp_path)
    cfg = _cfg()
    model = GeoLiftHVAEPR(**cfg.model_kwargs())
    trainer = GeoLiftTrainer(model, str(root), cfg, str(tmp_path / "run_t"))
    trainer.train(epochs=1, quiet=True)
    events = [json.loads(l) for l in
              (tmp_path / "run_t" / "events.jsonl").read_text().splitlines()]
    ep = [e for e in events if e["event"] == "epoch"][0]
    # use_teacher=True: distillation term is present (>= 0, finite)
    assert np.isfinite(ep["teacher"])


def test_trainer_student_mode_without_teacher(tmp_path):
    """use_teacher=False must run the pure STUDENT path end-to-end."""
    root = _write_synthetic_npz(tmp_path)
    cfg = _cfg(use_teacher=False)
    model = GeoLiftHVAEPR(**cfg.model_kwargs())
    trainer = GeoLiftTrainer(model, str(root), cfg, str(tmp_path / "run_s"))
    trainer.train(epochs=1, quiet=True)
    events = [json.loads(l) for l in
              (tmp_path / "run_s" / "events.jsonl").read_text().splitlines()]
    ep = [e for e in events if e["event"] == "epoch"][0]
    assert np.isfinite(ep["loss"]) and ep["teacher"] == 0.0


def test_trainer_handles_target_grid_below_dataset_grid(tmp_path):
    """Regression: target_grid (16) != npz volume grid (32) must not crash
    (mass-conserving resize of targets/observations; the smoke preset path)."""
    root = _write_synthetic_npz(tmp_path)
    cfg = _cfg(target_grid=16)
    model = GeoLiftHVAEPR(**cfg.model_kwargs())
    trainer = GeoLiftTrainer(model, str(root), cfg, str(tmp_path / "run16"))
    trainer.train(epochs=1, quiet=True)
    events = [json.loads(l) for l in
              (tmp_path / "run16" / "events.jsonl").read_text().splitlines()]
    ep = [e for e in events if e["event"] == "epoch"][0]
    assert np.isfinite(ep["loss"]) and np.isfinite(ep["nll"])
    assert np.isfinite(ep["view_rel_mse"])
    assert ep["conservation_err"] < 1e-4
