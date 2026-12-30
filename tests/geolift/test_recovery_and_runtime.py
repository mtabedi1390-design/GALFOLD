"""Recovery, runtime validation and integrity guards for the real-data training path.

Covers: fail-closed data-tier discovery (no silent synthetic substitution),
recovery-checkpoint discovery, finite-gradient guards, wall-clock recovery
checkpoints with complete state, best-checkpoint protection, dataset manifest
hashing (resume refused on different data), loss-curve export and the
per-galaxy outlier/enclosed-mass summary.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for the GeoLift training contracts")

REPO = Path(__file__).resolve().parents[2]


def _load_runner():
    spec = importlib.util.spec_from_file_location("remote_runner", REPO / "infra" / "kaggle" / "remote_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_cli():
    spec = importlib.util.spec_from_file_location("geolift_train_cli", REPO / "scripts" / "experiments" / "geolift_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_data_tier_discovery_is_fail_closed(tmp_path):
    rr = _load_runner()
    assert rr.discover_data_tier(tmp_path)[:2] == ("synthetic_native", None)
    with pytest.raises(RuntimeError, match="never substituted"):
        rr.discover_data_tier(tmp_path, "tng50_raw_cutout")
    ds = tmp_path / "cohort"; ds.mkdir(); (ds / "1.hdf5").write_bytes(b"x")
    tier, root, attached = rr.discover_data_tier(tmp_path, "tng50_raw_cutout")
    assert tier == "tng50_raw_cutout" and root == str(ds) and attached == ["cohort"]
    assert rr.find_resume_checkpoint(tmp_path) is None
    (tmp_path / "resume").mkdir(); (tmp_path / "resume" / "geolift_checkpoint_last.pt").write_bytes(b"x")
    assert rr.find_resume_checkpoint(tmp_path).name == "geolift_checkpoint_last.pt"


def _tiny_setup(tmp_path, **cfg_over):
    from galfold.geolift.config import smoke_config
    from galfold.geolift.data import SyntheticNativePopulation
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cfg = smoke_config()
    for k, v in cfg_over.items():
        setattr(cfg, k, v)
    train = SyntheticNativePopulation(n_galaxies=6, split="train", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                      n_views=3, realisations_per_family=1, return_particles=True, max_particles=2000)
    val = SyntheticNativePopulation(n_galaxies=6, split="validation", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                    n_views=3, realisations_per_family=1, return_particles=False, max_particles=2000)
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    trainer = GeoLiftTrainer(model, cfg, str(tmp_path), device="cpu", train_ds=train, val_ds=val)
    return trainer, cfg, train


def test_non_finite_gradients_are_skipped_and_counted(tmp_path):
    trainer, cfg, train = _tiny_setup(tmp_path, batch_size=2)
    from galfold.geolift.data import batch_collate
    batch = batch_collate([train[0], train[1]])
    before = [p.detach().clone() for p in trainer.model.parameters()]
    # (a) finite loss, poisoned gradient: the optimiser step is skipped and counted
    handle = next(trainer.model.parameters()).register_hook(lambda g: torch.full_like(g, float("nan")))
    parts = trainer.train_step(batch, epoch=1)
    handle.remove()
    assert parts["step_skipped"] == 1.0 and parts["grad_finite"] == 0.0
    assert trainer.grad_nonfinite_skipped == 1 and trainer.grad_finite_steps == 0
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
    # (b) non-finite loss: never reaches backward, counted as skipped
    orig = trainer._losses
    trainer._losses = lambda *a, **k: (torch.tensor(float("nan")), {"loss": float("nan")})
    parts = trainer.train_step(batch, epoch=1)
    trainer._losses = orig
    assert parts["step_skipped"] == 1.0 and trainer.grad_nonfinite_skipped == 2
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.model.parameters()))
    # (c) a clean step still trains and is counted as finite
    parts = trainer.train_step(batch, epoch=1)
    assert parts["step_skipped"] == 0.0 and trainer.grad_finite_steps == 1


def test_recovery_checkpoint_is_complete_and_wall_clock_scheduled(tmp_path):
    trainer, cfg, train = _tiny_setup(tmp_path, batch_size=2, checkpoint_every_s=0.0)
    trainer.dataset_manifest = {"data_tier": "synthetic_native", "manifest_sha256": "abc"}
    trainer.run_metadata = {"git_commit": "deadbeef"}
    res = trainer.train(epochs=1, quiet=True)
    assert trainer.checkpoint_saves >= 1 and res["steps"] > 0
    ck = torch.load(tmp_path / "checkpoint_last.pt", map_location="cpu", weights_only=False)
    for key in ("model", "optimizer", "scaler", "epoch", "step", "best", "config", "rng",
                "dataset_manifest", "run_metadata", "checkpoint_format"):
        assert key in ck
    assert ck["dataset_manifest"]["manifest_sha256"] == "abc" and ck["run_metadata"]["git_commit"] == "deadbeef"
    assert ck["checkpoint_format"] == 2 and ck["step"] == trainer.step
    assert not (tmp_path / "checkpoint_last.pt.tmp").exists()


def test_best_checkpoint_is_never_overwritten_by_a_worse_validation(tmp_path):
    trainer, cfg, train = _tiny_setup(tmp_path, batch_size=2)
    seq = iter([{"val_tv": 0.5}, {"val_tv": 0.7}, {"val_tv": 0.6}])
    trainer.validate = lambda: next(seq)
    trainer.train(epochs=3, quiet=True)
    assert trainer.best["epoch"] == 0 and trainer.best["metric"] == 0.5
    ck = torch.load(tmp_path / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    assert ck["epoch"] == 0  # epochs 1 and 2 were worse and did not replace it


def test_cli_helpers_manifest_hash_loss_curves_and_real_batch_check(tmp_path):
    cli = _load_cli()
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join(json.dumps(r) for r in [
        {"event": "train_start"}, {"event": "epoch", "epoch": 0, "stage": "teacher_assisted", "loss": 1.0, "nll": 0.5, "grad_norm": 1.0},
        {"event": "validation", "epoch": 0, "val_tv": 0.9, "val_mass_rel_err": 0.2},
        {"event": "epoch", "epoch": 1, "stage": "student", "loss": 0.8, "nll": 0.4, "grad_norm": 0.9},
        {"event": "validation", "epoch": 1, "val_tv": 0.85, "val_mass_rel_err": 0.1}]) + "\n")
    curves = cli.loss_curves(events, tmp_path / "loss_curves.csv")
    assert curves["epochs_logged"] == 2 and curves["final_train_loss"] == 0.8 and curves["final_val_tv"] == 0.85
    text = (tmp_path / "loss_curves.csv").read_text().splitlines()
    assert text[0].startswith("epoch,stage,train_loss,train_nll") and "val_tv" in text[0]
    assert len(text) == 3 and text[2].startswith("1,student,0.8")
    # dataset manifest hash: stable for identical content, different when the manifest changes
    class A:
        root = str(tmp_path)
    (tmp_path / "1.hdf5").write_bytes(b"x")
    (tmp_path / "manifest.json").write_text('{"a": 1}')
    class DS:
        def __len__(self):
            return 3
    m1 = cli.dataset_manifest({"tier": "tng50_raw_cutout"}, A, DS())
    m2 = cli.dataset_manifest({"tier": "tng50_raw_cutout"}, A, DS())
    (tmp_path / "manifest.json").write_text('{"a": 2}')
    m3 = cli.dataset_manifest({"tier": "tng50_raw_cutout"}, A, DS())
    assert m1["manifest_sha256"] == m2["manifest_sha256"] != m3["manifest_sha256"]
    assert m1["real_data"] and m1["n_files"] == 1
    assert cli.verify_real_batches(DS(), {"tier": "synthetic_native"})["all_real"] is None


def test_outlier_summary_ranks_galaxies_and_summarises_enclosed_mass():
    from galfold.geolift.evaluation import outlier_summary
    rows = [{"subhalo_id": 1, "tv": 0.9, "mass_rel_err": 0.3, "mass_fraction_in_box": 0.6},
            {"subhalo_id": 2, "tv": 0.2, "mass_rel_err": 0.1, "mass_fraction_in_box": 0.95},
            {"subhalo_id": 3, "tv": 0.5, "mass_rel_err": 0.2, "mass_fraction_in_box": 0.8}]
    out = outlier_summary(rows)
    assert [w["id"] for w in out["worst_tv"]] == [1, 3, 2] and out["best_tv"][0]["id"] == 2
    assert out["enclosed_mass_fraction"]["min"] == 0.6 and out["enclosed_mass_fraction"]["median"] == 0.8


def test_evaluation_of_an_empty_split_is_explicit_not_a_crash(tmp_path):
    from galfold.geolift.config import smoke_config
    from galfold.geolift.evaluation import evaluate_dataset
    from galfold.geolift.model import GeoLiftHVAEPR
    cfg = smoke_config()
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    import torch.utils.data

    class Empty(torch.utils.data.Dataset):
        def __len__(self):
            return 0

        def __getitem__(self, i):
            raise IndexError

    out = evaluate_dataset(model, torch.utils.data.DataLoader(Empty(), batch_size=2), device="cpu",
                           half_extent=cfg.half_extent)
    assert out["per_galaxy"] == [] and out["aggregate"] == {} and "nothing was evaluated" in out["note"]
