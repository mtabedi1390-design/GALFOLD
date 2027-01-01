"""Recovery and multi-session contracts for the GeoLift real-data trainer.

* the throughput calibration takes real optimiser steps; the rebuilt one-cycle
  schedule must cover those steps plus every remaining step of the sized plan;
* a resumed session continues the plan recorded in the checkpoint (epochs,
  curriculum, scheduler, RNG) and never re-calibrates with a new horizon;
* a periodic checkpoint written mid-epoch resumes that epoch at the first batch
  that was not optimised yet (no step repeated, none dropped);
* a request attaches at most one private resume dataset, never notebooktng;
* the evidence gate is bound to the request's cohort size and minimum epochs.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for the GeoLift data contracts")

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _smoke_trainer(out_dir, prefetch: bool):
    """CPU/smoke trainer over 6 galaxies with particles (batch 2 -> 3 batches, step logging on)."""
    from galfold.geolift.config import smoke_config
    from galfold.geolift.data import SyntheticNativePopulation
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cfg = smoke_config()
    cfg.batch_size = 2
    cfg.log_every = 1
    cfg.prefetch_teacher = prefetch
    ds = SyntheticNativePopulation(n_galaxies=6, split="train", target_grid=cfg.target_grid,
                                   image_size=cfg.image_size, return_particles=True,
                                   fractions={"train": 1.0, "validation": 0.0, "test": 0.0})
    assert len(ds) == 6
    torch.manual_seed(cfg.seed)
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    return GeoLiftTrainer(model, cfg, str(out_dir), device="cpu", train_ds=ds)


def _events(out_dir: Path, event: str) -> list:
    path = Path(out_dir) / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("event") == event]


def _fake_report(cohort_size: int = 1000) -> dict:
    n_train, n_val = round(0.8 * cohort_size), round(0.1 * cohort_size)
    splits = {"train": n_train, "validation": n_val, "test": cohort_size - n_train - n_val}
    return {
        "status": "passed", "gpus": [{"name": "Tesla T4"}],
        "geolift_train": {
            "data_tier": "tng50_raw_cutout", "steps": 100 * 3, "epochs_requested": 40, "epochs_done": 3,
            "params": 3329721, "params_per_module": {"encoder": 2588784}, "gpu": "Tesla T4", "gpu_mem_max_mb": 9000.0,
            "grad_finite_steps": 300, "grad_nonfinite_skipped": 0, "wall_s": 1200.0,
            "loss_curves": {"final_train_loss": 12.5, "final_val_tv": 0.7},
            "budget_calibration": {"steps_per_epoch": 100, "epochs_effective": 10},
            "checkpoint_verification": {"best": {"loads_strictly": True, "step": 300}},
            "eval_n_galaxies": splits["test"],
            "splits": {k: {"n": v, "leak": {"overlap": 0}} for k, v in splits.items()},
            "direct_tng_acquisition": {"requested": cohort_size, "acquired": cohort_size, "failed": 0,
                                       "validation_passed": True, "substitutions": 2, "candidates_rejected": 3,
                                       "genuine_star_filter": "GFM_StellarFormationTime>0",
                                       "content_declaration": {"content_class": "intrinsic_stellar_particle_catalogs"}},
            "pretrain_validation": {"cohort_manifest_validation": {"sha256_verified": cohort_size,
                                                                   "dataset_validation_passed": True}},
        },
    }


def test_request_merge_attaches_a_resume_dataset_only_when_requested(tmp_path):
    """A continuation session attaches exactly one private resume dataset and
    never restarts from zero; ordinary requests attach nothing."""
    merge_mod = _load("merge_request_config", "scripts/kaggle/merge_request_config.py")
    base = json.loads((REPO / "infra/kaggle/geolift_train_direct_tng.json").read_text())
    req = json.loads((REPO / "infra/tng/requests/cohort-1000.json").read_text())
    plain = merge_mod.merge(base, req)
    assert plain["dataset_sources"] == [] and plain["resume_from_attached"] is False
    from_request = merge_mod.merge(base, {**req, "resume_dataset_id": "tahaabedi/galfold-geolift-hvae-pr-v2-resume"})
    assert from_request["dataset_sources"] == ["tahaabedi/galfold-geolift-hvae-pr-v2-resume"]
    assert from_request["resume_from_attached"] is True and from_request["cohort_size"] == 1000
    # the dispatch-level override wins over the request field
    overridden = merge_mod.merge(base, {**req, "resume_dataset_id": "tahaabedi/other"},
                                 resume_dataset="tahaabedi/galfold-geolift-hvae-pr-v2-resume")
    assert overridden["dataset_sources"] == ["tahaabedi/galfold-geolift-hvae-pr-v2-resume"]
    for bad in ("tahaabedi/notebooktng", "Not A Handle", "tahaabedi", "https://kaggle.com/tahaabedi/x"):
        with pytest.raises(ValueError):
            merge_mod.merge(base, {**req, "resume_dataset_id": bad})
    # the rendered payload carries the attachment and the resume switch
    import os
    bp = _load("build_payload_resume", "scripts/kaggle/build_payload.py")
    cfg = tmp_path / "merged.json"
    cfg.write_text(json.dumps(from_request))
    os.environ["KAGGLE_KERNEL_ID"] = "tahaabedi/galfold-geolift-hvae-pr-v2"
    out = tmp_path / "payload"
    assert bp.main(["--config", str(cfg), "--template", str(REPO / "infra/kaggle/remote_runner.py"),
                    "--output", str(out), "--commit", "0" * 40]) == 0
    text = (out / "galfold_remote_runner.py").read_text()
    run_config = json.loads(text.split("RUN_CONFIG: dict[str, Any] = json.loads(", 1)[1].split(")\n", 1)[0][1:-1].encode().decode("unicode_escape"))
    assert run_config["resume_from_attached"] is True
    assert json.loads((out / "kernel-metadata.json").read_text())["dataset_sources"] == ["tahaabedi/galfold-geolift-hvae-pr-v2-resume"]


def test_mid_epoch_recovery_checkpoint_resumes_the_interrupted_epoch(tmp_path):
    """A periodic checkpoint written after k batches of an epoch resumes that
    epoch at batch k+1 of the same permutation: no optimiser step is repeated
    and none is dropped, and the resumed weights match the uninterrupted run."""
    ref = _smoke_trainer(tmp_path / "ref", prefetch=False)
    ref.run_epoch(0)
    reference = {k: v.clone() for k, v in ref.model.state_dict().items()}
    assert ref.step == 3

    crashed = _smoke_trainer(tmp_path / "crashed", prefetch=False)
    real_save = crashed.save_checkpoint

    def save_only_after_batch_two(tag="last"):
        if crashed.step == 2:
            real_save(tag)

    crashed.save_checkpoint = save_only_after_batch_two
    crashed.checkpoint_every_s = 0.0
    crashed.run_epoch(0)  # a full epoch here; the only surviving checkpoint is the mid-epoch one
    ck = torch.load(tmp_path / "crashed" / "checkpoint_last.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 2 and ck["epoch"] == 0 and ck["epoch_batches_done"] == 2

    resumed = _smoke_trainer(tmp_path / "resumed", prefetch=False)
    resumed.load_checkpoint(str(tmp_path / "crashed" / "checkpoint_last.pt"))
    assert resumed.step == 2 and resumed.epoch == 0 and resumed._resume_batch_offset == 2
    ep = resumed.run_epoch(0)
    assert resumed.step == 3 and ep["batches"] == 1 and ep["resumed_from_batch"] == 2
    assert len(_events(tmp_path / "resumed", "step")) == 1
    for name, tensor in resumed.model.state_dict().items():
        assert torch.allclose(tensor, reference[name], atol=1e-6, rtol=1e-5), name
    # the epoch-boundary checkpoint that follows is a clean boundary again
    resumed._epoch_batches_done = 0
    resumed.save_checkpoint("last")
    ck2 = torch.load(tmp_path / "resumed" / "checkpoint_last.pt", map_location="cpu", weights_only=False)
    assert ck2["epoch_batches_done"] == 0 and ck2["step"] == 3
    # a boundary checkpoint resumes at the NEXT epoch
    fresh = _smoke_trainer(tmp_path / "fresh", prefetch=False)
    fresh.load_checkpoint(str(tmp_path / "resumed" / "checkpoint_last.pt"))
    assert fresh.epoch == 1 and fresh._resume_batch_offset == 0


def test_evidence_gate_enforces_a_production_minimum_epoch_count():
    """The gate is bound to the request's cohort size AND minimum schedule: a
    production cohort cannot pass with a probe-sized training schedule."""
    gate = _load("verify_real_data_evidence_min", "scripts/kaggle/verify_real_data_evidence.py")
    probe = _fake_report(8)
    assert gate.verify(probe, 8, min_epochs=1)["passed"]
    assert not gate.verify(probe, 1000, min_epochs=1)["passed"]  # a probe is never the full cohort
    production = _fake_report(1000)
    assert gate.verify(production, 1000, min_epochs=1)["passed"]
    short = gate.verify(production, 1000, min_epochs=10)
    assert not short["passed"] and any("full epoch" in p for p in short["problems"])
    production["geolift_train"]["steps"] = 100 * 10
    assert gate.verify(production, 1000, min_epochs=10)["passed"]


def test_resumed_session_continues_the_calibrated_plan_without_recalibrating(tmp_path):
    """With --budget-from-throughput, the first session sizes the epoch budget
    and the one-cycle schedule from measured steps; a resumed session must
    continue that plan (restored epochs/curriculum/scheduler) instead of
    re-calibrating, which would rebuild the LR schedule with a new horizon."""
    import subprocess, sys
    out1, out2 = tmp_path / "s1", tmp_path / "s2"
    common = [sys.executable, str(REPO / "scripts/experiments/geolift_train.py"), "--variant", "smoke",
              "--data-tier", "synthetic", "--n-galaxies", "6", "--batch-size", "2", "--epochs", "3",
              "--budget-from-throughput", "--time-budget-s", "600", "--eval-reserve-s", "1", "--no-eval"]
    # session 1 stops after its first epoch (max_steps is checked at epoch end)
    p1 = subprocess.run(common + ["--out", str(out1), "--max-steps", "1"], capture_output=True, text=True, timeout=900)
    assert p1.returncode == 0, p1.stderr[-3000:]
    s1 = json.loads((out1 / "summary.json").read_text())
    spe = int(s1["budget_calibration"]["steps_per_epoch"])
    assert spe >= 2 and s1["stopped"] == "max_steps"
    assert s1["steps"] == spe + spe  # calibration steps + one full epoch
    cal = s1["budget_calibration"]
    assert cal["epochs_effective"] == 3
    assert cal["one_cycle_total_steps"] == 3 * spe  # smoke has no one-cycle schedule: constructor horizon
    events1 = [json.loads(l) for l in (out1 / "events.jsonl").read_text().splitlines()]
    assert sum(e["event"] == "budget_calibration" for e in events1) == 1
    # the kernel runner publishes the recovery checkpoint beside the event log
    # under its output names; the resume dataset carries exactly these two files
    attached = tmp_path / "resume-dataset"
    attached.mkdir()
    shutil.copyfile(out1 / "checkpoint_last.pt", attached / "geolift_checkpoint_last.pt")
    shutil.copyfile(out1 / "events.jsonl", attached / "geolift_events.jsonl")
    # session 2: tiny budget on purpose; a re-calibration would shrink the plan
    p2 = subprocess.run(common + ["--out", str(out2), "--time-budget-s", "120",
                                  "--resume-from", str(attached / "geolift_checkpoint_last.pt")],
                        capture_output=True, text=True, timeout=900)
    assert p2.returncode == 0, p2.stderr[-3000:]
    s2 = json.loads((out2 / "summary.json").read_text())
    assert s2["resume_from"] == str(attached / "geolift_checkpoint_last.pt")
    assert s2["budget_calibration"]["resumed"] is True
    assert s2["budget_calibration"]["planned_epochs"] == 3
    assert s2["budget_calibration"]["one_cycle_total_steps"] == 3 * spe
    assert s2["steps"] == spe + 3 * spe and s2["stopped"] == "epochs"  # the plan completes exactly once
    events2 = [json.loads(l) for l in (out2 / "events.jsonl").read_text().splitlines()]
    assert sum(e["event"] == "budget_calibration" for e in events2) == 1  # only the inherited history
    epochs = [e for e in events2 if e["event"] == "epoch"]
    assert [e["epoch"] for e in epochs] == [0, 1, 2] and all(e["batches"] == spe for e in epochs)
    assert [e["steps"] for e in events2 if e["event"] == "train_end"][-1] == spe + 3 * spe


def test_calibrated_one_cycle_schedule_covers_calibration_steps_plus_the_plan(tmp_path):
    """Regression: the throughput calibration takes real optimiser steps that
    advance the schedule; the rebuilt one-cycle horizon must include them plus
    every step of the sized plan, or OneCycleLR raises on the final epoch."""
    import importlib
    from galfold.geolift.data import SyntheticNativePopulation
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cli = _load("geolift_train_cli", "scripts/experiments/geolift_train.py")
    cfg = cli.smoke_config()
    cfg.one_cycle = True  # the production profile; the smoke default hides the horizon bug
    cfg.batch_size = 2
    cfg.epochs = 3
    ds = SyntheticNativePopulation(n_galaxies=6, split="train", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                   return_particles=True, fractions={"train": 1.0, "validation": 0.0, "test": 0.0})
    val = SyntheticNativePopulation(n_galaxies=2, split="validation", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                    fractions={"train": 0.0, "validation": 1.0, "test": 0.0})
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    trainer = GeoLiftTrainer(model, cfg, str(tmp_path), device="cpu", train_ds=ds, val_ds=val)
    cal = cli.calibrate_budget(trainer, cfg, time_budget_s=600.0, eval_reserve_s=1.0, n_steps=2)
    spe = cal["steps_per_epoch"]
    assert spe == 3 and cal["steps_measured"] == 2
    assert trainer.step == 2 and cfg.epochs == 3
    assert trainer.total_steps == trainer.sched.total_steps == 2 + 3 * spe
    res = trainer.train(epochs=cfg.epochs)
    assert res["stopped"] == "epochs" and trainer.step == trainer.total_steps
    # the schedule annealed to its end: final LR is at the floor, not the peak
    final_lr = trainer.opt.param_groups[0]["lr"]
    assert final_lr < cfg.lr * 0.05


def test_batch_fit_halves_on_cuda_oom_and_resizes_the_plan(tmp_path, monkeypatch):
    """On CUDA the configured batch can exceed the device (measured: one sample of
    the production grid-32 profile needs several GB). The calibration probes the
    configured batch with a genuine step, halves it on out-of-memory (that
    attempt is rolled back: no optimiser step happened), also halves when a step
    runs but allocates more than 80% of the device, keeps every step that ran,
    and sizes steps-per-epoch and the one-cycle horizon for the effective batch."""
    import types
    from galfold.geolift.data import SyntheticNativePopulation
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cli = _load("geolift_train_cli", "scripts/experiments/geolift_train.py")
    cfg = cli.smoke_config()
    cfg.one_cycle, cfg.batch_size, cfg.epochs = True, 8, 3
    ds = SyntheticNativePopulation(n_galaxies=8, split="train", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                   return_particles=True, fractions={"train": 1.0, "validation": 0.0, "test": 0.0})
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    trainer = GeoLiftTrainer(model, cfg, str(tmp_path), device="cpu", train_ds=ds, val_ds=None)
    # a fake 16 GiB device: the genuine step runs on the CPU but is charged 6 GB per
    # sample, so batch 8 raises out-of-memory and batch 4 exceeds the 80% fraction
    real_step = trainer.train_step
    charged = {}

    def fake_step(batch, epoch, teacher_states=None, **accum):
        bs = int(batch["images"].shape[0])
        if bs > 4:
            raise torch.cuda.OutOfMemoryError("fake device")
        charged["mb"] = 6000 * bs
        return real_step(batch, epoch, teacher_states=teacher_states, **accum)

    monkeypatch.setattr(trainer, "train_step", fake_step)
    trainer.use_cuda = True
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: charged["mb"] * 2 ** 20)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda *a, **k: types.SimpleNamespace(total_memory=int(16 * 2 ** 30)))
    cal = cli.calibrate_budget(trainer, cfg, time_budget_s=600.0, eval_reserve_s=1.0, n_steps=2)
    attempts = cal["batch_fit_attempts"]
    assert [a["batch_size"] for a in attempts] == [8, 4, 2]
    assert [a["outcome"] for a in attempts] == ["oom", "above_fraction", "fits"]
    assert cal["batch_size_configured"] == 8 and cal["batch_size_effective"] == cfg.batch_size == 2
    assert cal["gpu_mem_total_mb"] == pytest.approx(16 * 1024)
    # the configured EFFECTIVE batch of 8 is kept: 4 micro-batches of the fitted size 2
    # per optimiser update, so an epoch of 8 galaxies is still 1 update
    assert cal["grad_accum"] == cfg.grad_accum == 4 and cal["effective_batch_size"] == 8
    assert cal["steps_per_epoch"] == trainer.steps_per_epoch == 1
    # the out-of-memory attempt is not a step; the batch-4 and batch-2 probe steps are real
    # and kept (2), plus one timed calibration update (4 micro-batches)
    assert trainer.step == 3 == cal["steps_measured"] + 2
    assert trainer.total_steps == trainer.sched.total_steps == trainer.step + 3 * 1
    # off CUDA nothing is probed and the configured batch is kept
    trainer2 = GeoLiftTrainer(GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3}), cfg, str(tmp_path / "b"),
                              device="cpu", train_ds=ds, val_ds=None)
    fit = cli.fit_batch_size(trainer2, cfg, list(range(len(ds))), ds)
    assert fit == {"probed": False, "batch_size_configured": 2, "batch_size_effective": 2, "batch_fit_attempts": []}
    assert trainer2.step == 0


def test_cli_records_weight_change_and_performs_the_resume_drill(tmp_path):
    """The run summary proves optimiser updates (weights changed) and, when asked,
    performs the recovery drill: reload checkpoint_last (weights, optimizer, scheduler,
    RNG, step) and take one more update from it."""
    cli = _load("geolift_train_cli_drill", "scripts/experiments/geolift_train.py")
    out = tmp_path / "run"
    rc = cli.main(["--variant", "smoke", "--data-tier", "synthetic", "--n-galaxies", "6", "--out", str(out),
                   "--device", "cpu", "--epochs", "2", "--max-steps", "3", "--resume-drill", "--no-eval"])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    steps = summary["steps"]
    assert steps >= 3 and summary["grad_finite_steps"] == steps  # the drill's update is not counted as training
    assert summary["parameter_change"]["changed"] and summary["parameter_change"]["l2_rel_change"] > 0
    drill = summary["resume_drill"]
    assert drill["performed"] and drill["checkpoint_step"] == steps and drill["step_after_update"] == steps + 1
    assert drill["update_taken"] and drill["params_changed_after_reload"] and drill["optimizer_state_restored"]
    assert drill["restored"]["step"] == steps and drill["restored"]["optimizer_state_entries"] > 0
    assert drill["grad_finite"] == 1.0
    # the checkpoints still hold the finished training (step 3), not the drill
    ck = torch.load(out / "checkpoint_last.pt", map_location="cpu", weights_only=False)
    assert int(ck["step"]) == steps
    # without the flag nothing is reloaded
    out2 = tmp_path / "run2"
    assert cli.main(["--variant", "smoke", "--data-tier", "synthetic", "--n-galaxies", "6", "--out", str(out2),
                     "--device", "cpu", "--epochs", "1", "--max-steps", "1", "--no-eval"]) == 0
    assert json.loads((out2 / "summary.json").read_text())["resume_drill"] == {"performed": False, "reason": "not requested"}
