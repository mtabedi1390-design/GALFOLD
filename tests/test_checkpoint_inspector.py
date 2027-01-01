"""The workflow's recovery-checkpoint check must run on a host without PyTorch.

scripts/kaggle/inspect_checkpoint_stdlib.py reads the structure of a
torch.save archive (keys, epoch/step, planned epochs) with the standard
library only, so the GitHub runner never installs torch to validate a
checkpoint before publishing it as a resume dataset.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "kaggle" / "inspect_checkpoint_stdlib.py"

_BLOCK_TORCH = """
import sys, runpy
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "numpy"):
            raise ImportError("BLOCKED: " + name)
        return None
sys.meta_path.insert(0, Block())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _run_without_torch(*args):
    return subprocess.run([sys.executable, "-I", "-c", _BLOCK_TORCH, str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True, timeout=300)


def _one_cycle_checkpoint(out: Path) -> Path:
    spec = importlib.util.spec_from_file_location("geolift_train_cli", REPO / "scripts/experiments/geolift_train.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    from galfold.geolift.data import SyntheticNativePopulation
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cfg = cli.smoke_config()
    cfg.one_cycle, cfg.batch_size, cfg.epochs = True, 2, 3  # the production profile shape
    ds = SyntheticNativePopulation(n_galaxies=6, split="train", target_grid=cfg.target_grid, image_size=cfg.image_size,
                                   return_particles=True, fractions={"train": 1.0, "validation": 0.0, "test": 0.0})
    trainer = GeoLiftTrainer(GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3}), cfg, str(out), device="cpu", train_ds=ds)
    cli.calibrate_budget(trainer, cfg, 600.0, 1.0, n_steps=2)
    trainer.save_checkpoint("last")
    return out / "checkpoint_last.pt"


def test_structure_is_read_without_torch_or_numpy(tmp_path):
    # building the fixture checkpoint needs torch; the no-torch CI job skips this
    # test and still runs the torch-free rejection test below
    pytest.importorskip("torch", reason="building the fixture checkpoint needs PyTorch")
    ckpt = _one_cycle_checkpoint(tmp_path / "run")
    required = ["--require", "model", "optimizer", "scheduler", "scaler", "epoch", "step", "rng", "config"]
    ok = _run_without_torch(ckpt, *required)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "planned_epochs=3" in ok.stdout and "one_cycle=True" in ok.stdout and "'step': 2" in ok.stdout
    # a checkpoint without a required section (a run without a one-cycle schedule
    # stores scheduler=None) is rejected, never silently published
    import torch
    stripped = torch.load(ckpt, map_location="cpu", weights_only=False)
    stripped["scheduler"] = None
    no_schedule = tmp_path / "no_schedule.pt"
    torch.save(stripped, no_schedule)
    missing = _run_without_torch(no_schedule, *required)
    assert missing.returncode == 1 and "lacks ['scheduler']" in missing.stdout


def test_non_checkpoints_are_rejected(tmp_path):
    bogus = tmp_path / "bogus.zip"
    with zipfile.ZipFile(bogus, "w") as zf:
        zf.writestr("x", "y")
    for path in (bogus, tmp_path / "missing.pt"):
        res = _run_without_torch(path)
        assert res.returncode == 1 and "unreadable checkpoint" in res.stdout
