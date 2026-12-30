"""End-to-end simulation of the dedicated Kaggle kernel on this machine.

The workflow renders ``infra/kaggle/remote_runner.py`` through
``scripts/kaggle/build_payload.py`` and Kaggle executes the result. This test
does exactly that against a temporary git checkout and the in-process fake TNG
API: the rendered kernel script must run to completion (secret probe, direct
acquisition with a substitution, SHA-256 validation of every catalog, pretrain
validation, throughput-calibrated training on the CPU/smoke profile, held-out
evaluation, artefact copying) and its ``runtime_report.json`` must pass the
workflow's real-data evidence gate.

Nothing here touches Kaggle or the TNG API; the profile is CPU/smoke so the
numbers are not a training result.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from geolift.fake_tng_api import FakeTNGAPI, make_catalogue  # tests/geolift is a package
from galfold.splits import split_counts

REPO = Path(__file__).resolve().parents[2]
COHORT = 8


def _temp_checkout(tmp_path: Path) -> str:
    """A minimal git repository holding the sources the kernel clones and checks out."""
    src = tmp_path / "checkout"
    src.mkdir()
    for name in ("src", "scripts", "infra", "pyproject.toml", "README.md", "LICENSE"):
        s = REPO / name
        if s.is_dir():
            shutil.copytree(s, src / name, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        else:
            shutil.copy2(s, src / name)
    (src / "tests" / "geolift").mkdir(parents=True)
    shutil.copy2(REPO / "tests" / "geolift" / "fake_tng_api.py", src / "tests" / "geolift" / "fake_tng_api.py")
    env = {**os.environ, "GIT_AUTHOR_NAME": "sim", "GIT_AUTHOR_EMAIL": "sim@local", "GIT_COMMITTER_NAME": "sim",
           "GIT_COMMITTER_EMAIL": "sim@local"}
    git = ["git", "-C", str(src)]
    subprocess.run(git + ["init", "-q"], check=True, env=env)
    subprocess.run(git + ["add", "-A"], check=True, env=env)
    subprocess.run(git + ["commit", "-q", "-m", "simulation checkout"], check=True, env=env)
    return subprocess.check_output(git + ["rev-parse", "HEAD"], text=True, env=env).strip()


def test_rendered_kernel_runs_end_to_end_and_passes_the_evidence_gate(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("h5py")
    sha = _temp_checkout(tmp_path)
    sim = tmp_path / "sim"
    work, tmp_root, hook = sim / "working", sim / "tmp", sim / "hook"
    for d in (work, tmp_root, hook):
        d.mkdir(parents=True)
    # fake kaggle_secrets add-on + a hook that points galfold.cohort at the fake API
    (hook / "kaggle_secrets.py").write_text(
        "class UserSecretsClient:\n"
        "    def get_secret(self, name):\n"
        "        if name == 'TNG_API_KEY':\n"
        "            return 'fake-key-123'\n"
        "        raise RuntimeError('UnknownSecretException: ' + name)\n")
    catalogue = make_catalogue(3 * COHORT + 6, particles_per_galaxy=30000, seed=0)
    api = FakeTNGAPI(catalogue, particles_per_galaxy=30000, seed=0, fail_status={catalogue[5]["subhalo_id"]: 404})
    base = api.start()
    (hook / "sitecustomize.py").write_text(
        "import os\n"
        "import galfold.cohort as _C\n"
        "_C.API = os.environ['FAKE_TNG_API_BASE'] + '/api'\n"
        "_C.CATALOGUE_URL = os.environ['FAKE_TNG_API_BASE'] + '/files/data/baes24_tng50_skirt_atlas.txt'\n")
    try:
        cfg = {"kernel_title": "GALFOLD GeoLift HVAE PR v2 (sim)", "mode": "geolift_train", "accelerator": "NvidiaTeslaT4",
               "enable_gpu": False, "device": "cpu", "variant": "smoke", "enable_internet": True, "dataset_sources": [],
               "direct_tng_acquisition": True, "cohort_size": COHORT, "cohort_seed": 20261228, "acquisition_workers": 2,
               "request_interval_s": 0, "storage_dtype": "float32", "cohort_location": "tmp",
               "expect_data_tier": "tng50_raw_cutout", "time_budget_s": None, "kernel_run_timeout_seconds": 1800,
               "kernel_reserve_s": 300, "budget_from_throughput": True, "eval_reserve_s": 60, "eval_max_galaxies": 0,
               "n_galaxies": COHORT, "epochs": 2, "run_tests": False, "n_views": 3, "half_extent_kpc": 24, "batch_size": 2}
        cfg_path = sim / "cfg.json"
        cfg_path.write_text(json.dumps(cfg))
        payload = sim / "payload"
        subprocess.run([sys.executable, str(REPO / "scripts/kaggle/build_payload.py"), "--config", str(cfg_path),
                        "--template", str(REPO / "infra/kaggle/remote_runner.py"), "--output", str(payload),
                        "--commit", sha, "--repository", str(tmp_path / "checkout")], check=True,
                       env={**os.environ, "KAGGLE_KERNEL_ID": "tahaabedi/galfold-geolift-hvae-pr-v2"})
        run_env = {**os.environ, "GALFOLD_KERNEL_WORKDIR": str(work), "GALFOLD_KERNEL_TMPDIR": str(tmp_root),
                   "PYTHONPATH": str(hook), "FAKE_TNG_API_BASE": base}
        proc = subprocess.run([sys.executable, str(payload / "galfold_remote_runner.py")], env=run_env, cwd=str(sim),
                              capture_output=True, text=True, timeout=1500)
        out = work / "galfold-run"
        log = proc.stdout + proc.stderr
        assert proc.returncode == 0, log[-4000:]
        assert not (out / "failure.txt").exists()
        report = json.loads((out / "runtime_report.json").read_text(encoding="utf-8"))
        assert report["status"] == "passed" and report["checked_out_commit"] == sha
        assert report["kaggle_notebook_secret_TNG_API_KEY"] == "present"
        acq = report["direct_tng_acquisition"]
        assert acq["requested"] == COHORT and acq["acquired"] == COHORT and acq["failed"] == 0
        assert acq["substitutions"] == 1 and acq["validation_passed"] is True
        assert "fake-key-123" not in log  # the secret value is never logged
        train = report["geolift_train"]
        assert train["data_tier"] == "tng50_raw_cutout" and train["steps"] >= 1
        assert {k: v["n"] for k, v in train["splits"].items()} == split_counts(COHORT, {"train": 0.8, "validation": 0.1, "test": 0.1})
        assert train["eval_n_galaxies"] == split_counts(COHORT, {"train": 0.8, "validation": 0.1, "test": 0.1})["test"]
        for name in ("geolift_summary.json", "geolift_checkpoint_best.pt", "geolift_checkpoint_last.pt",
                     "geolift_loss_curves.csv", "direct_tng_manifest.json", "direct_tng_validation.json"):
            assert (out / name).exists(), name
        # the HDF5 cohort lives on the ephemeral disk, not in the saved output
        assert not list(out.glob("*.hdf5")) and list((tmp_root / "galfold" / "tng_cutouts").glob("*.hdf5"))
        from importlib.util import module_from_spec, spec_from_file_location
        spec = spec_from_file_location("verify_real_data_evidence", REPO / "scripts/kaggle/verify_real_data_evidence.py")
        gate = module_from_spec(spec)
        spec.loader.exec_module(gate)
        result = gate.verify(report, COHORT, min_epochs=1)
        assert result["passed"], result["problems"]
    finally:
        api.stop()
