"""Session outputs are persisted by the control plane after a kernel completes.

An acquisition session cannot keep its galaxies (kernel storage is ephemeral) and a
training session that stops on its wall-clock budget cannot keep its recovery
checkpoint. The status parser the deployed workflow polls with publishes them as
PRIVATE Kaggle datasets after verifying every galaxy file against its SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts.kaggle.parse_kernel_status import main

COMPLETE = 'someone/galfold-geolift-hvae-pr-v2 has status "KernelWorkerStatus.COMPLETE"'


def _fake_kaggle(tmp_path: Path, galaxies: dict, report: dict, checkpoint: bool = False) -> Path:
    """Stand-in CLI: `kernels output` materialises a session's outputs, `datasets
    create/version` log the metadata they were given."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    files = {sid: f"stars-of-{sid}".encode() * 100 for sid in galaxies}
    part = {"format": 1, "cohort_size": 1000, "cohort_seed": 20261228, "storage_dtype": "float32",
            "candidate_subhalo_ids": ["1", "2", "3"], "primary_subhalo_ids": ["1", "2"],
            "galaxies": {sid: {"sha256": hashlib.sha256(data).hexdigest(), "n_genuine_stars": 10, "status": "acquired"}
                         for sid, data in files.items()},
            "session": {"new_galaxies": len(files), "cohort_complete": False}}
    (tmp_path / "part_src.json").write_text(json.dumps(part))
    (tmp_path / "report_src.json").write_text(json.dumps(report))
    (bin_dir / "kaggle").write_text(
        "#!/usr/bin/env python3\n"
        "import sys, os, pathlib, json, shutil\n"
        "a = sys.argv[1:]\n"
        "root = pathlib.Path(__file__).resolve().parents[1]\n"
        "if a[0] == 'kernels' and a[1] == 'output':\n"
        "    p = pathlib.Path(a[a.index('--path') + 1]); p.mkdir(parents=True, exist_ok=True)\n"
        "    shutil.copy(root / 'report_src.json', p / 'runtime_report.json')\n"
        "    part = json.loads((root / 'part_src.json').read_text())\n"
        "    if part['galaxies']:\n"
        "        shutil.copy(root / 'part_src.json', p / 'part.json')\n"
        "    for sid in part['galaxies']:\n"
        "        (p / f'{sid}.hdf5').write_bytes(f'stars-of-{sid}'.encode() * 100)\n"
        "    if (root / 'ckpt_src.pt').exists():\n"
        "        shutil.copy(root / 'ckpt_src.pt', p / 'geolift_checkpoint_last.pt')\n"
        "elif a[0] == 'datasets':\n"
        "    folder = pathlib.Path(a[a.index('-p') + 1])\n"
        "    meta = json.loads((folder / 'dataset-metadata.json').read_text())\n"
        "    with open(os.environ['FAKE_LOG'], 'a') as fh:\n"
        "        fh.write(json.dumps({'op': a[1], 'id': meta['id'], 'files': sorted(x.name for x in folder.iterdir()), "
        "                            'public': '--public' in a}) + '\\n')\n"
        "    print('dataset ok')\n",
        encoding="utf-8")
    if checkpoint:
        (tmp_path / "ckpt_src.pt").write_bytes(b"PT" + b"\x00" * 64)
    (bin_dir / "kaggle").chmod(0o755)
    return bin_dir


def _calls(tmp_path: Path) -> list:
    log = tmp_path / "calls.log"
    return [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []


def _env(monkeypatch, tmp_path: Path, publish_resume=False):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "fake-token")
    monkeypatch.setenv("TARGET_KERNEL", "someone/galfold-geolift-hvae-pr-v2")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.log"))
    cfg = tmp_path / "train.json"
    cfg.write_text(json.dumps({"publish_resume_dataset": publish_resume}))
    monkeypatch.setenv("TRAIN_CONFIG", str(cfg))


def test_acquisition_session_galaxies_are_published_as_a_private_part(tmp_path, monkeypatch, capsys):
    _env(monkeypatch, tmp_path)
    report = {"status": "passed", "acquisition_session": {"part_index": 1, "parts_attached": [], "new_galaxies": 2}}
    monkeypatch.setenv("PATH", str(_fake_kaggle(tmp_path, {"10": 1, "36": 1}, report)) + ":" + os.environ["PATH"])
    assert main(["--cli-output", COMPLETE]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines() == ["complete"]
    assert "::notice title=Cohort part published::someone/galfold-tng50-cohort-p01: 2 galaxies" in err
    calls = _calls(tmp_path)
    assert calls == [{"op": "create", "id": "someone/galfold-tng50-cohort-p01",
                      "files": ["10.hdf5", "36.hdf5", "dataset-metadata.json", "part.json"], "public": False}]
    assert "fake-token" not in err


def test_corrupt_galaxy_file_is_never_published(tmp_path, monkeypatch, capsys):
    _env(monkeypatch, tmp_path)
    report = {"status": "passed", "acquisition_session": {"part_index": 1}}
    monkeypatch.setenv("PATH", str(_fake_kaggle(tmp_path, {"10": 1, "36": 1}, report)) + ":" + os.environ["PATH"])
    part = json.loads((tmp_path / "part_src.json").read_text())
    part["galaxies"]["36"]["sha256"] = "0" * 64  # record no longer matches the file
    (tmp_path / "part_src.json").write_text(json.dumps(part))
    assert main(["--cli-output", COMPLETE]) == 0
    err = capsys.readouterr().err
    assert "::notice title=Cohort part rejected::1 of 2 galaxy files missing or SHA-256 mismatch (['36'])" in err
    assert _calls(tmp_path) == []


def test_time_budget_checkpoint_is_published_for_resume(tmp_path, monkeypatch, capsys):
    _env(monkeypatch, tmp_path, publish_resume=True)
    report = {"status": "passed", "geolift_train": {"stopped": "time_budget", "steps": 1200, "epochs_done": 9}}
    monkeypatch.setenv("PATH", str(_fake_kaggle(tmp_path, {}, report, checkpoint=True)) + ":" + os.environ["PATH"])
    assert main(["--cli-output", COMPLETE]) == 0
    err = capsys.readouterr().err
    assert "::notice title=Resume checkpoint published::step=1200 epochs_done=9 sha256=" in err
    calls = _calls(tmp_path)
    assert calls == [{"op": "create", "id": "someone/galfold-geolift-hvae-pr-v2-resume",
                      "files": ["dataset-metadata.json", "geolift_checkpoint_last.pt"], "public": False}]
    # a completed schedule publishes nothing
    report["geolift_train"]["stopped"] = "epochs"
    (tmp_path / "report_src.json").write_text(json.dumps(report))
    (tmp_path / "calls.log").unlink()
    capsys.readouterr()
    assert main(["--cli-output", COMPLETE]) == 0
    assert "::notice title=Resume checkpoint::not published (stopped='epochs'" in capsys.readouterr().err
    assert _calls(tmp_path) == []
