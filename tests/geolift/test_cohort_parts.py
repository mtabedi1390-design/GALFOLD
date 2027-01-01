"""Multi-session acquisition: immutable cohort parts.

The runner merges attached parts (private datasets holding previously acquired
galaxies), seeds the acquisition directory from them so the acquisition script
resumes without downloading anything twice, and writes the part for the galaxies a
session adds. These tests pin the merge rules, the seeding and the part contents.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _runner():
    spec = importlib.util.spec_from_file_location("remote_runner_parts", REPO / "infra" / "kaggle" / "remote_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RUN_CONFIG = {"cohort_size": 4, "cohort_seed": 7, "storage_dtype": "float32", "acquisition_workers": 2}
    return mod


def _part(folder: Path, sids, seed=7, candidates=("10", "20", "30", "40")):
    folder.mkdir(parents=True)
    for sid in sids:
        (folder / f"{sid}.hdf5").write_bytes(f"hdr-{sid}".encode() * 50)
    (folder / "part.json").write_text(json.dumps({
        "format": 1, "cohort_size": 4, "cohort_seed": seed, "storage_dtype": "float32",
        "candidate_subhalo_ids": list(candidates), "primary_subhalo_ids": list(candidates),
        "galaxies": {sid: {"sha256": f"sha-{sid}", "n_genuine_stars": 5, "status": "acquired"} for sid in sids}}))


def test_parts_merge_seed_and_new_part(tmp_path):
    r = _runner()
    inp = tmp_path / "input"
    _part(inp / "owner-part01", ["10", "30"])
    _part(inp / "owner-part02", ["20"])
    (inp / "unrelated-dataset").mkdir()
    assert r.assemble_cohort_parts(tmp_path / "missing", r.RUN_CONFIG) is None
    asm = r.assemble_cohort_parts(inp, r.RUN_CONFIG)
    assert sorted(asm["galaxies"]) == ["10", "20", "30"]
    assert asm["parts"] == ["owner-part01", "owner-part02"] and asm["candidate_subhalo_ids"] == ["10", "20", "30", "40"]
    # parts from another cohort (seed, size, dtype or candidate list) are refused, never merged
    _part(inp / "owner-part03", ["40"], seed=8)
    with pytest.raises(RuntimeError, match="cohort_seed"):
        r.assemble_cohort_parts(inp, r.RUN_CONFIG)
    (inp / "owner-part03" / "part.json").unlink()
    _part(inp / "owner-part04", ["40"], candidates=("1", "2"))
    with pytest.raises(RuntimeError, match="different candidate list"):
        r.assemble_cohort_parts(inp, r.RUN_CONFIG)
    # a record without its file is refused
    (inp / "owner-part04" / "part.json").unlink()
    _part(inp / "owner-part05", ["40"])
    (inp / "owner-part05" / "40.hdf5").unlink()
    with pytest.raises(RuntimeError, match="without its HDF5 file"):
        r.assemble_cohort_parts(inp, r.RUN_CONFIG)
    (inp / "owner-part05" / "part.json").unlink()
    # seeding: linked catalogs + a resumable manifest in the acquisition script's schema
    acq = tmp_path / "cohort" / "tng_cutouts"
    assert r.seed_acquisition_dir(acq, asm) == 3
    m = json.loads((acq / "manifest.json").read_text())
    assert m["acquired"] == 3 and m["failed"] == 1 and m["requested"] == 4
    assert m["candidate_subhalo_ids"] == ["10", "20", "30", "40"] and m["seeded_from_parts"] == asm["parts"]
    assert all((acq / f"{sid}.hdf5").is_symlink() for sid in ("10", "20", "30"))
    assert all(rec["status"] == "acquired" for rec in m["galaxies"].values())
    assert r.seed_acquisition_dir(acq, asm) == 3  # idempotent
    # the session adds 40 as a regular file: the new part holds exactly the new galaxy
    (acq / "40.hdf5").write_bytes(b"x" * 64)
    m["galaxies"]["40"] = {"sha256": "sha-40", "status": "acquired"}
    m["acquired"] = 4
    part = r.write_cohort_part(acq, m, seeded=set(asm["galaxies"]), complete=True)
    assert list(part["galaxies"]) == ["40"]
    assert part["session"]["new_galaxies"] == 1 and part["session"]["cohort_complete"] is True
    assert part["cohort_size"] == 4 and part["cohort_seed"] == 7 and part["candidate_subhalo_ids"] == m["candidate_subhalo_ids"]
    assert json.loads((acq / "part.json").read_text())["galaxies"].keys() == {"40"}
    # nothing new -> no part file is written
    (acq / "part.json").unlink()
    assert r.write_cohort_part(acq, m, seeded=set(m["galaxies"]), complete=True) is None
    assert not (acq / "part.json").exists()
