"""Scale contracts for the 1,000-galaxy real-data run (v2 direct-TNG path).

These tests pin the properties the full-cohort run depends on:

* exact, leakage-free 800/100/100 splits at galaxy-identity level;
* deterministic spare substitution over the real HTTP surface of the acquirer
  (a failed primary is replaced by the nearest spare in mass rank; the final
  cohort is exactly ``cohort_size`` validated galaxies; every rejection and
  substitution outcome is recorded);
* compact (float32 = raw TNG precision) canonical storage that the strict
  schema loader still accepts and upcasts;
* a memory-aware particle cache: float32 in RAM, float64 ``ParticleBatch`` for
  the Teacher, and a byte budget that fails closed;
* a one-cycle schedule sized from the real number of optimiser steps;
* the trainer loop body: step logging, epoch aggregation and recovery
  checkpoints run for EVERY batch (a dedent past the batch loop still trains
  but mis-reports epochs and stops mid-epoch recovery);
* the one-batch-ahead Teacher prefetch: the inputs it hands to ``train_step``
  are bitwise those of the serial path;
* payload plumbing for the new kernel controls.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for the GeoLift data contracts")
import h5py  # noqa: E402

from galfold.adapters.hdf5 import CanonicalHDF5Adapter  # noqa: E402
from galfold.adapters.tng_raw import convert_raw_cutout  # noqa: E402
from galfold.geolift.data import RawCutoutDataset, batch_collate  # noqa: E402
from galfold.splits import GalaxyIdentity, assign_splits, split_counts  # noqa: E402
from geolift.fake_tng_api import FakeTNGAPI, make_catalogue  # noqa: E402  (tests/geolift is a package)

REPO = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _identities(n: int):
    return [GalaxyIdentity("TNG50-1", "TNG50-1", 99, s, f"TNG50-1|99|{s}") for s in range(1000, 1000 + n)]


# ---------------------------------------------------------------- splits
def test_exact_counts_are_exact_and_leakage_free():
    assert split_counts(1000, {"train": 0.8, "validation": 0.1, "test": 0.1}) == {
        "train": 800, "validation": 100, "test": 100}
    for n in (1, 7, 12, 999, 1000, 1234):
        counts = split_counts(n, {"train": 0.8, "validation": 0.1, "test": 0.1})
        assert sum(counts.values()) == n
    ids = _identities(1000)
    m = assign_splits(ids, seed=20261228, exact_counts=True)
    sizes = {s: sum(1 for v in m.assignments.values() if v == s) for s in ("train", "validation", "test")}
    assert sizes == {"train": 800, "validation": 100, "test": 100}
    # deterministic, independent of row order, and the same function of (seed, identity)
    m2 = assign_splits(list(reversed(ids)), seed=20261228, exact_counts=True)
    assert m2.assignments == m.assignments
    assert set(m.assignments) == {f"TNG50-1|TNG50-1|TNG50-1|99|{s}" for s in range(1000, 2000)}
    # a different seed reshuffles membership but keeps exact sizes
    m3 = assign_splits(ids, seed=7, exact_counts=True)
    assert m3.assignments != m.assignments
    assert sum(1 for v in m3.assignments.values() if v == "train") == 800
    # the default (threshold) path is unchanged: threshold assignment of the same
    # identities is a pure function of the hash value (no ranking), so for this id
    # set it does not hit the exact counts (the real 1,000-galaxy cohort gives 803/86/111)
    mt = assign_splits(ids, seed=20261228)
    assert any(v != m.assignments[k] for k, v in mt.assignments.items()) or \
        sum(1 for v in mt.assignments.values() if v == "train") != 800


def test_raw_cutout_dataset_splits_exactly_and_reports_leakage(tmp_path):
    root = tmp_path / "canon"
    root.mkdir()
    for s in range(1000, 1030):  # 30 galaxies -> 24 / 3 / 3
        _write_canonical(root / f"{s}.hdf5", s, n=300)
    ds = {s: RawCutoutDataset(str(root), split=s, target_grid=16, image_size=16, half_extent=24.0)
          for s in ("train", "validation", "test")}
    assert {k: len(v) for k, v in ds.items()} == {"train": 24, "validation": 3, "test": 3}
    ids = {k: {int(ds[k].files[i].stem) for i in ds[k].split_indices} for k in ds}
    assert not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"]) \
        and not (ids["validation"] & ids["test"])
    assert len(ids["train"] | ids["validation"] | ids["test"]) == 30
    rep = ds["train"].leak_report()
    assert rep["overlap"] == 0 and rep["galaxies"] == 30
    assert rep["split_sizes"] == {"train": 24, "validation": 3, "test": 3}
    # the split of a galaxy is independent of which files are present (identity-level hash)
    subset = RawCutoutDataset(str(root), split="train", target_grid=16, image_size=16, half_extent=24.0)
    assert {int(subset.files[i].stem) for i in subset.split_indices} == ids["train"]


def _write_canonical(path: Path, sid: int, n: int, storage_dtype: str = "float32"):
    rng = np.random.default_rng(sid)
    raw = path.with_name(f"{sid}_raw.h55")
    with h5py.File(raw, "w") as fh:
        hd = fh.create_group("Header")
        hd.attrs["HubbleParam"] = 0.6774
        hd.attrs["Time"] = 1.0
        hd.attrs["Redshift"] = 0.0
        g = fh.create_group("PartType4")
        g.create_dataset("Coordinates", data=rng.normal(0, 3.0, (n, 3)).astype(np.float32))
        g.create_dataset("Masses", data=np.full(n, 8.5e-4, np.float32))
        sft = rng.uniform(0.1, 1.0, n).astype(np.float32)
        sft[: n // 20] = 0.0
        g.create_dataset("GFM_StellarFormationTime", data=sft)
        g.create_dataset("ParticleIDs", data=np.arange(n, dtype=np.int64) + sid * 10_000)
    convert_raw_cutout(raw, path, subhalo_id=sid, storage_dtype=storage_dtype)
    raw.unlink()


# ---------------------------------------------------------------- storage / cache
def test_float32_storage_round_trips_through_the_strict_schema(tmp_path):
    p = tmp_path / "7.hdf5"
    _write_canonical(p, 7, n=500, storage_dtype="float32")
    with h5py.File(p, "r") as fh:
        assert fh.attrs["storage_dtype"] == "float32"
        assert fh["Coordinates_physical_kpc"].dtype == np.float32
        assert fh["stellar_formation_time"].dtype == np.float32
        assert (fh["stellar_formation_time"][:] > 0).all()  # wind phase excluded at conversion
    cat = CanonicalHDF5Adapter(p).load_catalog(require_genuine_stars=True)
    assert cat.genuine_stars_proven and cat.coordinates_physical_kpc.dtype == np.float64
    assert cat.masses_msun.dtype == np.float64 and cat.particle_ids.shape[0] == 475
    # the float32 mass sum agrees with the float64 product to float32 rounding
    total32 = float(cat.masses_msun.sum())
    rng = np.random.default_rng(7)
    _write_canonical(tmp_path / "7f64.hdf5", 7, n=500, storage_dtype="float64")
    total64 = float(CanonicalHDF5Adapter(tmp_path / "7f64.hdf5").load_catalog().masses_msun.sum())
    assert abs(total32 - total64) / total64 < 1e-6
    with pytest.raises(ValueError):
        convert_raw_cutout(tmp_path / "missing.hdf5", tmp_path / "x.hdf5", storage_dtype="float16")


def test_particle_cache_is_float32_in_ram_and_float64_for_the_teacher(tmp_path):
    root = tmp_path / "canon"
    root.mkdir()
    for s in range(3):
        _write_canonical(root / f"{s}.hdf5", s, n=2000)
    ds = RawCutoutDataset(str(root), split="train", target_grid=16, image_size=16, half_extent=24.0)
    item = ds[0]
    pb = item["particles"]
    assert pb.coords_kpc.dtype == np.float64 and pb.masses_msun.dtype == np.float64
    assert pb.meta["genuine_star_filter"] == "GFM_StellarFormationTime>0" and pb.meta["wind_phase_excluded"] == 100
    g = ds.galaxy(ds.split_indices[0])
    assert g["coords"].dtype == np.float32 and g["masses"].dtype == np.float32
    assert ds.cache_bytes == 16 * g["coords"].shape[0]
    assert pb.validate() is None
    # the cache budget fails closed instead of exhausting host RAM
    tiny = RawCutoutDataset(str(root), split="train", target_grid=16, image_size=16, half_extent=24.0,
                            cache_budget_bytes=1000)
    with pytest.raises(RuntimeError, match="particle cache reached"):
        tiny[0]


def test_dataset_rejects_a_catalog_that_violates_the_genuine_star_filter(tmp_path):
    root = tmp_path / "canon"
    root.mkdir()
    _write_canonical(root / "1.hdf5", 1, n=200)
    with h5py.File(root / "1.hdf5", "r+") as fh:
        fh["stellar_formation_time"][0] = 0.0
    ds = RawCutoutDataset(str(root), split="train", target_grid=16, image_size=16, half_extent=24.0)
    with pytest.raises(ValueError, match="GFM_StellarFormationTime > 0"):
        ds[0]


# ---------------------------------------------------------------- acquisition over HTTP
def test_failed_primary_is_replaced_by_nearest_spare_over_http(tmp_path):
    acq = _load("acquire_tng_cohort", "scripts/data/acquire_tng_cohort.py")
    catalogue = make_catalogue(40, particles_per_galaxy=1500, seed=0)
    # 40 rows, 8 primaries -> primary ranks 2, 7, 12, 17, ...; spare ranks are the midpoints
    # (4, 9, 14, 19, ...). Primary rank 12 fails with 404; its nearest spare (rank 14,
    # two ranks above) is mass-inconsistent, so the next nearest spare (rank 9) must
    # take the slot.
    api = FakeTNGAPI(catalogue, particles_per_galaxy=1500, seed=0,
                     fail_status={catalogue[12]["subhalo_id"]: 404},
                     inconsistent={catalogue[14]["subhalo_id"]: 1.4})
    base = api.start()
    try:
        acq.C.API = base + "/api"
        acq.C.fetch_catalogue = lambda cache: catalogue
        os.environ["TNG_API_KEY"] = "fake-key-123"
        out, raw = tmp_path / "ds", tmp_path / "raw"
        rc = acq.main(["--out", str(out), "--raw-dir", str(raw), "--cohort-size", "8", "--workers", "3",
                       "--request-interval-s", "0", "--storage-dtype", "float32"])
        assert rc == 0
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["requested"] == 8 and manifest["acquired"] == 8 and manifest["failed"] == 0
        assert len(list(out.glob("*.hdf5"))) == 8 and len(manifest["cohort_subhalo_ids"]) == 8
        assert len(manifest["rejected"]) == 2  # the 404 primary and the inconsistent spare
        prim_failed = catalogue[12]["subhalo_id"]
        assert str(prim_failed) in manifest["primary_subhalo_ids"]
        assert manifest["rejected"][str(catalogue[14]["subhalo_id"])]["failure_class"] == "mass_inconsistent"
        assert manifest["rejected"][str(prim_failed)]["failure_class"] == "object_not_found"
        subs = [s for s in manifest["substitutions"] if s["primary_subhalo_id"] == prim_failed]
        assert subs[-1]["replaced_by_subhalo_id"] == catalogue[9]["subhalo_id"]
        assert subs and subs[-1]["outcome"] == "acquired"
        assert all(s["outcome"] != "acquired" for s in subs[:-1]) and str(subs[-1]["replaced_by_subhalo_id"]) in manifest["cohort_subhalo_ids"]
        # every substitution is a near neighbour of its primary in mass rank
        for s in subs:
            assert abs(s["spare_rank"] - s["primary_rank"]) <= 3
        assert manifest["candidates_rejected"] == 2
        val = json.loads((out / "dataset_validation.json").read_text())
        assert val["passed"] and val["galaxies_checked"] == 8 and val["substitutions"] >= 1
        info = json.loads((out / "dataset_info.json").read_text())
        assert info["storage_dtype"] == "float32" and info["content_declaration"]["contains"]["dark_matter"] is False
        # the api key never reaches any output file
        for p in out.iterdir():
            assert b"fake-key-123" not in p.read_bytes()
        # the final cohort is reproducible: a resumed run reuses every verified catalog
        rc2 = acq.main(["--out", str(out), "--raw-dir", str(raw), "--cohort-size", "8", "--workers", "3",
                        "--request-interval-s", "0", "--storage-dtype", "float32"])
        assert rc2 == 0
        manifest2 = json.loads((out / "manifest.json").read_text())
        assert manifest2["cohort_subhalo_ids"] == manifest["cohort_subhalo_ids"]
        assert all(g["status"] == "cached" for g in manifest2["galaxies"].values())
    finally:
        api.stop()
        os.environ.pop("TNG_API_KEY", None)


def test_authentication_rejection_on_first_cutout_aborts_everything(tmp_path, monkeypatch):
    acq = _load("acquire_tng_cohort", "scripts/data/acquire_tng_cohort.py")
    catalogue = make_catalogue(10, particles_per_galaxy=500, seed=0)
    api = FakeTNGAPI(catalogue, particles_per_galaxy=500, seed=0, fail_status={r["subhalo_id"]: 401 for r in catalogue})
    base = api.start()
    try:
        acq.C.API = base + "/api"
        acq.C.fetch_catalogue = lambda cache: catalogue
        acq.verify_authentication = lambda key: {"http_status": 200}
        os.environ["TNG_API_KEY"] = "fake-key-123"
        rc = acq.main(["--out", str(tmp_path / "ds"), "--raw-dir", str(tmp_path / "raw"), "--cohort-size", "4",
                       "--request-interval-s", "0"])
        assert rc == 2
        manifest = json.loads((tmp_path / "ds" / "manifest.json").read_text())
        assert manifest["aborted"] == "authentication_rejected" and manifest["acquired"] == 0
        assert not list((tmp_path / "ds").glob("*.hdf5"))
    finally:
        api.stop()
        os.environ.pop("TNG_API_KEY", None)


def test_request_pacer_bounds_the_request_start_rate():
    acq = _load("acquire_tng_cohort", "scripts/data/acquire_tng_cohort.py")
    import threading
    import time
    pacer = acq.RequestPacer(0.05)
    starts = []
    lock = threading.Lock()

    def worker():
        for _ in range(4):
            pacer.wait()
            with lock:
                starts.append(time.monotonic())
    threads = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    gaps = np.diff(sorted(starts))
    assert len(starts) == 16 and gaps.min() >= 0.045


# ---------------------------------------------------------------- schedule and payload
def test_one_cycle_schedule_is_sized_from_real_steps():
    from galfold.geolift.config import smoke_config
    from galfold.geolift.data import SyntheticNativePopulation
    from galfold.geolift.model import GeoLiftHVAEPR
    from galfold.geolift.training import GeoLiftTrainer
    cfg = smoke_config()
    cfg.one_cycle = True
    cfg.batch_size = 4
    cfg.epochs = 3
    ds = SyntheticNativePopulation(n_galaxies=10, split="train", target_grid=cfg.target_grid, image_size=cfg.image_size)
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    trainer = GeoLiftTrainer(model, cfg, "/tmp/_sched_test", device="cpu", train_ds=ds)
    spe = int(np.ceil(len(ds) / 4))
    assert trainer.steps_per_epoch == spe and trainer.total_steps == 3 * spe
    assert trainer.sched.total_steps == 3 * spe


# ---------------------------------------------------------------- trainer loop body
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
    torch.manual_seed(cfg.seed)  # identical initial weights for both trainers (the trainer seeds only later)
    model = GeoLiftHVAEPR(**{**cfg.model_kwargs(), "n_views": 3})
    return GeoLiftTrainer(model, cfg, str(out_dir), device="cpu", train_ds=ds)


def _events(out_dir: Path, event: str) -> list:
    path = Path(out_dir) / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if json.loads(line).get("event") == event]


def test_run_epoch_logs_aggregates_and_recovers_inside_the_batch_loop(tmp_path):
    """Step logging, epoch aggregation and recovery checkpoints belong to EVERY batch.

    A dedent that moves this block after the ``for`` loop still imports and still
    trains, but reports the last batch as the epoch mean and stops writing
    recovery checkpoints inside a long epoch.
    """
    trainer = _smoke_trainer(tmp_path, prefetch=True)
    trainer.checkpoint_every_s = 0.0  # the recovery cadence has elapsed after every batch
    ep = trainer.run_epoch(0)
    steps, recovers, epochs = (_events(tmp_path, name) for name in ("step", "checkpoint", "epoch"))
    assert trainer.step == 3 and len(steps) == 3 and len(epochs) == 1
    assert [s["step"] for s in steps] == [1, 2, 3]
    assert [c["step"] for c in recovers] == [1, 2, 3] and trainer.checkpoint_saves == 3
    losses = [s["loss"] for s in steps]
    assert len(set(losses)) == 3, "batches of different galaxies must give different losses"
    assert ep["loss"] == pytest.approx(sum(losses) / 3)
    assert ep["nll"] == pytest.approx(sum(s["nll"] for s in steps) / 3)
    assert ep["epoch"] == 0 and ep["samples_per_s"] > 0


def _same(a, b) -> bool:
    """Bitwise equality for nested dicts / tuples / numpy arrays / torch tensors / dataclasses."""
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return _same(vars(a), vars(b))
    if isinstance(a, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    return a == b


def test_prefetched_pipeline_feeds_train_step_the_serial_inputs(tmp_path):
    """One-batch-ahead prefetch: identical inputs, equal statistics within float32 rounding.

    The states a prefetched epoch hands to ``train_step`` must be bitwise the ones the
    serial path computes for the same batch. Overlapping the CPU preparation with the
    optimiser step perturbs CPU arithmetic in the last float32 bits only (each path is
    reproducible), so epoch statistics are compared with a rounding tolerance rather
    than bitwise.
    """
    serial = _smoke_trainer(tmp_path / "serial", prefetch=False)
    prefetched = _smoke_trainer(tmp_path / "prefetched", prefetch=True)
    seen = []
    original = prefetched.train_step

    def spy(batch, epoch, teacher_states=None, **accum):
        seen.append((batch, teacher_states))
        return original(batch, epoch, teacher_states=teacher_states, **accum)

    prefetched.train_step = spy
    a, b = serial.run_epoch(0), prefetched.run_epoch(0)
    order = torch.randperm(len(serial.train_ds), generator=torch.Generator().manual_seed(serial.cfg.seed)).tolist()
    assert len(seen) == len(range(0, len(order), 2)) == 3
    for k, (batch, states) in enumerate(seen):
        reference = batch_collate([serial.train_ds[i] for i in order[2 * k:2 * k + 2]])
        assert _same(reference, batch) and _same(serial._teacher_states(reference), states)
    assert {k: v for k, v in a.items() if k != "samples_per_s"}.keys() == {k: v for k, v in b.items() if k != "samples_per_s"}.keys()
    for k, v in a.items():
        if k == "samples_per_s":
            continue
        if isinstance(v, str):
            assert v == b[k]
        else:
            assert math.isclose(v, b[k], rel_tol=1e-4, abs_tol=1e-6), (k, v, b[k])


def test_build_payload_passes_the_direct_tng_controls(tmp_path, monkeypatch):
    bp = _load("build_payload", "scripts/kaggle/build_payload.py")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"mode": "geolift_train", "direct_tng_acquisition": True, "cohort_size": 1000,
                               "request_interval_s": 0.25, "storage_dtype": "float32", "min_free_gib": 2,
                               "cohort_location": "tmp", "kernel_run_timeout_seconds": 14400,
                               "budget_from_throughput": True, "eval_max_galaxies": 0, "cache_budget_gib": 16}))
    monkeypatch.setenv("KAGGLE_KERNEL_ID", "tahaabedi/galfold-geolift-hvae-pr-v2")
    out = tmp_path / "payload"
    assert bp.main(["--config", str(cfg), "--template", str(REPO / "infra/kaggle/remote_runner.py"),
                    "--output", str(out), "--commit", "0" * 40]) == 0
    text = (out / "galfold_remote_runner.py").read_text()
    assert "RUN_CONFIG: dict[str, Any] = json.loads(" in text
    run_config = json.loads(text.split("RUN_CONFIG: dict[str, Any] = json.loads(", 1)[1].split(")\n", 1)[0][1:-1].encode().decode("unicode_escape"))
    assert run_config["cohort_size"] == 1000 and run_config["storage_dtype"] == "float32"
    assert run_config["budget_from_throughput"] is True and run_config["eval_max_galaxies"] == 0
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "tahaabedi/galfold-geolift-hvae-pr-v2" and meta["is_private"] == "true"
    assert meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"


# ---------------------------------------------------------------- evidence gate and request merge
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


def test_evidence_gate_accepts_a_complete_run_and_rejects_each_gap():
    gate = _load("verify_real_data_evidence", "scripts/kaggle/verify_real_data_evidence.py")
    good = _fake_report(1000)
    assert gate.verify(good, 1000)["passed"]
    assert gate.expected_split(1000) == {"train": 800, "validation": 100, "test": 100}
    assert gate.expected_split(8) == {"train": 6, "validation": 1, "test": 1}
    assert gate.verify(_fake_report(8), 8)["passed"]
    # synthetic tier is never accepted as real data
    bad = _fake_report(); bad["geolift_train"]["data_tier"] = "synthetic_native"
    assert any("data_tier" in p for p in gate.verify(bad, 1000)["problems"])
    # a missing galaxy, a leaked split, a short run, a broken checkpoint, a partial eval
    bad = _fake_report(); bad["geolift_train"]["direct_tng_acquisition"]["acquired"] = 999
    bad["geolift_train"]["direct_tng_acquisition"]["failed"] = 1
    assert any("acquired" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); bad["geolift_train"]["splits"]["train"]["n"] = 803
    bad["geolift_train"]["splits"]["test"]["n"] = 111
    assert any("split sizes" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); bad["geolift_train"]["splits"]["validation"]["leak"]["overlap"] = 2
    assert any("leakage" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); bad["geolift_train"]["steps"] = 7
    assert any("full epoch" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); bad["geolift_train"]["loss_curves"]["final_train_loss"] = float("nan")
    assert any("not finite" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); bad["geolift_train"]["checkpoint_verification"]["best"]["loads_strictly"] = False
    assert any("reload strictly" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); bad["geolift_train"]["eval_n_galaxies"] = 48
    assert any("held-out evaluation" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); bad["geolift_train"]["grad_finite_steps"] = 0
    assert any("finite-gradient" in p for p in gate.verify(bad, 1000)["problems"])
    bad = _fake_report(); del bad["geolift_train"]["params_per_module"]
    assert any("parameter count" in p for p in gate.verify(bad, 1000)["problems"])


def test_request_merge_binds_acquisition_fields_and_validates(tmp_path):
    merge_mod = _load("merge_request_config", "scripts/kaggle/merge_request_config.py")
    base = json.loads((REPO / "infra/kaggle/geolift_train_direct_tng.json").read_text())
    req1000 = json.loads((REPO / "infra/tng/requests/cohort-1000.json").read_text())
    merged = merge_mod.merge(base, req1000)
    assert merged["cohort_size"] == 1000 and merged["n_galaxies"] == 1000
    assert merged["expected_split"] == {"train": 800, "validation": 100, "test": 100}
    assert merged["direct_tng_acquisition"] is True and merged["mode"] == "geolift_train"
    assert merged["storage_dtype"] == "float32" and merged["time_budget_s"] is None
    probe = json.loads((REPO / "infra/tng/requests/cohort-probe.json").read_text())
    m2 = merge_mod.merge(base, probe)
    assert m2["cohort_size"] == 8 and m2["time_budget_s"] == 900 and m2["epochs"] == 2
    assert m2["expected_split"] == {"train": 6, "validation": 1, "test": 1}
    with pytest.raises(ValueError):
        merge_mod.merge(base, {"cohort_size": 8, "expected_split": {"train": 5, "validation": 2, "test": 1}})
    with pytest.raises(ValueError):
        merge_mod.merge({**base, "enable_gpu": False}, req1000)
    with pytest.raises(ValueError):
        merge_mod.merge(base, {"cohort_size": 5000})
    with pytest.raises(KeyError):
        merge_mod.merge(base, {})
