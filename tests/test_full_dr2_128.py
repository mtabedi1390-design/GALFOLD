"""Mission 7 tests: the 128^3 contract, contract selection, and the 64^3 baseline.

The properties that matter here are the ones that could silently ruin a training run:

* a 128^3 dataset must not be readable as a 64^3 one, or vice versa;
* the model must receive the grid its dataset declares, not the module default;
* the CLI must select the contract from the manifest rather than assuming Cohort-128;
* checkpoints must be pinned to the dataset contract, target contract and model grid, and a
  64^3 checkpoint must not load into a 128^3 model;
* the 64^3 target contract and its version string must not have changed.

Torch-dependent tests skip cleanly when torch is absent (the data contract does not need it).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold import full_dr2 as FD  # noqa: E402

RESERVED = tuple(CC.RESERVED_SUBHALO_IDS)


# ------------------------------------------------------------------- contracts
def test_the_64_contract_is_unchanged():
    assert CC.TARGET_CONTRACT.n_vox == 64
    assert CC.TARGET_CONTRACT.version == "cohort128-target/fov80-n64/v2"
    assert CC.TARGET_CONTRACT.extent_kpc == 80.0
    assert CC.TARGET_CONTRACT.voxel_kpc == pytest.approx(1.25)


def test_the_128_contract_is_the_documented_one():
    target = CC.TARGET_128
    assert target.version == "full-dr2-target/fov80-n128/v1"
    assert target.n_vox == 128
    assert target.extent_kpc == 80.0
    assert target.voxel_kpc == pytest.approx(0.625)
    assert target.voxel_volume_kpc3 == pytest.approx(0.244140625)
    assert target.unit == "Msun"
    assert target.quantity == CC.TARGET_CONTRACT.quantity
    assert target.centering == CC.TARGET_CONTRACT.centering


def test_both_targets_are_approved_and_nothing_else_is():
    assert set(CC.SUPPORTED_TARGETS) == {CC.TARGET_CONTRACT.version, CC.TARGET_128.version}
    assert CC.target_by_version(CC.TARGET_128.version).n_vox == 128
    with pytest.raises(CC.ContractError, match="not approved"):
        CC.target_by_version("full-dr2-target/fov80-n256/v9")


def test_deposition_on_the_128_grid_is_conservative_and_documented():
    rng = np.random.default_rng(3)
    positions = rng.uniform(-40.0, 40.0, size=(500, 3))
    masses = rng.uniform(1e6, 1e7, size=500)
    volume64, diag64 = CC.voxelise(positions, masses, CC.TARGET_CONTRACT)
    volume128, diag128 = CC.voxelise(positions, masses, CC.TARGET_128)
    assert volume64.shape == (64, 64, 64) and volume128.shape == (128, 128, 128)
    for diagnostics in (diag64, diag128):
        assert abs(diagnostics["relative_conservation_residual"]) < 1e-12
        assert diagnostics["in_domain_mass_msun"] == pytest.approx(masses.sum())
    # the same particles, the same total mass: only the grid changes
    assert float(volume64.sum()) == pytest.approx(float(volume128.sum()), rel=1e-12)


def test_the_128_cube_is_not_an_upsampled_64_cube():
    rng = np.random.default_rng(5)
    positions = rng.uniform(-30.0, 30.0, size=(2000, 3))
    masses = rng.uniform(1e6, 1e7, size=2000)
    direct64, _ = CC.voxelise(positions, masses, CC.TARGET_CONTRACT)
    direct128, _ = CC.voxelise(positions, masses, CC.TARGET_128)
    upsampled = np.repeat(np.repeat(np.repeat(direct64 / 8.0, 2, axis=0), 2, axis=1), 2, axis=2)
    difference = np.abs(direct128 - upsampled).sum() / np.abs(direct128).sum()
    assert difference > 0.2, "the direct 128^3 deposition must differ from a flat upsample"


# -------------------------------------------------------------- model config
def test_model_config_follows_the_target_contract():
    pytest.importorskip("torch")
    from galfold import canonical_training as CT

    config64 = CT.v1_model_config()
    config128 = CT.model_config_for(CC.TARGET_128)
    assert config64.out_vox == 64 and config128.out_vox == 128
    assert config128.lambda_proj == 0.0 and config128.uncertainty_outputs == "total_mass"
    assert config128.image_channels == config64.image_channels
    assert config128.image_size == 100
    assert CT.v1_model_config().out_vox == CC.TARGET_CONTRACT.n_vox


def test_model_config_refuses_an_unapproved_target():
    pytest.importorskip("torch")
    from galfold import canonical_training as CT

    rogue = CC.TargetContract(n_vox=96, version="full-dr2-target/fov80-n96/v1")
    with pytest.raises(CT.PipelineError, match="not approved"):
        CT.model_config_for(rogue)


# ------------------------------------------------------------------- datasets
def _write_dataset(root: Path, n_vox: int, version: str, counts=(2, 1, 1)) -> Path:
    rng = np.random.default_rng(n_vox)
    (root / "galaxies").mkdir(parents=True, exist_ok=True)
    ids, next_id = {}, 900_000
    for name, count in zip(("train", "val", "test"), counts):
        ids[name] = list(range(next_id, next_id + count))
        next_id += count
    split = FD.split_payload(ids, [])
    (root / "split.json").write_text(json.dumps(split))
    for name, members in ids.items():
        for sid in members:
            target = rng.random((n_vox,) * 3).astype(np.float32)
            target *= 1e9 / float(target.sum(dtype=np.float64))
            meta = {"galaxy_id": sid, "partition": name,
                    "populations": {"genuine_mass_msun": 1e9},
                    "target_diagnostics": {"in_domain_mass_msun": 1e9,
                                           "out_of_domain_mass_msun": 1e7,
                                           "out_of_domain_fraction": 0.01}}
            arrays = {f"images_{v}": rng.random((5, 100, 100)).astype(np.float32)
                      for v in CC.VIEWS}
            np.savez_compressed(root / "galaxies" / f"{sid}.npz",
                                meta=np.array(json.dumps(meta)), target=target, **arrays)
    (root / "normalization.json").write_text(json.dumps({
        "version": CC.PREPROCESSING_VERSION, "bands": list(CC.BANDS),
        "scale_mjy_sr": {b: 0.01 for b in CC.BANDS}, "centre": {b: 0.0 for b in CC.BANDS},
        "spread": {b: 1.0 for b in CC.BANDS},
        "source_split_sha256": split["membership_sha256"], "fit_partitions": ["train"]}))
    (root / "dataset_manifest.json").write_text(json.dumps({
        "schema": CC.TENSOR_SCHEMA_VERSION, "data_contract_version": FD.CONTRACT_VERSION,
        "split_membership_sha256": split["membership_sha256"],
        "split_source": str(root / "split.json"),
        "partitions": {k: len(v) for k, v in ids.items()},
        "target_contract": CC.target_by_version(version).as_dict()}))
    return root


def test_a_128_dataset_resolves_its_own_target(tmp_path):
    root = _write_dataset(tmp_path / "ds128", 128, CC.TARGET_128.version)
    dataset = FD.FullDR2Dataset(root)
    assert dataset.contract.target.n_vox == 128
    assert dataset.contract.target.version == CC.TARGET_128.version
    sample = dataset.load(dataset.split.partitions["train"][0], partition="train")
    assert sample.target_mass.shape == (128, 128, 128)


def test_a_64_dataset_still_resolves_the_64_target(tmp_path):
    root = _write_dataset(tmp_path / "ds64", 64, CC.TARGET_CONTRACT.version)
    dataset = FD.FullDR2Dataset(root)
    assert dataset.contract.target.n_vox == 64


def test_a_dataset_cannot_lie_about_its_grid(tmp_path):
    root = _write_dataset(tmp_path / "ds", 64, CC.TARGET_128.version)   # 64^3 data, 128 declared
    dataset = FD.FullDR2Dataset(root)
    # the reader refuses the sample, because the stored cube does not match the contract
    with pytest.raises(CC.ContractError):
        dataset.load(dataset.split.partitions["train"][0], partition="train")


def test_an_unknown_target_version_is_refused(tmp_path):
    root = _write_dataset(tmp_path / "ds", 64, CC.TARGET_CONTRACT.version)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    manifest["target_contract"] = {"version": "full-dr2-target/fov80-n256/v1", "n_vox": 256}
    (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CC.ContractError, match="not approved"):
        FD.FullDR2Dataset(root)


# ------------------------------------------------------------------------ CLI
def _load_cli():
    path = REPO / "scripts" / "train" / "canonical_pilot.py"
    spec = importlib.util.spec_from_file_location("canonical_pilot_cli_128", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_cli_selects_the_contract_from_the_manifest(tmp_path):
    pytest.importorskip("torch")
    cli = _load_cli()
    root128 = _write_dataset(tmp_path / "ds128", 128, CC.TARGET_128.version)
    root64 = _write_dataset(tmp_path / "ds64", 64, CC.TARGET_CONTRACT.version)
    # both fixtures are Full-DR2 datasets (that is the data contract they declare); the
    # target contract, not the dataset name, distinguishes their grids
    assert cli.contract_name_of(root128) == "full_dr2"
    assert cli.contract_name_of(root64) == "full_dr2"
    cohort_manifest = {"data_contract_version": CC.DATA_CONTRACT_VERSION}
    assert cohort_manifest["data_contract_version"] != FD.CONTRACT_VERSION
    opened = cli._open_dataset(root128)
    assert opened.contract.target.n_vox == 128
    assert cli._open_dataset(root64).contract.target.n_vox == 64


def test_cli_refuses_to_substitute_a_contract(tmp_path):
    pytest.importorskip("torch")
    cli = _load_cli()
    root = _write_dataset(tmp_path / "ds", 128, CC.TARGET_128.version)
    with pytest.raises(CC.ContractError, match="never silently substituted"):
        cli._open_dataset(root, "cohort128")


def test_cli_refuses_an_unknown_manifest_version(tmp_path):
    pytest.importorskip("torch")
    cli = _load_cli()
    root = _write_dataset(tmp_path / "ds", 64, CC.TARGET_CONTRACT.version)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    manifest["data_contract_version"] = "something-else/v1"
    (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CC.ContractError, match="unknown data contract"):
        cli.contract_name_of(root)


def test_cli_check_only_reports_the_128_grid(tmp_path, capsys):
    pytest.importorskip("torch")
    cli = _load_cli()
    root = _write_dataset(tmp_path / "ds", 128, CC.TARGET_128.version)
    assert cli.main(["--dataset", str(root), "--out", str(tmp_path / "out"),
                     "--check-only"]) == 0
    report = json.loads((tmp_path / "out" / "run_config.json").read_text())
    assert report["model_config"]["out_vox"] == 128
    assert report["target_contract"]["version"] == CC.TARGET_128.version
    assert report["dataset_contract"] == "full_dr2"


# -------------------------------------------------------------- checkpoints
def test_provenance_pins_the_128_contract(tmp_path):
    pytest.importorskip("torch")
    from galfold import canonical_training as CT

    root = _write_dataset(tmp_path / "ds", 128, CC.TARGET_128.version)
    dataset = FD.FullDR2Dataset(root)
    config = CT.model_config_for(dataset.contract.target)
    provenance = CT.build_provenance(dataset, config)
    assert provenance["dataset"] == "full_dr2"
    assert provenance["target_contract"] == CC.TARGET_128.version
    assert provenance["target_n_vox"] == 128
    assert provenance["target_voxel_kpc"] == pytest.approx(0.625)
    assert provenance["model_out_vox"] == 128
    assert "target_contract" in CT.CONTRACT_KEYS


def test_a_64_checkpoint_cannot_load_into_a_128_model(tmp_path):
    torch = pytest.importorskip("torch")
    from galfold import canonical_training as CT
    from galfold.gcbpu import GCBPUModel

    root = _write_dataset(tmp_path / "ds", 128, CC.TARGET_128.version)
    dataset = FD.FullDR2Dataset(root)
    config128 = CT.model_config_for(dataset.contract.target)
    config64 = CT.model_config_for(CC.TARGET_CONTRACT)
    model64 = GCBPUModel(config64)
    optimizer = torch.optim.AdamW(model64.parameters(), lr=1e-4)
    provenance64 = dict(CT.build_provenance(dataset, config128))
    provenance64.update({"target_contract": CC.TARGET_CONTRACT.version,
                         "target_n_vox": 64, "model_out_vox": 64,
                         "model_config": config64.to_dict()})
    path = tmp_path / "ckpt64.pt"
    CT.save_checkpoint(path, model64, optimizer, None,
                       {"counters": {"epoch": 0, "update": 0, "micro_batches": 0,
                                     "optimizer_steps": 0, "scheduler_steps": 0},
                        "early_stopping": {}, "history": []}, provenance64)
    expected = CT.build_provenance(dataset, config128)
    # the parameter shapes are identical across grids (the decoder is sampled), so the
    # provenance is the guard that matters -- and it is not relaxable
    with pytest.raises(CT.CheckpointMismatch, match="scientific contract"):
        CT.load_checkpoint(path, GCBPUModel(config128), expected=expected)
    with pytest.raises(CT.CheckpointMismatch, match="scientific contract"):
        CT.load_checkpoint(path, GCBPUModel(config128), expected=expected,
                           strict_contract=False)
    assert "target_contract" in CT.CORE_CONTRACT_KEYS
    assert "model_out_vox" in CT.CORE_CONTRACT_KEYS


# ------------------------------------------------------------- device plumbing
def test_the_trainer_moves_the_model_to_the_configured_device(tmp_path):
    torch = pytest.importorskip("torch")
    from galfold import canonical_training as CT
    from galfold.gcbpu import GCBPUModel

    root = _write_dataset(tmp_path / "ds", 128, CC.TARGET_128.version)
    dataset = FD.FullDR2Dataset(root)
    config = CT.model_config_for(dataset.contract.target)
    model = GCBPUModel(config)
    trainer = CT.Trainer(model, dataset=dataset, model_config=config,
                         train_config=CT.TrainConfig(device="cpu", authorize_run=False))
    assert trainer.device.type == "cpu"
    assert next(trainer.model.parameters()).device.type == "cpu"
    assert trainer.counters["optimizer_steps"] == 0


def test_the_two_full_dr2_dispatch_jobs_do_not_both_claim_one_sentinel():
    yaml = pytest.importorskip("yaml")
    jobs = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())["jobs"]
    assert "full_dr2_128_loader" in jobs
    condition_128 = jobs["full_dr2_128_loader"]["if"]
    condition_64 = jobs["full_dr2_loader"]["if"]
    assert "startsWith(inputs.cohort_count, 'dr2x')" in condition_128
    assert "!startsWith(inputs.cohort_count, 'dr2x')" in condition_64
    steps = [step.get("name", "") for step in jobs["full_dr2_128_loader"]["steps"]]
    assert any("smoke" in name.lower() for name in steps)
    install = next(step for step in jobs["full_dr2_128_loader"]["steps"]
                   if step.get("name") == "Install dependencies")
    assert "torch" in install["run"]


def test_the_smoke_run_reaches_its_update_target_and_measures_on_the_right_galaxies():
    source = (REPO / "scripts" / "audit" / "full_dr2_smoke.py").read_text()
    # 2 galaxies, batch 1, accum 2 is one step per epoch, so epochs must be derived.
    assert "steps_per_epoch = max(1, math.ceil(" in source
    assert "epochs = math.ceil(args.max_updates / steps_per_epoch)" in source
    # measurement must not fall over missing tensors outside the limited galaxies
    assert "limit=measurement_cfg.limit_train_galaxies" in source
    # the shape guard cannot refuse a cross-grid load; the provenance guard must
    assert "shapes_identical_by_construction" in source
    assert 'refused_by_128_model": contract_refused' in source


def test_every_smoke_call_site_matches_the_helper_signatures():
    """The dispatched job can only be debugged from its log, so check the call sites here."""
    import ast
    source = (REPO / "scripts" / "audit" / "full_dr2_smoke.py").read_text()
    tree = ast.parse(source)
    helpers = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {"measure_batch", "_refuse_cross_contract",
                                                               "_peak_rss_mb", "_sha256"}:
            args = [arg.arg for arg in node.args.args]
            if node.args.kwarg is not None:
                helpers[node.name] = None
            else:
                helpers[node.name] = set(args) | {arg.arg for arg in node.args.kwonlyargs}
    assert helpers["measure_batch"] is not None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            accepted = helpers.get(node.func.id)
            if accepted is None:
                continue
            for keyword in node.keywords:
                assert keyword.arg in accepted, (
                    f"{node.func.id}() is called with unknown keyword {keyword.arg!r}; "
                    f"accepted: {sorted(accepted)}")


def test_validation_can_be_limited_and_is_never_silently_skipped():
    pytest.importorskip("torch")
    from galfold.canonical_training import PipelineError, TrainConfig
    config = TrainConfig(limit_val_galaxies=2)
    assert config.validate().limit_val_galaxies == 2
    assert config.as_dict()["limit_val_galaxies"] == 2
    with pytest.raises(PipelineError):
        TrainConfig(limit_val_galaxies=0).validate()
    source = (REPO / "src" / "galfold" / "canonical_training.py").read_text()
    assert 'self.evaluate("val", limit=cfg.limit_val_galaxies)' in source

    smoke = (REPO / "scripts" / "audit" / "full_dr2_smoke.py").read_text()
    assert '"validation": validation' in smoke
    assert 'validation["exercised"]' in smoke
    assert "--val-galaxies" in smoke
    workflow = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    assert "--galaxy-ids" in workflow and "--val-galaxies 1" in workflow


def test_acquisition_can_be_restricted_to_named_galaxies():
    source = (REPO / "scripts" / "data" / "acquire_full_dr2.py").read_text()
    assert "galaxy_ids: Optional[Sequence[int]] = None" in source
    assert "if wanted is not None and sid not in wanted:" in source
    assert '"--galaxy-ids"' in source


def test_the_smoke_measurement_detaches_before_asking_for_finiteness():
    source = (REPO / "scripts" / "audit" / "full_dr2_smoke.py").read_text()
    assert "np.isfinite(float(v.detach()))" in source
    assert "np.isfinite(v) for k, v in losses.items()" not in source


def test_the_workflow_never_passes_multiline_python_to_dash_c():
    yaml = pytest.importorskip("yaml")
    jobs = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())["jobs"]
    for name, job in jobs.items():
        for step in job.get("steps", []):
            script = step.get("run") or ""
            for chunk in script.split('-c "')[1:]:
                payload = chunk.split('"', 1)[0]
                assert "\n" not in payload.strip(), (
                    f"{name}: python -c gets a multi-line program, which is an indentation error")
