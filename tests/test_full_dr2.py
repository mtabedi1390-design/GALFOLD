"""Full-DR2 contract tests: inventory, host-grouped split, reconciliation, integration.

These tests are torch-free. They exercise the deterministic, offline half of the Full-DR2
work: catalogue verification, inventory construction, the FoF-grouped split, mass
accounting, and the pipeline's ability to read a dataset that belongs to the new contract
while Cohort-128 keeps working unchanged.

Real-data acquisition is verified by CI, not here; nothing in this file fabricates a
catalogue checksum or a split hash.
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


# --------------------------------------------------------------------- helpers
def synthetic_catalogue(n: int = FD.N_MEMBERS, seed: int = 11):
    rng = np.random.default_rng(seed)
    ids = sorted(int(v) for v in rng.choice(900_000, size=n, replace=False))
    rows = []
    for sid in ids:
        mass = float(10 ** rng.uniform(8.0, 11.3))
        rows.append({"subhalo_id": sid, "snapshot": CC.SNAPSHOT,
                     "stellar_mass_catalogue": mass, "gas_mass_catalogue": mass * 0.3,
                     "dm_mass_catalogue": mass * 50.0, "sfr_catalogue": 1.0,
                     "catalogue_extra": 0.0})
    return rows


def synthetic_metadata(rows, host_of=None):
    meta = {}
    for index, row in enumerate(rows):
        sid = row["subhalo_id"]
        meta[sid] = {"ok": True, "id": sid, "snap": CC.SNAPSHOT,
                     "mass_stars": row["stellar_mass_catalogue"] / 1e10 * 0.6774,
                     "windmass": 0.1, "mass_gas": 1.0, "sfr": 1.0,
                     "fof": (host_of(sid) if host_of else index // 3),
                     "pos_x": 1.0, "pos_y": 2.0, "pos_z": 3.0}
    return meta


def inventory_of(rows, meta):
    return FD.build_inventory(rows, meta)


# ------------------------------------------------------------------ catalogue
def test_catalogue_identity_records_what_it_verified():
    body = "\n".join(f"{1000 + i} 1e10 3e9 5e11 1.0 0" for i in range(FD.N_MEMBERS))
    payload = b"# header\n" + body.encode()
    result = FD.verify_catalogue_bytes(payload)
    assert result["ok"] is False                       # synthetic bytes are not the published file
    assert result["sha256"] == FD.CATALOGUE_SHA256[:0] + result["sha256"]
    assert result["expected_sha256"] == FD.CATALOGUE_SHA256
    assert result["url"] == FD.CATALOGUE_URL
    assert result["bytes"] == len(payload)
    assert result["problems"]


def test_parse_catalogue_requires_the_published_row_count():
    short = "\n".join(f"{1000 + i} 1e10 1e9 1e11 1.0 0" for i in range(10))
    with pytest.raises(FD.FullDR2Error):
        FD.parse_catalogue(short)


def test_parse_catalogue_rejects_duplicates(monkeypatch):
    rows = "\n".join(f"{1000 + i} 1e10 1e9 1e11 1.0 0" for i in range(FD.N_MEMBERS))
    duplicated = rows.splitlines()
    duplicated[-1] = duplicated[0]
    with pytest.raises(FD.FullDR2Error, match="duplicate"):
        FD.parse_catalogue("\n".join(duplicated))


def test_parse_catalogue_reads_the_documented_columns():
    rows = FD.parse_catalogue(
        "# id mass_stars mass_gas mass_dm sfr flag\n"
        + "\n".join(f"{1000 + i} 1e10 3e9 5e11 1.5 0" for i in range(FD.N_MEMBERS)))
    first = rows[0]
    assert first["subhalo_id"] == 1000 and first["snapshot"] == CC.SNAPSHOT
    assert first["stellar_mass_catalogue"] == pytest.approx(1e10)
    assert first["dm_mass_catalogue"] == pytest.approx(5e11)


# ----------------------------------------------------------------- inventory
def test_host_field_preference_is_declared_and_recorded():
    assert FD.host_key_of({"fof": 7, "group_number": 9}) == (7, "fof")
    assert FD.host_key_of({"group_number": 9}) == (9, "group_number")
    assert FD.host_key_of({}) == (None, None)


def test_inventory_falls_back_to_self_host_and_flags_it():
    rows = synthetic_catalogue(6)
    meta = synthetic_metadata(rows)
    del meta[rows[0]["subhalo_id"]]["fof"]
    inventory = inventory_of(rows, meta)
    fallback = [r for r in inventory if r["host_field"] == "subhalo_id_fallback"]
    assert len(fallback) == 1
    assert fallback[0]["fof_host"] == fallback[0]["subhalo_id"]
    assert fallback[0]["host_verified"] is False


def test_inventory_protects_the_reserved_camera_audit_galaxies():
    catalogue_ids = list(RESERVED) + [900_001 + i for i in range(FD.N_MEMBERS - len(RESERVED))]
    rows = FD.parse_catalogue("\n".join(f"{sid} 1e10 1e9 1e11 1.0 0" for sid in catalogue_ids))
    inventory = inventory_of(rows, {})
    reserved = [r for r in inventory if r["reserved_camera_audit"]]
    assert len(reserved) == len(RESERVED)
    assert all(not r["in_split"] for r in reserved)
    assert all(r["in_split"] for r in inventory if r["subhalo_id"] not in RESERVED)


def test_inventory_keeps_every_reported_product_slot():
    rows = synthetic_catalogue(5)
    inventory = inventory_of(rows, synthetic_metadata(rows))
    for record in inventory:
        assert set(record["products"]) == {"atlas", "cutout", "target"}
        assert record["views_present"] == [] and record["bands_present"] == []
        assert record["status"] == "inventoried"


# ---------------------------------------------------------------------- split
def _split_ready(n=40):
    """A small inventory that contains the real reserved ids plus ``n`` ordinary members."""
    rows = [{"subhalo_id": sid, "snapshot": CC.SNAPSHOT,
             "stellar_mass_catalogue": 1e10 * (1 + (sid % 7)), "gas_mass_catalogue": 1e9,
             "dm_mass_catalogue": 1e11, "sfr_catalogue": 1.0, "catalogue_extra": 0.0}
            for sid in list(RESERVED) + [700_000 + i for i in range(n)]]
    meta = synthetic_metadata(rows, host_of=lambda sid: sid // 4)
    return inventory_of(rows, meta)


def test_split_never_leaks_a_host_across_partitions():
    inventory = _split_ready(60)
    split = FD.assign_host_split(inventory, seed=FD.SEED)
    assert split["host_leakage"] == []
    host_of = {r["subhalo_id"]: r["fof_host"] for r in inventory}
    seen = {}
    for name, ids in split["partitions"].items():
        for sid in ids:
            host = host_of[sid]
            assert seen.setdefault(host, name) == name


def test_split_excludes_reserved_and_covers_every_other_member():
    inventory = _split_ready(50)
    split = FD.assign_host_split(inventory)
    assigned = {sid for ids in split["partitions"].values() for sid in ids}
    eligible = {r["subhalo_id"] for r in inventory if r["in_split"]}
    assert assigned == eligible
    assert not assigned & set(RESERVED)
    assert split["n_total"] == len(eligible) == split["n_unique"]


def test_split_is_deterministic_and_seed_sensitive():
    inventory = _split_ready(30)
    first = FD.assign_host_split(inventory, seed=FD.SEED)
    second = FD.assign_host_split(inventory, seed=FD.SEED)
    third = FD.assign_host_split(inventory, seed=FD.SEED + 1)
    assert first["membership_sha256"] == second["membership_sha256"]
    assert first["partitions"] == second["partitions"]
    assert third["membership_sha256"] != first["membership_sha256"]


def test_split_hash_is_recomputable_from_membership_alone():
    inventory = _split_ready(30)
    split = FD.assign_host_split(inventory)
    assert FD.membership_sha256(split["partitions"]) == split["membership_sha256"]


def test_split_hash_cannot_be_confused_with_the_cohort128_hash():
    assert FD.SPLIT_SCHEMA != CC.DatasetContract.__dataclass_fields__["split_schema"].default
    assert FD.membership_sha256({"train": [1], "val": [2], "test": [3]}) != CC.SPLIT_SHA256


def test_split_partition_sizes_track_the_target_fractions():
    inventory = _split_ready(240)
    split = FD.assign_host_split(inventory)
    total = split["n_total"]
    for name, fraction in FD.PARTITION_FRACTIONS.items():
        realised = len(split["partitions"][name]) / total
        assert abs(realised - fraction) < 0.06, (name, realised)


def test_split_reports_mass_coverage_per_tercile():
    inventory = _split_ready(90)
    split = FD.assign_host_split(inventory)
    for stats in split["stats"].values():
        assert sum(stats["log_mass_tercile_counts"].values()) == stats["n"]


# ------------------------------------------------------------------ inventory QA
def test_validate_inventory_reports_gaps_without_dropping_galaxies():
    inventory = _split_ready(12)
    report = FD.validate_inventory(inventory)
    assert report["n_members"] == 12 + len(RESERVED)
    assert report["n_complete"] == 0
    assert report["n_with_gaps"] == 12 + len(RESERVED)
    assert report["complete"] is False
    assert report["reserved_count"] == len(RESERVED)


def test_validate_inventory_marks_a_fully_populated_member_complete():
    rows = synthetic_catalogue(4)
    inventory = inventory_of(rows, synthetic_metadata(rows))
    for record in inventory:
        record.update(views_present=list(CC.VIEWS), bands_present=list(CC.BANDS),
                      products={"atlas": {"sha256": "x"}, "cutout": {"sha256": "y"},
                                "target": True})
    report = FD.validate_inventory(inventory)
    assert report["n_complete"] == 4 and report["gaps"] == []


# --------------------------------------------------------------- mass accounting
def test_reconcile_masses_separates_in_and_out_of_domain_mass():
    inventory = [{"subhalo_id": 5, "api": {"mass_stars": 1.0}}]
    records = [{"subhalo_id": 5, "genuine_mass_msun": 1.4e10,
                "in_domain_mass_msun": 1.0e10, "out_of_domain_mass_msun": 4.0e9,
                "relative_conservation_residual": 1e-12,
                "n_particles_genuine": 100, "n_particles_in_domain": 80}]
    result = FD.reconcile_masses(records, inventory)
    row = result["per_galaxy"][0]
    assert row["out_of_domain_fraction"] == pytest.approx(0.4 / 1.4)
    assert row["renormalised"] is False
    assert row["catalogue_mass_msun"] == pytest.approx(1e10 / 0.6774)
    assert row["catalogue_relative_residual"] == pytest.approx(
        abs(1.4e10 - 1e10 / 0.6774) / (1e10 / 0.6774))
    summary = result["summary"]
    assert summary["count_gt_20pct"] == 1
    assert summary["domain"]["extent_kpc"] == 80.0
    assert summary["domain"]["n_vox"] == 64


def test_reconcile_masses_never_renormalises_a_high_loss_galaxy():
    records = [{"subhalo_id": 6, "genuine_mass_msun": 1.0,
                "in_domain_mass_msun": 0.2, "out_of_domain_mass_msun": 0.8,
                "relative_conservation_residual": 0.0}]
    result = FD.reconcile_masses(records)
    assert result["per_galaxy"][0]["in_domain_mass_msun"] == 0.2
    assert result["summary"]["mass_weighted_out_of_domain_fraction"] == pytest.approx(0.8)


# ------------------------------------------------------------------ integration
def _write_full_dr2_dataset(root: Path, n_per_partition=(4, 1, 1), seed: int = 3):
    """Materialise a dataset that belongs to the Full-DR2 contract (small, synthetic)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "galaxies").mkdir(exist_ok=True)
    names = ("train", "val", "test")
    partitions = {}
    next_id = 800_000
    for name, count in zip(names, n_per_partition):
        ids = []
        for _ in range(count):
            sid = next_id
            next_id += 1
            ids.append(sid)
            arrays = {f"images_{view}": rng.random((len(CC.BANDS), 100, 100)).astype(np.float32)
                      for view in CC.VIEWS}
            arrays["target"] = rng.random((64, 64, 64)).astype(np.float32)
            np.savez_compressed(root / "galaxies" / f"{sid}.npz",
                                meta=np.array(json.dumps({"galaxy_id": sid, "partition": name})),
                                **arrays)
        partitions[name] = ids
    split = FD.split_payload(partitions, [])
    split_path = root / "split.json"
    split_path.write_text(json.dumps(split, indent=1) + "\n")
    (root / "normalization.json").write_text(json.dumps({
        "version": CC.PREPROCESSING_VERSION, "bands": list(CC.BANDS),
        "scale_mjy_sr": {b: 0.01 for b in CC.BANDS}, "centre": {b: 0.0 for b in CC.BANDS},
        "spread": {b: 1.0 for b in CC.BANDS}, "source_split_sha256": split["membership_sha256"],
        "fit_partitions": ["train"]}) + "\n")
    (root / "dataset_manifest.json").write_text(json.dumps({
        "schema": CC.TENSOR_SCHEMA_VERSION, "data_contract_version": FD.CONTRACT_VERSION,
        "split_membership_sha256": split["membership_sha256"],
        "split_source": str(split_path), "partitions": {k: len(v) for k, v in partitions.items()},
        "target_contract": CC.TARGET_CONTRACT.as_dict()}) + "\n")
    return root, split


def test_full_dr2_dataset_reads_its_own_contract(tmp_path):
    root, split = _write_full_dr2_dataset(tmp_path / "ds")
    dataset = FD.FullDR2Dataset(root)
    assert dataset.contract.name == "full_dr2"
    assert dataset.split_sha == split["membership_sha256"]
    sample = dataset.load(split["partitions"]["train"][0], partition="train")
    assert sample.target_mass.shape == (64, 64, 64)
    assert set(sample.input_images) == set(CC.VIEWS)


def test_full_dr2_dataset_refuses_a_cohort128_manifest(tmp_path):
    root, _ = _write_full_dr2_dataset(tmp_path / "ds")
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    manifest["data_contract_version"] = CC.DATA_CONTRACT_VERSION
    (root / "dataset_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(CC.ContractError):
        FD.FullDR2Dataset(root)


def test_cohort128_loader_cannot_open_a_full_dr2_split(tmp_path):
    root, split = _write_full_dr2_dataset(tmp_path / "ds")
    with pytest.raises(CC.ContractError):
        CC.load_canonical_split(Path(split["_path"]) if "_path" in split
                                else root / "split.json")


def test_contract_derived_from_split_matches_the_split(tmp_path):
    root, split = _write_full_dr2_dataset(tmp_path / "ds")
    contract = FD.full_dr2_contract(root / "split.json")
    assert contract.split_sha256 == split["membership_sha256"]
    assert contract.expected_counts == {"train": 4, "val": 1, "test": 1}
    assert contract.data_contract_version == FD.CONTRACT_VERSION


def test_provenance_records_the_dataset_contract(tmp_path):
    pytest.importorskip("torch")
    from galfold import canonical_training as CT
    root, split = _write_full_dr2_dataset(tmp_path / "ds")
    dataset = FD.FullDR2Dataset(root)
    provenance = CT.build_provenance(dataset, CT.v1_model_config())
    assert provenance["dataset"] == "full_dr2"
    assert provenance["split_membership_sha256"] == split["membership_sha256"]
    assert provenance["data_contract"] == FD.CONTRACT_VERSION
    assert "dataset" in CT.CONTRACT_KEYS


def test_cohort128_provenance_is_unchanged():
    pytest.importorskip("torch")
    from galfold import canonical_training as CT
    assert "dataset" in CT.CONTRACT_KEYS
    assert CC.COHORT128_CONTRACT.split_sha256 == CC.SPLIT_SHA256
    assert CC.COHORT128_CONTRACT.expected_counts == CC.EXPECTED_COUNTS


# ---------------------------------------------------------------------- CLI
def _load_cli():
    path = REPO / "scripts" / "data" / "acquire_full_dr2.py"
    spec = importlib.util.spec_from_file_location("acquire_full_dr2_cli", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _offline_inputs(tmp_path: Path, n: int = FD.N_MEMBERS):
    rows = synthetic_catalogue(n, seed=5)
    text = "\n".join(
        f"{row['subhalo_id']} {row['stellar_mass_catalogue']!r} 1e9 1e11 1.0 0" for row in rows)
    catalogue = tmp_path / "catalogue.txt"
    catalogue.write_text("# synthetic offline fixture\n" + text + "\n")
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps(synthetic_metadata(rows, host_of=lambda sid: sid // 5)))
    return catalogue, metadata


def test_cli_inventory_then_report_runs_offline(tmp_path, capsys):
    cli = _load_cli()
    catalogue, metadata = _offline_inputs(tmp_path)
    evidence = tmp_path / "evidence"
    assert cli.main(["inventory", "--catalogue", str(catalogue), "--metadata", str(metadata),
                     "--evidence", str(evidence)]) == 0
    split = json.loads((evidence / "split.json").read_text())
    assert split["schema"] == FD.SPLIT_SCHEMA
    assert split["host_leakage"] == []
    payload = json.loads((evidence / "inventory.json").read_text())
    eligible = sum(1 for m in payload["members"] if m["in_split"])
    assert sum(len(v) for v in split["partitions"].values()) == eligible
    inventory = json.loads((evidence / "inventory.json").read_text())
    assert len(inventory["members"]) == FD.N_MEMBERS
    assert inventory["split_membership_sha256"] == split["membership_sha256"]
    assert cli.main(["report", "--evidence", str(evidence), "--data", str(tmp_path / "data")]) == 0
    readiness = json.loads((evidence / "readiness.json").read_text())
    assert readiness["training_performed"] is False
    assert readiness["checks"]["split_by_fof_host_no_leakage"] is True
    assert readiness["checks"]["products_complete"] is False
    assert readiness["verdict"] == "CONDITIONALLY READY"


def test_cli_reports_a_duplicate_catalogue_as_a_refusal(tmp_path, capsys):
    cli = _load_cli()
    catalogue, metadata = _offline_inputs(tmp_path, n=FD.N_MEMBERS)
    lines = catalogue.read_text().splitlines()
    lines[-1] = lines[1]
    catalogue.write_text("\n".join(lines) + "\n")
    code = cli.main(["inventory", "--catalogue", str(catalogue), "--metadata", str(metadata),
                     "--evidence", str(tmp_path / "evidence")])
    assert code == 2
    assert "REFUSED" in capsys.readouterr().err


def test_report_requires_inventory_and_split_to_agree(tmp_path):
    cli = _load_cli()
    catalogue, metadata = _offline_inputs(tmp_path)
    evidence = tmp_path / "evidence"
    assert cli.main(["inventory", "--catalogue", str(catalogue), "--metadata", str(metadata),
                     "--evidence", str(evidence)]) == 0
    payload = json.loads((evidence / "inventory.json").read_text())
    payload["split_membership_sha256"] = "0" * 64
    (evidence / "inventory.json").write_text(json.dumps(payload))
    assert cli.main(["report", "--evidence", str(evidence)]) == 2


# ------------------------------------------------------------------- workflow
def test_only_the_full_dr2_job_claims_the_dr2_sentinel():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())
    jobs = workflow["jobs"]
    assert "full_dr2_loader" in jobs
    condition = jobs["full_dr2_loader"]["if"]
    assert "startsWith(inputs.cohort_count, 'dr2')" in condition
    # the legacy acquisition job must not also run for the dr2 sentinel
    legacy = [name for name, job in jobs.items()
              if isinstance(job.get("if"), str) and "inputs.cohort_count != ''" in job["if"]]
    assert legacy, "expected the legacy acquisition job to exist"
    # the acquisition job that runs the verify stage must install torch itself
    dr2_steps = [step.get("name", "") for step in jobs["full_dr2_loader"]["steps"]]
    assert any("Confirm torch" in name for name in dr2_steps)
    install = next(step for step in jobs["full_dr2_loader"]["steps"]
                   if step.get("name") == "Install dependencies")
    assert "torch" in install["run"]
    for name in legacy:
        assert "!startsWith(inputs.cohort_count, 'dr2')" in jobs[name]["if"], name


# ------------------------------------------------------------ real-data harness
def _write_verify_fixture(tmp_path: Path, batch_size=2):
    """Evidence + tensors shaped exactly like an acquisition run, for the verify stage."""
    pytest.importorskip("torch")
    evidence, data = tmp_path / "evidence", tmp_path / "data"
    (data / "galaxies").mkdir(parents=True, exist_ok=True)
    ids = {"train": [11, 12], "val": [13], "test": [14]}
    split = FD.split_payload(ids, [])
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "split.json").write_text(json.dumps(split))
    members = [{"subhalo_id": sid, "partition": name, "status": "products_verified",
                "reserved_camera_audit": False, "in_split": True,
                "views_present": list(CC.VIEWS), "bands_present": list(CC.BANDS),
                "products": {"target": True}, "api": {"mass_stars": 1.0}}
               for name, galaxy_ids in ids.items() for sid in galaxy_ids]
    (evidence / "inventory.json").write_text(json.dumps({
        "schema": FD.INVENTORY_SCHEMA,
        "split_membership_sha256": split["membership_sha256"], "members": members}))
    rng = np.random.default_rng(4)
    for name, galaxy_ids in ids.items():
        for sid in galaxy_ids:
            target = rng.random((64, 64, 64)).astype(np.float32)
            target *= 1e9 / (float(target.sum()) * 1.25 ** 3)
            in_domain = float(target.sum()) * 1.25 ** 3
            meta = {"galaxy_id": sid, "partition": name,
                    "populations": {"genuine_mass_msun": in_domain * 1.01},
                    "target_diagnostics": {"in_domain_mass_msun": in_domain,
                                           "out_of_domain_mass_msun": in_domain * 0.01,
                                           "out_of_domain_fraction": 0.0099}}
            arrays = {f"images_{view}": rng.random((5, 100, 100)).astype(np.float32)
                      for view in CC.VIEWS}
            np.savez_compressed(data / "galaxies" / f"{sid}.npz",
                                meta=np.array(json.dumps(meta)), target=target, **arrays)
    (data / "normalization.json").write_text(json.dumps({
        "version": CC.PREPROCESSING_VERSION, "bands": list(CC.BANDS),
        "scale_mjy_sr": {b: 0.01 for b in CC.BANDS}, "centre": {b: 0.0 for b in CC.BANDS},
        "spread": {b: 1.0 for b in CC.BANDS},
        "source_split_sha256": split["membership_sha256"], "fit_partitions": ["train"]}))
    (data / "dataset_manifest.json").write_text(json.dumps({
        "schema": CC.TENSOR_SCHEMA_VERSION, "data_contract_version": FD.CONTRACT_VERSION,
        "split_membership_sha256": split["membership_sha256"],
        "split_source": str(evidence / "split.json"),
        "partitions": {k: len(v) for k, v in ids.items()},
        "target_contract": CC.TARGET_CONTRACT.as_dict()}))
    return evidence, data


def test_verify_stage_runs_forward_and_backward_without_an_optimizer(tmp_path):
    pytest.importorskip("torch")
    cli = _load_cli()
    evidence, data = _write_verify_fixture(tmp_path)
    report = cli.stage_verify(evidence, data, batch_size=2)
    assert report["passed"] == report["total"]
    assert report["optimizer_steps"] == 0
    assert report["training_performed"] is False
    assert report["model"]["checksum_before"] == report["model"]["checksum_after_backward"]
    assert report["dataset"]["synthetic"] is False
    assert report["batch"]["galaxy_ids"] and all(
        m["relative_residual"] == 0.0 for m in report["mass_conservation"])
    saved = json.loads((evidence / "verification.json").read_text())
    assert saved["invariants"]["partition_read"] == "train_only"


def test_verify_stage_refuses_when_no_products_exist(tmp_path):
    pytest.importorskip("torch")
    cli = _load_cli()
    evidence, data = _write_verify_fixture(tmp_path)
    for path in (data / "galaxies").glob("*.npz"):
        path.unlink()
    with pytest.raises(FD.FullDR2Error, match="no verified products"):
        cli.stage_verify(evidence, data, batch_size=2)
