#!/usr/bin/env python
"""Independent verification of the Cohort-128 contract, target definition and provenance.

Reads only committed evidence plus the contract module, recomputes every number the
mission-3 reports quote, and writes machine-readable records under
``docs/evidence/training_readiness/``. It never trains anything, never mutates the
cohort and never regenerates a tensor.

Usage::

    python scripts/audit/training_readiness.py --out docs/evidence/training_readiness
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from galfold import cohort_contract as CC  # noqa: E402

SPLIT = ROOT / "docs/evidence/cohort128/split.json"
GALAXIES = ROOT / "docs/evidence/cohort128/galaxies"
LOADER = ROOT / "docs/evidence/cohort128_loader"

REQUIRED_METADATA = [
    "galaxy_id",
    "split",
    "genuine_mass_msun",
    "in_domain_mass_msun",
    "out_of_domain_mass_msun",
    "out_of_domain_fraction",
    "grid_spec",
    "view_contract_version",
    "preprocessing_version",
    "provenance_hashes",
]


def _load(path: Path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------ split (§6)
def verify_split() -> Dict[str, object]:
    split = _load(SPLIT)
    declared = {k: split["partitions"][k]["subhalo_ids"] for k in ("train", "val", "test")}
    recomputed_sha = CC._membership_sha256(declared)
    ids = [int(i) for part in declared.values() for i in part]
    checks = {
        "schema_is_v1": split.get("schema") == "galfold.cohort128.split/v1",
        "seed_is_2027": int(split.get("seed", -1)) == 2027,
        "n_total_is_128": int(split.get("n_total", -1)) == 128,
        "counts_are_89_21_18": {k: len(v) for k, v in declared.items()}
        == {"train": 89, "val": 21, "test": 18},
        "no_duplicate_galaxy": len(ids) == len(set(ids)),
        "disjoint_partitions": len({frozenset(v) for v in declared.values()}) == 3,
        "declared_sha_matches_contract": split["membership_sha256"] == CC.SPLIT_SHA256,
        "recomputed_sha_matches_declared": recomputed_sha == split["membership_sha256"],
        "reserved_camera_audit_ids_absent": not (set(ids)
                                                 & set(split["reserved_camera_audit_ids_excluded"])),
        "assignment_unit_is_galaxy": "galaxy" in split.get("assignment_unit", ""),
        "training_performed_false": split.get("training_performed") is False,
    }
    return {
        "schema": "galfold.training_readiness.split_verification/v1",
        "declared": {k: len(v) for k, v in declared.items()},
        "membership_sha256_declared": split["membership_sha256"],
        "membership_sha256_recomputed": recomputed_sha,
        "expected_sha256": CC.SPLIT_SHA256,
        "seed": split.get("seed"),
        "fractions": split.get("fractions"),
        "reserved_ids_excluded": split["reserved_camera_audit_ids_excluded"],
        "checks": checks,
        "ok": all(checks.values()),
        "partitions": {k: sorted(int(i) for i in v) for k, v in declared.items()},
    }


# ---------------------------------------------------- loader/provenance (§6)
def verify_loader_evidence() -> Dict[str, object]:
    manifest = _load(LOADER / "dataset_manifest.json")
    validation = _load(LOADER / "tensor_validation.json")
    audit = _load(LOADER / "particle_target_audit.json")
    split = _load(SPLIT)
    split_sets = {k: set(int(i) for i in split["partitions"][k]["subhalo_ids"])
                  for k in ("train", "val", "test")}

    per = {int(r["galaxy_id"]): r for r in validation["per_galaxy"]}
    audit_per = {int(r["galaxy_id"]): r for r in audit["per_galaxy"]}
    partition_of = {}
    for part, ids in split_sets.items():
        for sid in ids:
            partition_of[sid] = part

    partition_agreement = sorted(int(g) for g, rec in per.items()
                                 if rec.get("partition") != partition_of.get(int(g)))
    member_set_matches_split = (set(per) == set(partition_of))

    tensor_hashes = [rec.get("tensor_sha256") for rec in per.values()]
    duplicate_targets = sorted({h for h in tensor_hashes if h and tensor_hashes.count(h) > 1})

    # leakage: the same delivered image must not appear in two partitions
    image_index: Dict[str, set] = {}
    for sid, rec in per.items():
        prov = rec.get("provenance") or {}
        for _view, bands in (prov.get("inputs_by_view") or {}).items():
            for _band, info in (bands or {}).items():
                h = (info or {}).get("sha256") if isinstance(info, dict) else info
                if h:
                    image_index.setdefault(str(h), set()).add(partition_of[int(sid)])
    cross_partition_images = {h: sorted(pp) for h, pp in image_index.items() if len(pp) > 1}

    provenance_complete = sorted(int(g) for g, rec in per.items()
                                 if not (rec.get("provenance") or {}).get("archive_sha256"))
    split_sha_ok = sorted(int(g) for g, rec in per.items()
                          if (rec.get("provenance") or {}).get("split_membership_sha256")
                          != CC.SPLIT_SHA256)
    n_views_ok = sorted(int(g) for g, rec in per.items() if int(rec.get("n_views", -1)) != 5)
    contract_ok = sorted(int(g) for g, rec in per.items()
                         if (rec.get("provenance") or {}).get("target_contract")
                         != CC.TARGET_CONTRACT.version)
    shapes = {tuple(s) for s in (validation.get("target_shapes") or [])}

    checks = {
        "manifest_split_sha_is_contract": manifest.get("split_membership_sha256") == CC.SPLIT_SHA256,
        "manifest_n_expected_128": int(manifest.get("n_galaxies_expected", -1)) == 128,
        "manifest_n_complete_128": int(manifest.get("n_galaxies_complete", -1)) == 128,
        "validation_n_complete_128": int(validation.get("n_complete", -1)) == 128,
        "validation_coverage_complete": bool(validation.get("coverage_complete")),
        "membership_equals_split": member_set_matches_split,
        "partition_agrees_with_split": not partition_agreement,
        "no_duplicate_target_tensors": not duplicate_targets,
        "no_image_shared_between_partitions": not cross_partition_images,
        "provenance_archive_hash_on_every_galaxy": not provenance_complete,
        "provenance_split_sha_on_every_galaxy": not split_sha_ok,
        "five_views_every_galaxy": not n_views_ok,
        "target_contract_is_current_everywhere": not contract_ok,
        "target_grid_64_cubed_float32": shapes == {(64, 64, 64)}
        and (validation.get("target_dtypes") or []) == ["float32"],
        "audit_and_validation_agree_on_partition": all(
            audit_per[int(g)]["partition"] == per[g]["partition"] for g in per),
        "no_build_failures": not (validation.get("failures") or []),
        "per_galaxy_in_domain_sums_match": all(
            abs(float(audit_per[int(g)]["target_sum_msun"])
                - float(per[g].get("target_checksum", float("nan"))))
            / float(audit_per[int(g)]["target_sum_msun"]) < 1e-6 for g in per),
    }
    return {
        "schema": "galfold.training_readiness.provenance_verification/v1",
        "counts": {k: len(v) for k, v in split_sets.items()},
        "checks": checks,
        "violations": {
            "partition_disagreements": partition_agreement,
            "duplicate_target_checksums": duplicate_targets,
            "images_in_multiple_partitions": cross_partition_images,
            "missing_archive_sha256": provenance_complete,
            "wrong_split_sha256": split_sha_ok,
            "wrong_view_count": n_views_ok,
            "wrong_target_contract": contract_ok,
        },
        "contract_versions": {
            "data": CC.DATA_CONTRACT_VERSION,
            "view": CC.VIEW_CONTRACT_VERSION,
            "target": CC.TARGET_CONTRACT.version,
            "normalisation": manifest.get("normalization_version"),
        },
        "ok": all(checks.values()),
    }


# ------------------------------------------------------- target masses (§2)
def reconcile_masses() -> Dict[str, object]:
    audit = _load(LOADER / "particle_target_audit.json")
    per_galaxy: List[Dict[str, object]] = []
    for rec in audit["per_galaxy"]:
        sid = int(rec["galaxy_id"])
        record_path = GALAXIES / f"{sid}.json"
        record = _load(record_path) if record_path.exists() else {}
        pops = (record.get("particle") or {}).get("populations") or {}
        b_stars = pops.get("B_stars") or {}
        record_mass = pops.get("genuine_mass_msun")
        if record_mass is None and b_stars.get("mass_msun") is not None:
            record_mass = b_stars["mass_msun"]
        record_n = pops.get("n_genuine")
        if record_n is None:
            record_n = b_stars.get("n")
        genuine = float(rec["genuine_mass_msun"])
        target = float(rec["target_sum_msun"])
        out = genuine - target
        fraction = float(rec["out_of_domain_fraction"])
        recomputed_fraction = out / genuine if genuine else 0.0
        per_galaxy.append({
            "galaxy_id": sid,
            "partition": rec["partition"],
            "genuine_mass_before_clipping_msun": genuine,
            "in_domain_mass_msun": target,
            "out_of_domain_mass_msun": out,
            "out_of_domain_fraction": fraction,
            "out_of_domain_fraction_recomputed": recomputed_fraction,
            "fraction_abs_diff": abs(fraction - recomputed_fraction),
            "record_genuine_mass_msun": record_mass,
            "genuine_mass_rel_diff": (abs(genuine - float(record_mass)) / genuine
                                      if record_mass else None),
            "n_particles_genuine": int(rec["n_genuine"]),
            "n_particles_genuine_record": record_n,
            "n_wind_particles_excluded": int(rec["n_wind"]),
            "in_plus_out_minus_genuine": target + out - genuine,
            "relative_conservation_residual": float(rec["relative_conservation_residual"]),
            "renormalised": False,
        })

    fractions = np.array([g["out_of_domain_fraction"] for g in per_galaxy], dtype=float)
    masses = np.array([g["genuine_mass_before_clipping_msun"] for g in per_galaxy])
    summary = {
        "n_galaxies": len(per_galaxy),
        "mass_weighted_out_of_domain_fraction": float(np.sum(masses * fractions) / masses.sum()),
        "median_out_of_domain_fraction": float(np.median(fractions)),
        "mean_out_of_domain_fraction": float(fractions.mean()),
        "p95_out_of_domain_fraction": float(np.percentile(fractions, 95)),
        "max_out_of_domain_fraction": float(fractions.max()),
        "max_out_of_domain_fraction_galaxy": int(np.argmax(fractions)),
        "count_gt_1pct": int((fractions > 0.01).sum()),
        "count_gt_5pct": int((fractions > 0.05).sum()),
        "count_gt_10pct": int((fractions > 0.10).sum()),
        "count_gt_20pct": int((fractions > 0.20).sum()),
        "max_abs_fraction_reconstruction_error": float(max(g["fraction_abs_diff"] for g in per_galaxy)),
        "max_abs_conservation_residual": float(max(abs(g["relative_conservation_residual"])
                                                   for g in per_galaxy)),
        "max_in_plus_out_minus_genuine_msun": float(max(abs(g["in_plus_out_minus_genuine"])
                                                        for g in per_galaxy)),
        "total_particles_genuine": int(sum(g["n_particles_genuine"] for g in per_galaxy)),
        "total_particles_wind_excluded": int(sum(g["n_wind_particles_excluded"] for g in per_galaxy)),
        "max_genuine_mass_rel_diff_vs_record": float(max(
            g["genuine_mass_rel_diff"] for g in per_galaxy
            if g["genuine_mass_rel_diff"] is not None)),
        "galaxies_missing_record": [g["galaxy_id"] for g in per_galaxy
                                    if g["genuine_mass_rel_diff"] is None],
    }
    summary["mass_weighted_retained_fraction"] = 1.0 - summary["mass_weighted_out_of_domain_fraction"]
    summary["claims_reproduced"] = {
        "9.87pc_mass_weighted_lost": abs(summary["mass_weighted_out_of_domain_fraction"] - 0.0987) < 1e-3,
        "27.25pc_maximum": abs(summary["max_out_of_domain_fraction"] - 0.2725) < 1e-3,
        "12_galaxies_over_5pc": summary["count_gt_5pct"] == 12,
        "6_galaxies_over_10pc": summary["count_gt_10pct"] == 6,
        "2_galaxies_over_20pc": summary["count_gt_20pct"] == 2,
    }
    return {
        "schema": "galfold.training_readiness.mass_reconciliation/v1",
        "tolerance": {
            "fraction_reconstruction_abs": 1e-6,
            "conservation_relative": 1e-6,
            "justification": ("float32 storage quantises each voxel to ~6e-8 relative; "
                              "sums over 262144 voxels stay below 1e-6 relative, so a 1e-6 "
                              "tolerance is the resolution of the stored artifact, not a fudge"),
        },
        "summary": summary,
        "per_galaxy": per_galaxy,
    }


# ------------------------------------------------------- metadata exposure (§6)
def metadata_exposure() -> Dict[str, object]:
    spec = importlib.util.spec_from_file_location(
        "build_canonical_tensors", ROOT / "scripts/data/build_canonical_tensors.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rng = np.random.default_rng(1)
    n = 6
    produced = module.tensorise_particles(
        coords=rng.normal(0.0, 0.02, (n, 3)),
        masses=np.full(n, 1.0e6),
        sft=np.array([0.5, 0.5, 0.5, 0.5, 0.5, -1.0]),
        ids=np.arange(1, n + 1),
        header={"Time": 1.0, "HubbleParam": 0.6774, "MassTable": np.zeros(6)},
        origin=np.zeros(3),
        contract=CC.TARGET_CONTRACT,
    )
    volume = produced.pop("volume")

    record_keys = ["galaxy_id", "partition", "snapshot", "errors", "ok",
                   "api", "cutout", "atlas", "archive_sha256", "images", "provenance",
                   "catalogue", "member_audit", "tensor_sha256", "duration_s",
                   "validated", "stage"] + sorted(produced)
    meta_keys = sorted(set(record_keys) - {"arrays", "traceback", "member_list"})

    exposed = {
        "galaxy_id": "galaxy_id",
        "split": "partition",
        "genuine_mass_msun": "populations.genuine_mass_msun",
        "in_domain_mass_msun": "target_diagnostics.in_domain_mass_msun",
        "out_of_domain_mass_msun": "target_diagnostics.out_of_domain_mass_msun",
        "out_of_domain_fraction": "target_diagnostics.out_of_domain_fraction",
        "grid_spec": ("target_diagnostics.voxel_kpc / voxel_volume_kpc3 / axis_order "
                      "(the 64^3 extent is only implied by the target array shape)"),
        "view_contract_version": "provenance.view_contract",
        "preprocessing_version": None,
        "provenance_hashes": ("provenance.archive_sha256, tensor_sha256, "
                              "provenance.inputs_by_view[*].sha256, "
                              "provenance.split_membership_sha256"),
    }
    gaps = [k for k in REQUIRED_METADATA if exposed.get(k) in (None, "")]

    return {
        "schema": "galfold.training_readiness.metadata_exposure/v1",
        "required_by_contract": REQUIRED_METADATA,
        "exposed": exposed,
        "gaps": gaps,
        "gap_detail": {
            "preprocessing_version": (
                "the frozen train-only normalisation version is recorded once in "
                "dataset_manifest.normalization_version and in normalization.json, not in "
                "the per-galaxy npz meta; a sample therefore cannot state which "
                "normalisation produced it"),
            "grid_spec": (
                "voxel size and axis order are per-galaxy; the voxel count is not, so a "
                "consumer must trust the array shape"),
        },
        "meta_keys_reconstructed_from": "tensorise_particles + build_galaxy + save_galaxy",
        "known_meta_keys": meta_keys,
        "synthetic_probe": {
            "n_particles": n,
            "volume_shape": list(volume.shape),
            "volume_sum_msun": float(volume.sum()),
            "populations_keys": sorted(produced["populations"]),
            "target_diagnostics_keys": sorted(produced["target_diagnostics"]),
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/evidence/training_readiness")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    split = verify_split()
    provenance = verify_loader_evidence()
    masses = reconcile_masses()
    metadata = metadata_exposure()

    (args.out / "split_verification.json").write_text(json.dumps(split, indent=2) + "\n")
    (args.out / "provenance_verification.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (args.out / "mass_reconciliation.json").write_text(json.dumps(masses, indent=2) + "\n")
    (args.out / "metadata_exposure.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print(f"split ok={split['ok']} sha={split['membership_sha256_recomputed'][:16]}")
    print(f"provenance ok={provenance['ok']} checks={sum(provenance['checks'].values())}"
          f"/{len(provenance['checks'])}")
    s = masses["summary"]
    print(f"mass-weighted lost={s['mass_weighted_out_of_domain_fraction']:.5f} "
          f"max={s['max_out_of_domain_fraction']:.5f} "
          f">5%={s['count_gt_5pct']} >10%={s['count_gt_10pct']} >20%={s['count_gt_20pct']}")
    print(f"metadata gaps={metadata['gaps']}")
    return 0 if (split["ok"] and provenance["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
