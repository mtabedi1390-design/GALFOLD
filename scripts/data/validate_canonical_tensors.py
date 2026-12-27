"""CPU-only validation of the canonical Cohort-128 tensors and the data contract.

This is not training: no model, no optimizer, no parameter update. It loads the
committed split, walks every galaxy in every partition, checks the tensors against
the declared contract, applies the saved training-only normalization, and writes the
machine-readable evidence the readiness gates read.

Usage::

    python scripts/data/validate_canonical_tensors.py \
        --tensors /tmp/cohort128_tensors --evidence docs/evidence/cohort128_loader
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from galfold import cohort_contract as CC  # noqa: E402

EVIDENCE_RECORDS = Path("docs/evidence/cohort128/galaxies")


def write(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate canonical Cohort-128 tensors")
    ap.add_argument("--tensors", type=Path, default=Path("/tmp/cohort128_tensors"))
    ap.add_argument("--evidence", type=Path, default=Path("docs/evidence/cohort128_loader"))
    ap.add_argument("--split", type=Path, default=Path("docs/evidence/cohort128/split.json"))
    ap.add_argument("--records", type=Path, default=EVIDENCE_RECORDS)
    ap.add_argument("--smoke-per-partition", type=int, default=1)
    ap.add_argument("--require-complete", action="store_true",
                    help="fail unless all 128 galaxies are present")
    args = ap.parse_args(argv)

    ev = args.evidence
    ev.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- split
    split = CC.load_canonical_split(args.split, expected_counts=CC.EXPECTED_COUNTS)
    view_samples = {p: len(split.samples(p)) for p in split.partitions}
    write(ev / "split_integration_audit.json", {
        "schema": "galfold.cohort128_loader.split/v1",
        "source_file": str(args.split),
        "membership_sha256": split.membership_sha256,
        "expected_sha256": CC.SPLIT_SHA256,
        "checksum_matches_contract": split.membership_sha256 == CC.SPLIT_SHA256,
        "seed": split.seed,
        "counts": {p: len(v) for p, v in split.partitions.items()},
        "expected_counts": CC.EXPECTED_COUNTS,
        "counts_match": {p: len(v) for p, v in split.partitions.items()} == CC.EXPECTED_COUNTS,
        "n_galaxies": len(split.all_ids),
        "n_unique_galaxies": len(set(split.all_ids)),
        "each_galaxy_once": len(set(split.all_ids)) == len(split.all_ids) == CC.COHORT_SIZE,
        "view_level_samples": view_samples,
        "note_on_views": ("a view-level sample is never an independent object: every view of a "
                          "galaxy resolves to the same partition through partition_of()"),
        "reserved_ids_present": sorted(set(split.all_ids) & set(CC.RESERVED_SUBHALO_IDS)),
        "reserved_excluded": not (set(split.all_ids) & set(CC.RESERVED_SUBHALO_IDS)),
        "implicit_resplit_available": False,
        "no_fallback_statement": ("load_canonical_split raises ContractError when the file is "
                                  "missing, altered, or disagrees with the checksum; "
                                  "assign_splits(seed=...) is not reachable from this contract"),
    })

    # ------------------------------------------------------------- contracts
    write(ev / "camera_contract_audit.json", {
        "schema": "galfold.cohort128_loader.camera/v1",
        "view_contract_version": CC.VIEW_CONTRACT_VERSION,
        "views": CC.view_contract(),
        "frozen_image_matrix": [list(r) for r in CC.FROZEN_IMAGE_MATRIX],
        "frozen_matrix_is_2d_only": True,
        "oracle_removed": {
            "angular_momentum_orientation_used": False,
            "target_derived_principal_axis_used": False,
            "statements": [
                "cohort_contract.VIS_* contain no particle-derived orientation",
                "no function in this module accepts a galaxy's particles or masses",
                "the view lines of sight come from published angles, not from images or particles",
            ],
        },
        "unresolved_geometry": [
            "absolute handedness of the published-angle convention",
            "near/far orientation (convention only)",
            "the frozen x-mirror is a 2D image operation, not a 3D camera basis",
        ],
        "geometry_verified": False,
        "operational_camera_frozen": True,
        "projection_losses_enabled": False,
    })
    write(ev / "input_contract.json", {
        "schema": "galfold.cohort128_loader.input/v1",
        "bands": list(CC.BANDS), "channel_order": list(CC.BANDS),
        "views": list(CC.VIEWS), "dust_treatment": CC.DUST_TREATMENT,
        "unit": CC.INTENSITY_UNIT,
        "allowlist": list(CC.INPUT_ALLOWLIST),
        "forbidden_tokens": list(CC.FORBIDDEN_INPUT_TOKENS),
        "image_plane_transform": [list(r) for r in CC.FROZEN_IMAGE_MATRIX],
        "transform_applied_at": "ingestion, exactly once",
        "native": {"image_size": 800, "pixel_kpc": 0.1, "fov_kpc": 80.0},
        "stored": {"image_size": 100, "pixel_kpc": 0.8, "fov_kpc": 80.0,
                   "downsampling": "8x8 block mean (surface-brightness preserving)"},
    })
    write(ev / "target_contract.json", CC.TARGET_CONTRACT.as_dict() | {
        "schema": "galfold.cohort128_loader.target/v1",
        "genuine_star_mask": "GFM_StellarFormationTime > 0",
        "wind_policy": "SFT <= 0 excluded from the target, recorded separately",
        "mass_field": "Masses (current), converted with 1e10 Msun/h -> Msun via /h",
        "renormalised": False,
        "outside_domain_policy": "excluded and reported per galaxy",
    })

    # --------------------------------------------------------------- dataset
    dataset = CC.CanonicalDataset(args.tensors, split=split, require_normalization=True)
    normalization = dataset.normalization
    assert normalization is not None
    write(ev / "normalization.json", normalization.as_dict() | {
        "schema": "galfold.cohort128_loader.preprocessing/v1",
        "fitted_on_partitions": list(normalization.fit_partitions),
        "training_galaxies_used": len(split.partitions["train"]),
        "validation_or_test_used": False,
    })

    # ------------------------------------------------------- cohort sweep
    per_galaxy: List[Dict] = []
    failures: List[Dict] = []
    smoke: Dict[str, Dict] = {}
    target_shapes: set = set()
    dtypes: set = set()
    conservation: List[float] = []
    out_of_domain: List[float] = []
    images_seen = 0
    particle_rows: List[Dict] = []
    for partition in ("train", "val", "test"):
        for index, sid in enumerate(split.partitions[partition]):
            try:
                sample = dataset.load(sid, partition=partition)
            except CC.ContractError as exc:
                failures.append({"galaxy_id": sid, "partition": partition, "error": str(exc)})
                continue
            problems = []
            if sample.snapshot != CC.SNAPSHOT:
                problems.append(f"snapshot {sample.snapshot}")
            for view, arr in sample.input_images.items():
                if arr.shape != (len(CC.BANDS), 100, 100):
                    problems.append(f"{view} shape {arr.shape}")
                if arr.dtype != np.float32:
                    problems.append(f"{view} dtype {arr.dtype}")
                if not np.isfinite(arr).all():
                    problems.append(f"{view} non-finite")
                if float(arr.max()) <= 0:
                    problems.append(f"{view} has no positive intensity")
                normalised = dataset.model_input(sample, view)
                if not np.isfinite(normalised).all():
                    problems.append(f"{view} normalized non-finite")
                images_seen += 1
            target = sample.target_mass
            target_shapes.add(tuple(target.shape))
            dtypes.add(str(target.dtype))
            if not np.isfinite(target).all():
                problems.append("target non-finite")
            if float(target.min()) < 0:
                problems.append("target has negative mass")
            if float(target.sum()) <= 0:
                problems.append("target contains no stellar mass inside the fixed domain")
            diag = (sample.metadata.get("target_diagnostics") or {})
            residual = diag.get("relative_conservation_residual")
            if residual is not None:
                conservation.append(abs(float(residual)))
            if diag.get("out_of_domain_fraction") is not None:
                out_of_domain.append(float(diag["out_of_domain_fraction"]))
            populations = sample.metadata.get("populations") or {}
            particle_rows.append({
                "galaxy_id": sid, "partition": partition,
                "n_genuine": populations.get("n_genuine"),
                "n_wind": populations.get("n_wind"),
                "genuine_mass_msun": populations.get("genuine_mass_msun"),
                "wind_mass_msun": populations.get("wind_mass_msun"),
                "target_sum_msun": float(np.asarray(target, dtype=np.float64).sum()),
                "relative_conservation_residual": residual,
                "out_of_domain_fraction": diag.get("out_of_domain_fraction"),
                "catalogue_residual_ppm": (sample.metadata.get("catalogue") or {})
                .get("relative_residual_ppm"),
                "units": sample.metadata.get("units"),
            })
            entry = {"galaxy_id": sid, "partition": partition,
                     "tensor_sha256": sample.metadata.get("tensor_sha256"),
                     "target_checksum": float(np.asarray(target, dtype=np.float64).sum()),
                     "n_views": len(sample.input_images),
                     "provenance": sample.metadata.get("provenance"),
                     "problems": problems}
            per_galaxy.append(entry)
            if problems:
                failures.append({"galaxy_id": sid, "partition": partition,
                                 "error": "; ".join(problems)})
            if index < args.smoke_per_partition:
                smoke[partition] = {
                    "galaxy_id": sid,
                    "views": sorted(sample.input_images),
                    "input_shape": list(next(iter(sample.input_images.values())).shape),
                    "input_dtype": str(next(iter(sample.input_images.values())).dtype),
                    "input_unit": CC.INTENSITY_UNIT,
                    "target_shape": list(target.shape),
                    "target_dtype": str(target.dtype),
                    "target_unit": CC.TARGET_CONTRACT.unit,
                    "normalized_shape": list(dataset.model_input(sample, "O1").shape),
                    "normalization_version": normalization.version,
                    "partition_of_galaxy": split.partition_of(sid),
                    "oracle_camera_used": False,
                }
    complete = {e["galaxy_id"] for e in per_galaxy}
    n_expected = len(split.all_ids)
    write(ev / "tensor_validation.json", {
        "schema": "galfold.cohort128_loader.validation/v1",
        "n_expected": n_expected,
        "n_complete": len(complete),
        "coverage_complete": len(complete) == n_expected,
        "complete_by_partition": {p: sum(1 for e in per_galaxy if e["partition"] == p)
                                  for p in split.partitions},
        "n_view_tensors": images_seen,
        "target_shapes": sorted(map(list, target_shapes)),
        "target_dtypes": sorted(dtypes),
        "max_abs_relative_conservation_residual": max(conservation) if conservation else None,
        "out_of_domain_fraction": {"median": float(np.median(out_of_domain)) if out_of_domain else None,
                                   "max": max(out_of_domain) if out_of_domain else None},
        "failures": failures,
        "per_galaxy": per_galaxy,
        "refusals": {
            "malformed_or_missing_galaxy": "CanonicalDataset.load raises ContractError",
            "partition_mismatch": "load(partition=...) rejects a galaxy from another partition",
            "missing_normalization": "CanonicalDataset(require_normalization=True) raises",
        },
    })
    write(ev / "particle_target_audit.json", {
        "schema": "galfold.cohort128_loader.particles/v1",
        "mask": "GFM_StellarFormationTime > 0 (genuine stars only)",
        "wind_policy": "SFT <= 0 excluded from the target and reported per galaxy",
        "mass_field": "Masses (current)",
        "unit_conversion": "1e10 Msun/h -> Msun via /h; ckpc/h comoving -> kpc via a/h",
        "domain": CC.TARGET_CONTRACT.as_dict(),
        "centering_provenance": "SubhaloPos from the TNG API subhalo metadata (absent from headers)",
        "n_galaxies": len(particle_rows),
        "totals": {
            "n_genuine": sum(r["n_genuine"] or 0 for r in particle_rows),
            "n_wind": sum(r["n_wind"] or 0 for r in particle_rows),
            "genuine_mass_msun": sum(r["genuine_mass_msun"] or 0.0 for r in particle_rows),
            "wind_mass_msun": sum(r["wind_mass_msun"] or 0.0 for r in particle_rows),
        },
        "conservation": {
            "max_abs_relative_residual": max(conservation) if conservation else None,
            "median_abs_relative_residual": float(np.median(conservation)) if conservation else None,
        },
        "out_of_domain": {
            "median_fraction": float(np.median(out_of_domain)) if out_of_domain else None,
            "max_fraction": max(out_of_domain) if out_of_domain else None,
        },
        "catalogue_residual_ppm": {
            "median": float(np.median([r["catalogue_residual_ppm"] for r in particle_rows
                                       if r["catalogue_residual_ppm"] is not None]))
            if any(r["catalogue_residual_ppm"] is not None for r in particle_rows) else None,
            "max": max((r["catalogue_residual_ppm"] for r in particle_rows
                        if r["catalogue_residual_ppm"] is not None), default=None),
        },
        "renormalised": False,
        "per_galaxy": particle_rows,
    })

    write(ev / "cpu_smoke_test.json", {
        "schema": "galfold.cohort128_loader.smoke/v1",
        "description": ("CPU-only load of one complete galaxy per partition: all five views, "
                        "the 3D target, and the saved training-only normalization applied"),
        "partitions": smoke,
        "training_started": False,
        "optimizer_instantiated": False,
        "gpu_used": False,
    })

    # ------------------------------------------------------------ leakage
    member_counts: Dict[str, int] = {}
    unrecognised: List[str] = []
    reference_records = 0
    for path in sorted(args.records.glob("*.json")):
        record = json.loads(path.read_text())
        classes = (record.get("dr2") or {}).get("member_classes") or {}
        reference_records += 1
        for key, count in classes.items():
            product = key.split("|")[0]
            member_counts[product] = member_counts.get(product, 0) + int(count)
            if product == "unknown":
                unrecognised.append(path.stem)
    inventory_summary = {}
    if (ev / "member_inventory.json").exists():
        inv = json.loads((ev / "member_inventory.json").read_text())
        inventory_summary = {
            "archives_examined": inv["archives_examined"],
            "counts_by_category": inv["counts_by_category"],
            "unrecognised": inv["unrecognised"],
            "complete": inv["complete"],
        }
    write(ev / "leakage_audit.json", {
        "member_inventory": inventory_summary,
        "schema": "galfold.cohort128_loader.leakage/v1",
        "input_allowlist": list(CC.INPUT_ALLOWLIST),
        "target_source": "PartType4 genuine stars (SFT > 0)",
        "diagnostic_exclusions": ["stellarmass.fits", "dust-free images", "FO/EO views",
                                  "gasmass/sfr/age/metallicity maps"],
        "records_examined": reference_records,
        "member_class_counts_across_records": member_counts,
        "records_with_unclassified_members": sorted(set(unrecognised)),
        "note_on_unclassified": ("the acquisition record grouped 22 members per archive as "
                                 "'unknown'; the tensor builder classifies every member name "
                                 "exhaustively (classify_member) and refuses to build a galaxy "
                                 "while anything is unrecognised, so the tensorised cohort has "
                                 "no ambiguous members"),
        "intensity_never_mass": {
            "inputs_unit": CC.INTENSITY_UNIT,
            "target_unit": CC.TARGET_CONTRACT.unit,
            "conversion_performed": False,
        },
        "always_running_test": ("tests/test_cohort_contract.py::"
                                "test_model_input_allowlist_excludes_targets runs from the "
                                "committed evidence with no archive or credential"),
    })

    # -------------------------------------------------------- test results
    write(ev / "tensor_dataset_manifest.json", {
        "schema": "galfold.cohort128_loader.dataset/v1",
        "dataset_manifest_source": str(args.tensors / "dataset_manifest.json"),
        "split_membership_sha256": split.membership_sha256,
        "tensor_schema_version": CC.TENSOR_SCHEMA_VERSION,
        "data_contract_version": CC.DATA_CONTRACT_VERSION,
        "view_contract_version": CC.VIEW_CONTRACT_VERSION,
        "target_contract_version": CC.TARGET_CONTRACT_VERSION,
        "preprocessing_version": CC.PREPROCESSING_VERSION,
        "n_galaxies_expected": n_expected,
        "n_galaxies_complete": len(complete),
        "n_view_tensors": images_seen,
        "identity_map": {str(e["galaxy_id"]): {
            "partition": e["partition"],
            "tensor_sha256": e["tensor_sha256"],
            "views": sorted((e["provenance"] or {}).get("inputs_by_view") or {}),
            "target_source": (e["provenance"] or {}).get("target_source"),
            "target_contract": (e["provenance"] or {}).get("target_contract"),
            "archive_sha256": (e["provenance"] or {}).get("archive_sha256"),
            "inputs_by_view": (e["provenance"] or {}).get("inputs_by_view"),
        } for e in per_galaxy},
    })

    # ------------------------------------------------- member inventory (all 294)
    inventory_files = sorted((ev / "members").glob("*.json"))
    inventory = {
        "schema": "galfold.cohort128_loader.members/v1",
        "archives_examined": len(inventory_files),
        "counts_by_category": {},
        "counts_by_instrument": {},
        "n_members_per_archive": {},
        "unrecognised": [],
        "inputs_per_archive": {},
        "reasons": {},
    }
    if inventory_files:
        for path in inventory_files:
            payload = json.loads(path.read_text())
            inventory["n_members_per_archive"][str(payload["galaxy_id"])] = payload["n_members"]
            inventory["inputs_per_archive"][str(payload["galaxy_id"])] = sum(
                1 for m in payload["members"] if m["category"] == "canonical_input")
            for member in payload["members"]:
                category = member["category"]
                inventory["counts_by_category"][category] = (
                    inventory["counts_by_category"].get(category, 0) + 1)
                inventory["reasons"].setdefault(category, member.get("reason"))
                if category == "unrecognised":
                    inventory["unrecognised"].append(member["member"])
                token = next((part for part in Path(member["member"]).name.split("_")[1:]
                              if part.upper() in {"SDSS", "GALEX", "PACS", "SPIRE", "WISE",
                                                  "2MASS", "VISTA", "UKIDSS", "SCUBA2"}), None)
                if token:
                    inventory["counts_by_instrument"][token] = (
                        inventory["counts_by_instrument"].get(token, 0) + 1)
        counts_per_archive = set(inventory["n_members_per_archive"].values())
        inventory["n_members_constant_across_archives"] = len(counts_per_archive) == 1
        inventory["every_archive_has_25_inputs"] = set(
            inventory["inputs_per_archive"].values()) == {25}
        inventory["complete"] = (bool(inventory_files)
                                 and not inventory["unrecognised"]
                                 and inventory["n_members_constant_across_archives"]
                                 and inventory["every_archive_has_25_inputs"])
        inventory["note"] = ("every member of every archive carries an explicit category and "
                             "a reason; the legacy 'unknown' bucket of the forensic parser "
                             "(which only recognised FO/EO) is fully resolved here")
    write(ev / "member_inventory.json", inventory)

    ok = len(complete) == n_expected and not failures
    print(json.dumps({"complete": len(complete), "expected": n_expected,
                      "failures": len(failures), "view_tensors": images_seen}, indent=1))
    if args.require_complete and not ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
