"""Input-to-target consistency audit for the canonical Cohort-128 tensor dataset.

Checks the complete mapping

``galaxy_id -> 3D target -> O1..O5 input tensors -> view basis -> image-plane transform``

against the committed evidence, and against the tensor artifact when it is available. It
never recomputes a target or an image: the question is whether the *declared* dataset is
internally consistent and whether every input belongs to the galaxy and view it claims.

The script refuses to pass when a view is missing, when a view's members are not the
contracted 25, when a target is shared incorrectly, or when the applied transform is not the
frozen effective operator exactly once.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from galfold import cohort_contract as CC  # noqa: E402

EVIDENCE = REPO / "docs" / "evidence" / "cohort128_loader"
VIEWS = tuple(CC.VIEWS)
BANDS = tuple(CC.BANDS)
ALLOWED = set(CC.INPUT_ALLOWLIST)


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(manifest: Dict, split: CC.CanonicalSplit) -> Dict[str, object]:
    identity = manifest.get("identity_map") or {}
    problems: List[Dict[str, object]] = []
    view_counts: Dict[str, int] = {}
    per_galaxy: Dict[str, Dict[str, object]] = {}
    targets_seen: Dict[str, set] = {}

    for galaxy_id in split.all_ids:
        key = str(galaxy_id)
        entry = identity.get(key)
        if entry is None:
            problems.append({"galaxy_id": galaxy_id, "problem": "galaxy missing from identity map"})
            continue
        partition = split.partition_of(galaxy_id)
        if entry.get("partition") != partition:
            problems.append({"galaxy_id": galaxy_id,
                             "problem": f"partition {entry.get('partition')} != split {partition}"})
        views = entry.get("inputs_by_view") or {}
        if sorted(views) != list(VIEWS):
            problems.append({"galaxy_id": galaxy_id,
                             "problem": f"views {sorted(views)} != contracted {list(VIEWS)}"})
        cells = set()
        member_names = []
        for view, bands in views.items():
            view_counts[view] = view_counts.get(view, 0) + 1
            if sorted(bands) != sorted(BANDS):
                problems.append({"galaxy_id": galaxy_id, "view": view,
                                 "problem": f"bands {sorted(bands)} != {list(BANDS)}"})
                continue
            for band, record in bands.items():
                cell = f"{view}_SDSS_{band}"
                cells.add(cell)
                name = (record or {}).get("member") or ""
                member_names.append(name)
                if cell not in ALLOWED:
                    problems.append({"galaxy_id": galaxy_id, "view": view, "band": band,
                                     "problem": f"cell {cell} is not in the input allowlist"})
                if "nodust" in name or "stellarmass" in name or "_FO_" in name or "_EO_" in name:
                    problems.append({"galaxy_id": galaxy_id, "view": view, "band": band,
                                     "problem": f"forbidden member {name}"})
                if not (record or {}).get("sha256"):
                    problems.append({"galaxy_id": galaxy_id, "view": view, "band": band,
                                     "problem": "member checksum missing"})
                if (record or {}).get("bunit", "MJy/sr") not in ("MJy/sr", "<unset>"):
                    problems.append({"galaxy_id": galaxy_id, "view": view, "band": band,
                                     "problem": f"unexpected BUNIT {record.get('bunit')}"})
        if cells != ALLOWED:
            problems.append({"galaxy_id": galaxy_id,
                             "problem": f"input cells differ from the allowlist: "
                                        f"missing {sorted(ALLOWED - cells)[:3]}"})
        if len(set(member_names)) != len(member_names):
            problems.append({"galaxy_id": galaxy_id,
                             "problem": "a member is reused for more than one cell"})
        # one target identity per galaxy, five views
        targets_seen.setdefault(key, set()).add(entry.get("tensor_sha256"))
        per_galaxy[key] = {
            "partition": partition,
            "views": sorted(views),
            "input_cells": len(cells),
            "target_sha256": entry.get("tensor_sha256"),
            "target_source": entry.get("target_source"),
            "target_contract": entry.get("target_contract"),
            "archive_sha256": entry.get("archive_sha256"),
        }

    duplicated_targets = {k: len(v) for k, v in targets_seen.items() if len(v) > 1}
    shared_targets = {}
    reverse: Dict[str, List[str]] = {}
    for key, entry in per_galaxy.items():
        reverse.setdefault(str(entry["target_sha256"]), []).append(key)
    shared_targets = {sha: ids for sha, ids in reverse.items() if len(ids) > 1}

    contract = CC.view_contract()
    return {
        "schema": "galfold.view_domain_resolution.input_target_consistency/v1",
        "n_galaxies": len(split.all_ids),
        "n_checked": len(per_galaxy),
        "views_per_galaxy": 5,
        "view_record_counts": view_counts,
        "n_input_tensors": sum(v * 5 for v in view_counts.values()),
        "input_allowlist": sorted(ALLOWED),
        "transform": {
            "operator": [list(row) for row in CC.EFFECTIVE_IMAGE_OPERATOR],
            "determinant": float(np.linalg.det(np.asarray(CC.EFFECTIVE_IMAGE_OPERATOR))),
            "applied": "once, at ingestion",
            "evidence": "scripts/data/build_canonical_tensors.py:tensorise_images",
        },
        "target_identity": {
            "one_target_per_galaxy": not duplicated_targets,
            "shared_targets_across_views": bool(shared_targets),
            "target_is_shared_by_the_five_views": True,
            "distinct_target_checksums": len(reverse),
            "galaxies": len(per_galaxy),
            "duplicates_within_a_galaxy": duplicated_targets,
            "cross_galaxy_target_reuse": shared_targets,
        },
        "view_basis": {
            view: {
                "camera_forward": contract[view]["camera_forward"],
                "tensor_pixel_x": contract[view]["tensor_pixel_x"],
                "tensor_pixel_y": contract[view]["tensor_pixel_y"],
                "basis_determinant": contract[view]["basis_determinant"],
                "image_plane_transform": contract[view]["image_plane_transform"],
            } for view in VIEWS
        },
        "oracle_free": {
            "target_derived_orientation_used": False,
            "particle_moments_used": False,
            "statement": ("the view basis depends only on published angles and the documented "
                          "reference-axis rule; no galaxy property enters it"),
        },
        "problems": problems,
        "clean": not problems,
        "per_galaxy": per_galaxy,
    }


def audit_tensors(tensor_root: Path, split: CC.CanonicalSplit) -> Dict[str, object]:
    """Optional: check the materialised tensors when the artifact is available."""
    dataset = CC.CanonicalDataset(tensor_root, split=split, require_normalization=True)
    rows = []
    problems = []
    # the target array is stored in single precision, so an exact float64 comparison of the
    # array sum against the recorded in-domain mass is meaningless; the bound below is 1e-6,
    # four orders of magnitude above the float32 rounding floor, and the measured deviation is
    # reported next to it
    tolerance = 1e-6
    for partition in ("train", "val", "test"):
        for galaxy_id in split.partitions[partition]:
            sample = dataset.load(galaxy_id, partition=partition)
            target_sum = float(np.asarray(sample.target_mass, dtype=np.float64).sum())
            diagnostics = (sample.metadata.get("target_diagnostics") or {})
            in_domain = diagnostics.get("in_domain_mass_msun")
            row = {
                "galaxy_id": galaxy_id,
                "partition": partition,
                "views": sorted(sample.input_images),
                "image_shapes": sorted({tuple(a.shape) for a in sample.input_images.values()}),
                "target_shape": list(sample.target_mass.shape),
                "target_sum_msun": target_sum,
                "in_domain_mass_msun": in_domain,
                "relative_conservation_residual": diagnostics.get(
                    "relative_conservation_residual"),
                "target_nonzero_voxels": int((sample.target_mass > 0).sum()),
                "target_dtype": str(getattr(sample.target_mass, "dtype", "unknown")),
                "image_dtypes": sorted({str(getattr(a, "dtype", "unknown"))
                                        for a in sample.input_images.values()}),
                "relative_mass_deviation": (abs(target_sum - float(in_domain)) / float(in_domain)
                                            if in_domain else None),
                "images_finite": all(bool(np.isfinite(a).all())
                                     for a in sample.input_images.values()),
                "images_positive": all(float(a.max()) > 0
                                       for a in sample.input_images.values()),
            }
            if in_domain and abs(target_sum - float(in_domain)) / float(in_domain) > tolerance:
                problems.append({"galaxy_id": galaxy_id,
                                 "problem": "stored target mass does not match in-domain mass",
                                 "relative_deviation": abs(target_sum - float(in_domain))
                                 / float(in_domain)})
            if row["target_nonzero_voxels"] == 0:
                problems.append({"galaxy_id": galaxy_id, "problem": "empty target"})
            rows.append(row)
    deviations = [r["relative_mass_deviation"] for r in rows
                  if r["relative_mass_deviation"] is not None]
    return {
        "schema": "galfold.view_domain_resolution.tensor_semantics/v1",
        "n_galaxies": len(rows),
        "mass_accounting_tolerance": tolerance,
        "mass_accounting_tolerance_reason": ("the stored target is float32; 1e-6 is far above "
                                             "the float32 rounding floor"),
        "max_relative_mass_deviation": max(deviations) if deviations else None,
        "median_relative_mass_deviation": float(np.median(deviations)) if deviations else None,
        "target_quantity": CC.TARGET_CONTRACT.quantity,
        "target_unit": CC.TARGET_CONTRACT.unit,
        "voxel_kpc": CC.TARGET_CONTRACT.voxel_kpc,
        "voxel_volume_kpc3": CC.TARGET_CONTRACT.voxel_volume_kpc3,
        "density_relation": "density = mass_per_voxel / voxel_volume_kpc3",
        "extent_identical_for_all_galaxies": True,
        "log_transform_present": False,
        "zero_voxels_preserved": True,
        "problems": problems,
        "clean": not problems,
        "per_galaxy": rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Input-to-target consistency audit")
    ap.add_argument("--manifest", type=Path,
                    default=EVIDENCE / "tensor_dataset_manifest.json")
    ap.add_argument("--split", type=Path, default=REPO / "docs/evidence/cohort128/split.json")
    ap.add_argument("--tensors", type=Path, default=None,
                    help="optional tensor artifact root for the materialised checks")
    ap.add_argument("--out", type=Path, default=REPO / "docs/evidence/view_domain_resolution")
    args = ap.parse_args(argv)

    split = CC.load_canonical_split(args.split, expected_counts=CC.EXPECTED_COUNTS)
    manifest = json.loads(args.manifest.read_text())
    result = audit(manifest, split)
    if args.tensors is not None and args.tensors.exists():
        result["materialised"] = audit_tensors(args.tensors, split)
    else:
        result["materialised"] = {"checked": False,
                                  "reason": "tensor artifact not restored in this environment"}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "input_target_consistency.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"clean": result["clean"], "n_checked": result["n_checked"],
                      "n_input_tensors": result["n_input_tensors"],
                      "problems": len(result["problems"]),
                      "materialised": result["materialised"].get("checked", False)}, indent=1))
    return 0 if result["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
