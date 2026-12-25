"""Merge shard results: choose ONE global hypothesis on calibration, score it on validation."""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Dict, List
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from galfold import camera_contract as cc

OUT = _REPO / "docs/evidence/r2_camera_audit"

def load_parts() -> Dict[int, Dict]:
    galaxies: Dict[int, Dict] = {}
    for path in sorted((OUT / "parts").glob("shard_*.json")):
        for record in json.loads(path.read_text())["galaxies"]:
            galaxies[int(record["subhalo_id"])] = record
    return galaxies

def hypothesis_scores(galaxies: Dict[int, Dict], ids: List[int]) -> Dict[str, float]:
    pooled: Dict[str, List[float]] = {}
    for sid in ids:
        record = galaxies.get(sid)
        if not record:
            continue
        for view, grid in record["scores"].items():
            for key, value in grid.items():
                pooled.setdefault(key, []).append(float(value))
    return {key: float(np.mean(values)) for key, values in pooled.items()}

def main() -> int:
    split = json.loads((_REPO / "docs/evidence/r2_camera_audit_split.json").read_text())
    galaxies = load_parts()
    calibration_ids = [int(x) for x in split["calibration_ids"]]
    validation_ids = [int(x) for x in split["validation_ids"]]
    if not galaxies:
        raise SystemExit("no shard parts found")

    cal = hypothesis_scores(galaxies, calibration_ids)
    val = hypothesis_scores(galaxies, validation_ids)
    best_key = max(cal, key=cal.get)
    ranked = sorted(cal.items(), key=lambda item: -item[1])
    null_mean = float(np.mean(list(cal.values())))
    best_score, second_score = ranked[0][1], ranked[1][1]
    frozen_val = val.get(best_key, float("nan"))

    # a hypothesis is only credible if it wins on calibration AND transfers to validation
    transfer_gap = float(cal[best_key] - frozen_val) if np.isfinite(frozen_val) else None
    separation = float(best_score - null_mean)

    # O4/O5 antipodal control: the control pair must resemble each other more than
    # an arbitrary pair of views does.
    control = {}
    for sid in calibration_ids + validation_ids:
        record = galaxies.get(sid)
        if not record:
            continue
        control[str(sid)] = record.get("control", {})
    antipodal_consistent = [row.get("o4_o5_resembles_more") for row in control.values() if row.get("o4_o5_resembles_more") is not None]

    centering = []
    for sid, record in galaxies.items():
        for view, bands in record.get("metrics", {}).items():
            entry = bands.get("SDSS_r", {}).get("dust")
            if not entry:
                continue
            shape = record["download"]["shape_sample"][0]
            centering.append({
                "subhalo_id": int(sid), "view": view,
                "offset_px": float(np.hypot(entry["centroid_x"] - (shape - 1) / 2, entry["centroid_y"] - (shape - 1) / 2)),
                "offset_kpc": float(np.hypot(entry["centroid_x"] - (shape - 1) / 2, entry["centroid_y"] - (shape - 1) / 2) * cc.PIXEL_SCALE_PC / 1000),
            })
    offsets = [row["offset_px"] for row in centering]

    # A roll/parity that the data supports would show a single clear winner. Report
    # the margin explicitly instead of asserting identification.
    resolved_roll = bool(separation > 0.05 and (best_score - second_score) > 0.02 and (transfer_gap is not None and abs(transfer_gap) < 0.05))
    score_payload = {
        "schema": "galfold.r2_camera_audit_results/v1",
        "n_calibration": len([i for i in calibration_ids if i in galaxies]),
        "n_validation": len([i for i in validation_ids if i in galaxies]),
        "hypothesis_grid": {"roll_steps_deg": 360.0 / 72, "axis_orders": ["row_z_col_y", "row_y_col_z"],
            "roll_sampling_note": "5 degree global grid; roll is not documented as discrete, so no orientation list was assumed", "n_hypotheses": len(cal)},
        "calibration_best": {"key": best_key, "score": best_score, "second_best": second_score, "null_mean": null_mean, "separation": separation},
        "validation_frozen": {"key": best_key, "score": frozen_val, "transfer_gap": transfer_gap},
        "top_five_calibration": [{"key": k, "score": v} for k, v in ranked[:5]],
        "roll_parity_resolved": resolved_roll,
        "antipodal_control": {"n_galaxies": len(antipodal_consistent), "consistent": int(sum(1 for x in antipodal_consistent if x)) if antipodal_consistent else None},
        "centering": {"n_measurements": len(offsets), "median_offset_px": float(np.median(offsets)) if offsets else None,
                      "median_offset_kpc": float(np.median([r["offset_kpc"] for r in centering])) if centering else None,
                      "max_offset_kpc": float(np.max([r["offset_kpc"] for r in centering])) if centering else None},
        "downloads": [{"subhalo_id": sid, "bytes": r["download"]["bytes"], "sha256": r["download"]["sha256"],
                       "members_total": r["download"]["n_members_total"], "members_selected": r["download"]["n_members_selected"],
                       "views_found": r["download"]["views_found"], "bunits": r["download"]["bunits"],
                       "shape": r["download"]["shape_sample"]} for sid, r in galaxies.items()],
    }
    (OUT / "results.json").write_text(json.dumps(score_payload, indent=2))

    # Contract update: what the empirical pass actually established.
    established = {
        "optical_views_present_on_disk": True,
        "bunit_mjy_per_sr": all("mJy/sr" in " ".join(map(str, r["download"]["bunits"])).lower()
                                or "mjy/sr" in " ".join(map(str, r["download"]["bunits"])).lower() for r in galaxies.values()),
        "all_five_views_plus_fo_eo": all({"O1","O2","O3","O4","O5"} <= set(r["download"]["views_found"]) for r in galaxies.values()),
        "roll_parity_identified": resolved_roll,
        "best_hypothesis": best_key,
        "validation_transfer_gap": transfer_gap,
        "antipodal_control_consistent": score_payload["antipodal_control"]["consistent"],
    }
    verdict = "PARTIAL"
    if resolved_roll and established["antipodal_control_consistent"] and transfer_gap is not None and abs(transfer_gap) < 0.05:
        verdict = "PARTIAL"  # LOS sign still unresolved: an integrated mass map cannot settle it
    if not galaxies:
        verdict = "BLOCKED"
    (OUT / "summary.json").write_text(json.dumps({"verdict": verdict, "established": established,
                                                 "geometry_verified": False,
                                                 "reason": "LOS sign remains unresolvable from integrated mass structure; keep geometry_verified false"}, indent=2))
    print(json.dumps({"verdict": verdict, "best": best_key, "cal": best_score, "val": frozen_val,
                      "separation": separation, "antipodal": established["antipodal_control_consistent"]}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
