"""Freeze the camera-audit calibration/validation split before any alignment result is seen.

Protocol requirement: the split must exist as an artifact *before* images are compared,
so a convention cannot be chosen by looking at the galaxies it will later be judged on.
Deterministic: fixed seed, sorted ids, no dependence on any measurement.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
SEED = "galfold-r2-camera-audit-2026"
N_CALIBRATION = 6
N_VALIDATION = 4


def rank(subhalo_id: int, salt: str) -> str:
    return hashlib.sha256(f"{SEED}:{salt}:{subhalo_id}".encode()).hexdigest()


def main() -> int:
    cohort = json.loads((_REPO / "docs/evidence/gcbpu_cohort_cache.json").read_text())
    galaxies = sorted(cohort["galaxies"], key=lambda g: int(g["subhalo_id"]))
    masses = [float(g["total_mass_code"]) for g in galaxies]
    order = sorted(range(len(galaxies)), key=lambda i: masses[i])
    # Stratify by mass tercile so calibration spans the range rather than the extremes.
    tercile = {galaxies[i]["subhalo_id"]: min(2, (position * 3) // len(order)) for position, i in enumerate(order)}
    # Round-robin across the terciles so calibration and validation each span the
    # mass range instead of collapsing into the lowest-mass bin.
    buckets = {t: sorted([g for g in galaxies if tercile[int(g["subhalo_id"])] == t],
                         key=lambda g: rank(int(g["subhalo_id"]), "order")) for t in (0, 1, 2)}
    calibration: list[int] = []
    validation: list[int] = []
    for pick in range(2):                      # two per tercile -> 6 calibration
        for t in (0, 1, 2):
            if len(buckets[t]) > pick:
                calibration.append(int(buckets[t][pick]["subhalo_id"]))
    for pick in (2, 3):                        # next rounds -> 4 validation
        for t in (0, 1, 2):
            if len(validation) < N_VALIDATION and len(buckets[t]) > pick:
                validation.append(int(buckets[t][pick]["subhalo_id"]))
    calibration, validation = calibration[:N_CALIBRATION], validation[:N_VALIDATION]
    assert not set(calibration) & set(validation)
    payload = {
        "schema": "galfold.r2_camera_audit_split/v1",
        "seed": SEED,
        "purpose": "camera convention is fitted on calibration only and must transfer to validation",
        "n_cohort": len(galaxies),
        "calibration_ids": calibration,
        "validation_ids": validation,
        "held_out_unused": [int(g["subhalo_id"]) for g in galaxies
                            if int(g["subhalo_id"]) not in calibration + validation],
        "rules": [
            "camera parameters are fitted on calibration galaxies only",
            "validation galaxies are scored with the frozen convention, never re-fitted",
            "the split was written before any optical image was inspected",
        ],
        "mass_tercile_by_id": {str(g["subhalo_id"]): tercile[int(g["subhalo_id"])] for g in galaxies},
        "existing_cache_views": "FO, EO only (images_shape [2, 6, 32, 32]); O1-O4 must be acquired",
    }
    out = _REPO / "docs/evidence/r2_camera_audit_split.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("calibration:", calibration)
    print("validation:", validation)
    print("terciles:", {sid: tercile[sid] for sid in calibration + validation})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
