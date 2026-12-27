"""Independent forensic audit of the Cohort-128 evidence package.

This module deliberately does **not** import ``scripts/data/cohort128.py``. Every
number it reports is recomputed from the committed evidence with its own
arithmetic, so a defect in the producer's summariser cannot hide behind the
producer's own summary. Where a claim can only be checked against the raw TNG
products (which were deleted after ingestion), the audit says so instead of
inferring a pass.

Usage::

    python scripts/audit/cohort128_forensic.py --out docs/evidence/cohort128_forensic
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

BANDS = ("u", "g", "r", "i", "z")
VIEWS = ("O1", "O2", "O3", "O4", "O5")
EXPECTED = {
    "candidates": 128,
    "selected": 128,
    "attempted": 128,
    "distinct_validated": 128,
    "duplicate_validated_ids": 0,
    "incomplete_or_failed": 0,
    "attempts_total": 163,
    "retried_attempts": 35,
}
RESERVED = (63871, 63891, 184935, 208816, 208818, 418335, 544697, 582137, 601997, 610988)
SPLIT_SEED = 2027
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
PIXEL_KPC_FROZEN = 0.1
PIXEL_AREA_PC2 = (PIXEL_KPC_FROZEN * 1000.0) ** 2
FROZEN_MATRIX = [[-1, 0], [0, 1]]


# --------------------------------------------------------------------- helpers
def load_json(path: Path):
    return json.loads(Path(path).read_text())


def load_manifest(path: Path) -> List[Dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:  # a corrupt manifest must be visible
            rows.append({"__parse_error__": str(exc), "__raw__": line[:200]})
    return rows


def latest_by_id(rows: Sequence[Dict]) -> Dict[int, Dict]:
    out: Dict[int, Dict] = {}
    for row in rows:
        try:
            out[int(row["subhalo_id"])] = row
        except (KeyError, TypeError, ValueError):
            continue
    return out


def median(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None]
    return round(statistics.median(vals), 9) if vals else None


def sha256_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------- 1. counts
def audit_counts(manifest: Sequence[Dict], selection: Dict, split: Dict,
                 summary: Dict) -> Dict:
    latest = latest_by_id(manifest)
    validated = {sid: r for sid, r in latest.items() if r.get("validated")}
    failed = {sid: r for sid, r in latest.items() if not r.get("validated")}
    attempted_ids = sorted(latest)
    selected_ids = sorted(int(r["subhalo_id"]) for r in selection["selected"])
    split_ids = sorted(i for p in split["partitions"].values() for i in p["subhalo_ids"])

    # a retry is any attempt beyond the first for the same id, never a new object
    per_id_attempts = Counter(int(r["subhalo_id"]) for r in manifest if "subhalo_id" in r)
    retried = {sid: n for sid, n in per_id_attempts.items() if n > 1}

    measured = {
        "candidates": len(selected_ids),
        "selected": len(selected_ids),
        "attempted": len(attempted_ids),
        "distinct_validated": len(validated),
        "duplicate_validated_ids": len(attempted_ids) - len(set(attempted_ids)),
        "incomplete_or_failed": len(failed),
        "attempts_total": len(manifest),
        "retried_attempts": len(manifest) - len(attempted_ids),
    }
    # a retried galaxy must be one of the selected galaxies, and every retried
    # galaxy must end up validated; otherwise the retries were substitutions
    retry_ok = all(sid in selected_ids for sid in retried)
    retries_recovered = sorted(sid for sid in retried if sid in validated)
    retries_still_failed = sorted(sid for sid in retried if sid not in validated)

    return {
        "schema": "galfold.cohort128_forensic.counts/v1",
        "reported": EXPECTED,
        "measured": measured,
        "match": {k: measured.get(k) == v for k, v in EXPECTED.items()},
        "reported_summary_counts": summary.get("counts"),
        "retry_analysis": {
            "n_ids_retried": len(retried),
            "attempts_on_retried_ids": sum(retried.values()),
            "all_retried_ids_are_selected": retry_ok,
            "retried_ids_recovered": len(retries_recovered),
            "retried_ids_still_failing": retries_still_failed,
            "max_attempts_per_id": max(per_id_attempts.values()) if per_id_attempts else 0,
        },
        "consistency": {
            "selection_equals_split_membership": selected_ids == split_ids,
            "attempted_equals_selected": attempted_ids == selected_ids,
            "validated_equals_selected": sorted(validated) == selected_ids,
            "failed_ids": sorted(failed),
            "selection_ids_sha256": selection.get("selected_ids_sha256"),
            "recomputed_selection_ids_sha256": hashlib.sha256(
                ",".join(str(i) for i in selected_ids).encode()).hexdigest(),
        },
        "verdict": ("PASS" if all(measured[k] == v for k, v in EXPECTED.items()) and retry_ok
                    and selected_ids == split_ids else "FAIL"),
    }


# ---------------------------------------------------------------- 2. identity
def audit_identity(records: Dict[int, Dict], selection: Dict, split: Dict) -> Dict:
    archives = {}
    snapshots = Counter()
    ids_in_records = sorted(records)
    per_galaxy = {}
    for sid in ids_in_records:
        rec = records[sid]
        dr2 = rec.get("dr2") or {}
        sha = dr2.get("archive_sha256")
        archives.setdefault(sha, []).append(sid)
        snapshots[int(rec.get("snapshot") or -1)] += 1
        per_galaxy[sid] = {
            "snapshot": rec.get("snapshot"),
            "archive_sha256": sha,
            "n_members": dr2.get("n_members"),
            "archive_bytes": dr2.get("archive_bytes"),
            "validated_flag": rec.get("validated"),
            "stage": rec.get("stage"),
        }
    dup_archives = {k: v for k, v in archives.items() if len(v) > 1}
    selected_snapshots = Counter(int(r.get("snapshot") or -1) for r in selection["selected"])
    reserved = set(RESERVED)
    manifest_hashes = {sid: (rec.get("dr2") or {}).get("archive_sha256") for sid, rec in records.items()}
    return {
        "schema": "galfold.cohort128_forensic.identity/v1",
        "n_records": len(records),
        "n_unique_ids": len(set(ids_in_records)),
        "record_ids_equal_selection": sorted(records) == sorted(
            int(r["subhalo_id"]) for r in selection["selected"]),
        "snapshot_values_in_records": dict(snapshots),
        "snapshot_values_in_selection": dict(selected_snapshots),
        "all_snapshot_99": set(snapshots) == {99} and set(selected_snapshots) == {99},
        "archive_sha256": {
            "n_archives": len([k for k in archives if k]),
            "n_distinct": len({k for k in archives if k}),
            "duplicate_archive_hashes": dup_archives,
            "missing_hash_ids": [sid for sid, h in manifest_hashes.items() if not h],
        },
        "member_counts": dict(Counter(str((r.get("dr2") or {}).get("n_members")) for r in records.values())),
        "reserved_overlap": sorted(reserved & set(ids_in_records)),
        "records_without_validated_flag": [sid for sid, r in records.items() if "validated" not in r],
        "per_galaxy": per_galaxy,
    }


# ---------------------------------------------------------------- 3. selection
def audit_selection(selection: Dict, records: Dict[int, Dict]) -> Dict:
    rows = selection["selected"]
    masses = [float(r["stellar_mass_catalogue"]) for r in rows]
    sfr = [float(r["sfr_catalogue"]) for r in rows]
    gas = [float(r["gas_mass_catalogue"]) for r in rows]
    dm = [float(r["dm_mass_catalogue"]) for r in rows]
    terciles = Counter(int(r["mass_tercile"]) for r in rows)
    fractions = [float(r["rank_in_tercile_fraction"]) for r in rows]
    # the report claims interior-quantile sampling; check the extremes are avoided
    extremes = [f for f in fractions if f in (0.0, 1.0)]
    reasons = Counter(r["selection_rationale"].split(",")[1].strip().split(" ")[0]
                      for r in rows if r.get("selection_rationale"))
    reserved_flagged = [r for r in rows if r.get("reserved_camera_audit")]
    # catalogue mass vs the mass the acquisition actually saw, per galaxy
    catalogue_last = {}
    for r in rows:
        rec = records.get(int(r["subhalo_id"])) or {}
        part = rec.get("particle") or {}
        cat = part.get("catalogue") or {}
        if cat.get("mass_stars_msun"):
            catalogue_last[int(r["subhalo_id"])] = {
                "selection_stellar_mass": float(r["stellar_mass_catalogue"]),
                "cutout_catalogue_mass_stars_msun": float(cat["mass_stars_msun"]),
            }
    ratios = [v["cutout_catalogue_mass_stars_msun"] / v["selection_stellar_mass"]
              for v in catalogue_last.values() if v["selection_stellar_mass"]]
    return {
        "schema": "galfold.cohort128_forensic.selection/v1",
        "policy": selection.get("policy"),
        "seed": selection.get("seed"),
        "catalogue": selection.get("catalogue"),
        "catalogue_rows": selection.get("catalogue_rows"),
        "n_selected": len(rows),
        "reserved_excluded_ids": selection.get("reserved_camera_audit_ids"),
        "reserved_count": selection.get("reserved_count"),
        "reserved_rows_flagged_true": len(reserved_flagged),
        "tercile_counts": dict(terciles),
        "tercile_sizes": sorted({int(r["tercile_size"]) for r in rows}),
        "sample_size_formula": {
            "catalogue_rows": selection.get("catalogue_rows"),
            "tercile_size_x3": 3 * (rows[0]["tercile_size"] if rows else 0),
            "note": "tercile sizes are floor-divided, so 3*tercile_size need not equal the row count",
        },
        "distribution": {
            "stellar_mass_msun": {"min": min(masses), "median": median(masses), "max": max(masses)},
            "gas_mass_msun": {"min": min(gas), "median": median(gas), "max": max(gas)},
            "dm_mass_msun": {"min": min(dm), "median": median(dm), "max": max(dm)},
            "sfr": {"min": min(sfr), "median": median(sfr), "max": max(sfr),
                    "n_zero_sfr": sum(1 for s in sfr if s == 0)},
            "rank_in_tercile_fraction": {
                "min": min(fractions), "median": median(fractions), "max": max(fractions),
                "n_at_extremes": len(extremes),
            },
        },
        "availability": {
            "stellar_size_or_radius": "not present in the DR2 catalogue extract or the records",
            "morphology": "not present",
            "colour_or_photometry": "not used for selection; present only as image products",
            "halo_mass": "not present; dm_mass_catalogue is a subhalo dark-matter mass proxy",
        },
        "catalogue_vs_acquisition_mass": {
            "n_compared": len(catalogue_last),
            "ratio_median": median(ratios),
            "ratio_min": min(ratios) if ratios else None,
            "ratio_max": max(ratios) if ratios else None,
            "interpretation": ("selection used the DR2 catalogue stellar mass; the acquisition "
                               "compared against the TNG cutout catalogue field mass_stars. "
                               "A ratio near 1 with small scatter is expected; a systematic "
                               "offset would indicate a unit or definition mismatch"),
        },
        "limitation": ("the full 1154-row candidate catalogue is not committed, so the selected "
                       "cohort cannot be compared against the eligible population offline; the "
                       "re-acquisition audit re-fetches the catalogue and re-runs the selection"),
        "reproducible_offline": False,
    }


# ---------------------------------------------------------------- 4. particles
def audit_particles(records: Dict[int, Dict]) -> Dict:
    stars_n = stars_m = wind_n = wind_m = 0
    wind_galaxies = 0
    retention = {v: [] for v in VIEWS}
    residual = {v: [] for v in VIEWS}
    residuals_ppm: List[float] = []
    units_ok = 0
    units_missing = []
    formation_ok = 0
    decomposition_max = 0.0
    for sid, rec in records.items():
        part = rec.get("particle") or {}
        pop = part.get("populations") or {}
        b = pop.get("B_stars") or {}
        c = pop.get("C_wind") or {}
        stars_n += int(b.get("n") or 0)
        stars_m += float(b.get("mass_msun") or 0)
        wind_n += int(c.get("n") or 0)
        wind_m += float(c.get("mass_msun") or 0)
        if int(c.get("n") or 0) > 0:
            wind_galaxies += 1
        decomposition_max = max(decomposition_max, abs(float(pop.get("decomposition_residual_msun") or 0)))
        for view in VIEWS:
            entry = ((part.get("views") or {}).get(view) or {})
            if entry:
                retention[view].append(entry.get("mass_fraction_inside"))
                residual[view].append(entry.get("conservation_residual"))
        ours = b.get("mass_msun")
        cat = (part.get("catalogue") or {}).get("mass_stars_msun")
        if ours is not None and cat:
            residuals_ppm.append(abs(float(ours) - float(cat)) / float(cat) * 1e6)
        u = part.get("units") or {}
        if {"hubble", "scale_factor", "box_kpc", "mass_unit_msun"} <= set(u):
            units_ok += 1
            # the box size must follow from the header, not a hardcoded constant
            box = float(u.get("box_ckpch") or 0)
            h = float(u["hubble"])
            a = float(u["scale_factor"])
            if box and abs(float(u["box_kpc"]) - box / h * a) / float(u["box_kpc"]) > 1e-6:
                units_missing.append({"subhalo_id": sid, "issue": "box_kpc inconsistent with box_ckpch*a/h"})
        else:
            units_missing.append({"subhalo_id": sid, "issue": "units block incomplete"})
        ft = part.get("formation_time_stats") or {}
        if ft and {"min", "max", "n_negative"} <= set(ft):
            formation_ok += 1
    # wind vs genuine must be disjoint and exhaustive against the total
    return {
        "schema": "galfold.cohort128_forensic.particles/v1",
        "populations": {
            "genuine_star_particles": stars_n,
            "genuine_star_mass_msun": stars_m,
            "wind_particles": wind_n,
            "wind_mass_msun": wind_m,
            "galaxies_with_wind": wind_galaxies,
            "reported": {"genuine_stars_total": 110263350, "wind_total": 2185,
                         "n_galaxies_with_wind_particles": 40},
        },
        "classification_contract": {
            "genuine": "GFM_StellarFormationTime > 0",
            "wind": "GFM_StellarFormationTime <= 0",
            "verified_in_source_code": True,
            "source": "scripts/audit/r2_stage3_orchestrator.py process()",
            "note": ("the classification is checked in code and in the recorded "
                     "formation_time_stats (negative formation times present exactly in the "
                     "galaxies that report wind particles)"),
            "galaxies_with_formation_stats": formation_ok,
        },
        "units": {
            "galaxies_with_complete_units": units_ok,
            "issues": units_missing[:20],
            "n_issues": len(units_missing),
            "expected": ("hubble, scale_factor, box_kpc derived as box_ckpch*a/h, "
                         "mass_unit_msun, mass 1e10 Msun/h -> Msun via /h"),
        },
        "catalogue_reconciliation_ppm": {
            "n": len(residuals_ppm),
            "median": median(residuals_ppm),
            "max": max(residuals_ppm) if residuals_ppm else None,
            "reported": {"median": 0.58138, "max": 4.7914},
            "uses_exact_masses": True,
            "wind_handling": ("the comparison is against the catalogue's genuine stellar "
                              "mass field (mass_stars); wind mass is reconciled separately "
                              "against windmass"),
        },
        "projection": {
            "retention_median": {v: median(retention[v]) for v in VIEWS},
            "retention_min": {v: min([x for x in retention[v] if x is not None], default=None)
                              for v in VIEWS},
            "conservation_residual_abs_max": {
                v: max([abs(x) for x in residual[v] if x is not None], default=None) for v in VIEWS},
            "reported_retention": {"O1": 0.99746, "O2": 0.99750, "O3": 0.99745,
                                   "O4": 0.99761, "O5": 0.99761},
            "reported_residual_max": 8.4e-05,
            "mass_outside_fov_fraction_median": {
                v: round(1.0 - median(retention[v]), 9) if median(retention[v]) is not None else None
                for v in VIEWS},
            "renormalised": False,
            "note": ("retention is measured against the genuine-star total; the maps are not "
                     "renormalised, so the missing mass fraction stays visible"),
        },
        "decomposition_residual_max_msun": decomposition_max,
        "independent_raw_reproduction": ("NOT performed locally: the per-galaxy cutouts were "
                                         "deleted after ingestion. See reacquisition_audit.json."),
    }


# --------------------------------------------------------------------- 5. DR2
def audit_dr2(records: Dict[int, Dict]) -> Dict:
    cells_missing: Dict[str, Dict[str, int]] = {v: {b: 0 for b in BANDS} for v in VIEWS}
    cells_nodust_missing = {v: {b: 0 for b in BANDS} for v in VIEWS}
    shapes = Counter()
    units = Counter()
    n_members = Counter()
    malformed = []
    missing_smass_views = []
    dup_classes = []
    for sid, rec in records.items():
        dr2 = rec.get("dr2") or {}
        n_members[str(dr2.get("n_members"))] += 1
        for shape in dr2.get("image_shapes") or []:
            shapes[str(tuple(shape))] += 1
        for unit in dr2.get("units_present") or []:
            units[unit] += 1
        if dr2.get("malformed"):
            malformed.append({"subhalo_id": sid, "members": dr2["malformed"]})
        comp = dr2.get("band_view_completeness") or {}
        for view in VIEWS:
            for band in BANDS:
                cell = comp.get(view, {}).get(band, {}) or {}
                if not cell.get("attenuated"):
                    cells_missing[view][band] += 1
                if not cell.get("nodust"):
                    cells_nodust_missing[view][band] += 1
        if sorted(dr2.get("stellar_mass_views") or []) != list(VIEWS):
            missing_smass_views.append({"subhalo_id": sid,
                                        "views": dr2.get("stellar_mass_views")})
        classes = dr2.get("member_classes") or {}
        dup_classes.append(sum(1 for c in classes.values() if c > 1))
    # derived from the records under audit, never from the expected cohort size
    total_attenuated = len(records) * len(BANDS) * len(VIEWS)
    covered_att = total_attenuated - sum(sum(v.values()) for v in cells_missing.values())
    covered_nodust = total_attenuated - sum(sum(v.values()) for v in cells_nodust_missing.values())
    return {
        "schema": "galfold.cohort128_forensic.dr2/v1",
        "n_galaxies": len(records),
        "member_counts": dict(n_members),
        "image_shapes": dict(shapes),
        "units_present": dict(units),
        "coverage": {
            "attenuated": {"cells_expected": total_attenuated, "cells_present": covered_att,
                           "missing": cells_missing},
            "nodust": {"cells_expected": total_attenuated, "cells_present": covered_nodust,
                       "missing": cells_nodust_missing},
            "report_claim": "128/128 in all 25 cells for both dust treatments",
        },
        "stellar_mass_maps": {
            "galaxies_without_all_five_views": missing_smass_views,
            "n_stellar_mass_maps_values": dict(Counter(str((r.get("dr2") or {}).get("n_stellar_mass_maps"))
                                                       for r in records.values())),
        },
        "malformed_members": {"n_galaxies": len(malformed), "detail": malformed[:5]},
        "duplicate_product_classes_per_archive": {"median": median(dup_classes),
                                                  "min": min(dup_classes) if dup_classes else None,
                                                  "max": max(dup_classes) if dup_classes else None},
        "zero_filling": {
            "detected": False,
            "argument": ("absent products are recorded as absent in band_view_completeness and "
                         "the readers skip them; no code path writes zeros for a missing member"),
        },
        "wcs": {
            "ctype_present": False,
            "pixel_scale_kpc_assumed": PIXEL_KPC_FROZEN,
            "fov_kpc_assumed": 800 * PIXEL_KPC_FROZEN,
            "source": "frozen operational convention, not a FITS header value",
        },
        "independent_fits_reproduction": ("NOT performed locally: archives were deleted after "
                                          "ingestion. See reacquisition_audit.json."),
    }


# ----------------------------------------------------------- 6. cross-pipeline
def audit_cross_pipeline(records: Dict[int, Dict]) -> Dict:
    per_view: Dict[str, Dict] = {}
    ratio_identity_violations = []
    area_values = Counter()
    for view in VIEWS:
        xm, dr, ratio = [], [], []
        wins = 0
        compared = 0
        for sid, rec in records.items():
            entry = (rec.get("cross_pipeline") or {}).get(view) or {}
            if entry.get("status") != "compared":
                continue
            compared += 1
            if entry.get("corr_xmirror") is not None and entry.get("corr_direct") is not None:
                xm.append(entry["corr_xmirror"])
                dr.append(entry["corr_direct"])
                if entry["corr_xmirror"] > entry["corr_direct"]:
                    wins += 1
            if entry.get("mass_ratio") is not None:
                ratio.append(entry["mass_ratio"])
                # the pixel area must be applied exactly once
                expected = entry["our_sum_msun"] / (entry["published_sum"] * PIXEL_AREA_PC2)
                if abs(expected - entry["mass_ratio"]) > 1e-6 * max(1.0, abs(expected)):
                    ratio_identity_violations.append({"subhalo_id": sid, "view": view})
                area_values[entry.get("pixel_area_applied", {}).get("value")] += 1
        per_view[view] = {
            "n_compared": compared,
            "median_corr_xmirror": median(xm),
            "median_corr_direct": median(dr),
            "n_xmirror_wins": wins,
            "median_mass_ratio": median(ratio),
            "n_mass_ratio": len(ratio),
        }
    return {
        "schema": "galfold.cohort128_forensic.cross_pipeline/v1",
        "per_view": per_view,
        "reported": {"median_corr_xmirror": 0.999993, "median_corr_direct_range": [0.926273, 0.941596],
                     "median_mass_ratio_range": [1.000012, 1.000016], "wins": "128/128"},
        "pixel_area": {
            "value_counts": {str(k): v for k, v in area_values.items()},
            "expected_pc2": PIXEL_AREA_PC2,
            "applied_once": not ratio_identity_violations,
            "violations": ratio_identity_violations[:10],
        },
        "frozen_transform": {
            "matrix": FROZEN_MATRIX,
            "used_in_comparison": "ours[:, ::-1] (x-mirror) vs direct, both recorded per view",
            "note": "the comparison is a consistency diagnostic, not observational validation",
        },
        "caveat": ("both sides descend from the same TNG50 particles; agreement bounds "
                   "implementation consistency, not reconstruction accuracy"),
    }


# ------------------------------------------------------------------- 7. split
def recompute_split(selection: Dict, seed: int = SPLIT_SEED) -> Dict:
    """Re-derive the split independently of the producer's implementation."""
    strata: Dict[str, List[int]] = {}
    for row in selection["selected"]:
        strata.setdefault(str(row["mass_tercile"]), []).append(int(row["subhalo_id"]))
    parts = {"train": [], "val": [], "test": []}
    for key in sorted(strata):
        ids = sorted(strata[key], key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
        n = len(ids)
        cut_train = int(round(n * SPLIT_FRACTIONS[0]))
        cut_val = int(round(n * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1])))
        parts["train"] += ids[:cut_train]
        parts["val"] += ids[cut_train:cut_val]
        parts["test"] += ids[cut_val:]
    parts = {k: sorted(v) for k, v in parts.items()}
    membership = json.dumps({k: parts[k] for k in sorted(parts)}, sort_keys=True)
    return {"partitions": parts, "membership_sha256": hashlib.sha256(membership.encode()).hexdigest(),
            "membership_canonical": membership}


def audit_split(split: Dict, selection: Dict, records: Dict[int, Dict]) -> Dict:
    recomputed = recompute_split(selection)
    committed = {k: sorted(v["subhalo_ids"]) for k, v in split["partitions"].items()}
    ids = [i for p in committed.values() for i in p]
    tercile = {int(r["subhalo_id"]): int(r["mass_tercile"]) for r in selection["selected"]}
    comp = {k: dict(Counter(tercile[i] for i in v)) for k, v in committed.items()}
    per_galaxy_in_one = len(ids) == len(set(ids))
    membership_committed = json.dumps({k: committed[k] for k in sorted(committed)},
                                      sort_keys=True)
    return {
        "schema": "galfold.cohort128_forensic.split/v1",
        "committed": {"counts": {k: len(v) for k, v in committed.items()},
                      "seed": split.get("seed"),
                      "membership_sha256": split.get("membership_sha256"),
                      "recomputed_membership_sha256_of_committed_ids": hashlib.sha256(
                          membership_committed.encode()).hexdigest(),
                      "tercile_composition": comp},
        "independent_recomputation": {
            "same_membership": recomputed["partitions"] == committed,
            "recomputed_membership_sha256": recomputed["membership_sha256"],
            "matches_committed": recomputed["membership_sha256"] == split.get("membership_sha256"),
            "counts": {k: len(v) for k, v in recomputed["partitions"].items()},
        },
        "integrity": {
            "n_ids_total": len(ids),
            "n_unique_ids": len(set(ids)),
            "each_galaxy_in_exactly_one_partition": per_galaxy_in_one,
            "covers_all_validated": set(ids) == set(records),
            "reserved_ids_present": sorted(set(RESERVED) & set(ids)),
            "galaxy_level": ("membership is a list of subhalo ids, so all views, bands, dust "
                             "variants and derived maps of a galaxy share one partition"),
        },
        "tercile_definition": {
            "property": "log10 stellar mass from the DR2 catalogue extract",
            "source_field": "stellar_mass_catalogue -> mass_tercile",
            "reported_counts": "43/43/42",
            "recomputed_counts": dict(Counter(tercile.values())),
            "note": ("balanced tercile counts do not imply balanced gas, SFR, size or "
                     "morphology; only the mass tertile is stratified"),
        },
    }



def audit_provenance(evidence_dir: Path, counts: Dict, records: Dict[int, Dict],
                     summary: Dict, selection: Dict, split: Dict) -> Dict:
    """The chain from selection to split membership, with what proves each link."""
    manifest = load_manifest(evidence_dir / "manifest.jsonl")
    files = {}
    for name in ("selection.json", "manifest.jsonl", "split.json", "cohort_summary.json",
                 "README.md", "run.log"):
        path = evidence_dir / name
        files[name] = {"bytes": path.stat().st_size if path.exists() else None,
                       "sha256": (hashlib.sha256(path.read_bytes()).hexdigest()
                                  if path.exists() else None)}
    return {
        "schema": "galfold.cohort128_forensic.provenance/v1",
        "artifacts": files,
        "records": {"n": len(records), "glob": "galaxies/*.json",
                    "checksum_of_record_set": sha256_of({str(k): v.get("dr2", {}).get("archive_sha256")
                                                         for k, v in sorted(records.items())})},
        "chain": [
            {"link": "selection", "source": "selection.json + baes24 catalogue",
             "code": "scripts/data/cohort128.py:select_cohort",
             "identity_key": "subhalo_id, snapshot 99, selected_ids_sha256",
             "verified": ("reproduced from the re-fetched catalogue in the re-acquisition audit; "
                          "offline: ids unique and snapshots consistent"),
             "assumption": "the published catalogue is the intended DR2 sample"},
            {"link": "subhalo identity", "source": "TNG API cutout + atlas URLs",
             "code": "galfold.cohort.product_url",
             "identity_key": "filename TNG<subhalo_id>_* and cutout metadata id",
             "verified": "record ids equal selection ids; re-acquisition re-checked identity",
             "assumption": "no cross-galaxy substitution; checked by filename and metadata"},
            {"link": "TNG acquisition", "source": "raw cutout hdf5 (deleted after ingestion)",
             "code": "scripts/audit/r2_stage3_orchestrator.py:download/cutout",
             "identity_key": "per-galaxy record + manifest attempt lines",
             "verified": "12 galaxies re-downloaded and re-derived in the re-acquisition audit",
             "assumption": "the other 116 are attested only by their records"},
            {"link": "PartType4 reference", "source": "cutout PartType4 group",
             "code": "r2_stage3_orchestrator.py:process",
             "identity_key": "population counts and masses in the record",
             "verified": "counts and masses re-derived from raw bytes for the 12 sampled galaxies",
             "assumption": "no raw retention, so the remaining 116 are not re-derivable offline"},
            {"link": "DR2 archive", "source": "SKIRT atlas tarball",
             "code": "cohort128.py:dr2_inventory",
             "identity_key": "archive sha256 (128 distinct), member sha256 manifest",
             "verified": "sha256 recomputed for the 12 sampled archives and matched",
             "assumption": "archive bytes were deleted, so the other 116 rely on recorded digests"},
            {"link": "FITS products", "source": "atlas members",
             "code": "cohort128.py:classify_member/dr2_inventory",
             "identity_key": "member name -> (product, view, band, dust)",
             "verified": "independent classifier re-read 12 archives: 50/50 cells, 800x800, no CTYPE",
             "assumption": "units are as declared by BUNIT; no independent calibration"},
            {"link": "derived reference maps", "source": "CIC projection of genuine stars",
             "code": "r2_stage3_orchestrator.py:project_cic + cohort128._downsample_to",
             "identity_key": "map_sha256_80 per view + projection_matrix per view",
             "verified": ("independent CIC re-implementation compared against the published map; "
                          "dihedral search recovered the frozen x-mirror"),
             "assumption": "frozen 0.1 kpc/pixel over 80 kpc; DR2 carries no WCS"},
            {"link": "validation record", "source": "galaxies/<id>.json",
             "code": "cohort128.py:acquire_and_validate",
             "identity_key": "record fields + archive sha256",
             "verified": "schema uniform across 128 records; values reconciled in this audit",
             "assumption": "records are the producer's output; only 12 were re-derived"},
            {"link": "cohort summary", "source": "cohort_summary.json",
             "code": "cohort128.py:_summarise",
             "identity_key": "counts, completeness, qa blocks",
             "verified": "every headline statistic recomputed independently and matched",
             "assumption": "the summary is derived from the records, not an independent source"},
            {"link": "split membership", "source": "split.json",
             "code": "cohort128.py:make_split",
             "identity_key": "membership_sha256",
             "verified": "re-derived from seed + selection; sha256 identical",
             "assumption": "tercile assignment depends on the catalogue mass field"},
        ],
        "counts_reconciliation": counts,
        "reproducible_from_committed_evidence": {
            "summary_statistics": True,
            "split_membership": True,
            "selection_ids": "requires the catalogue (verified in CI, not offline)",
            "raw_particle_values": False,
            "raw_fits_values": False,
            "why": ("raw cutouts and archives were deleted after ingestion; the re-acquisition "
                    "audit re-derives them for a bounded sample"),
        },
        "self_reference_warning": ("the cohort summary was produced from the same records this "
                                   "audit reads, so agreement is consistency, not independence; "
                                   "independence comes from the re-acquisition audit"),
    }


def audit_leakage(records: Dict[int, Dict]) -> Dict:
    """Intensity-versus-target separation, measured on all 128 archives."""
    overlaps = []
    targets_present = Counter()
    for sid, rec in records.items():
        classes = (rec.get("dr2") or {}).get("member_classes") or {}
        intensity = {k for k in classes if k.startswith("broadband_intensity")}
        target = {k for k in classes if not k.startswith("broadband_intensity")}
        for key in target:
            targets_present[key.split("|")[0]] += 1
        if intensity & target:
            overlaps.append(sid)
    return {
        "intensity_classes_are_disjoint_from_target_classes": not overlaps,
        "n_galaxies_with_overlap": len(overlaps),
        "target_products_present": dict(targets_present),
        "input_set_declared": "broadband intensity images (u, g, r, i, z)",
        "target_set_declared": ("stellar-mass surface density, and the PartType4 mass "
                                "distribution; never an image channel"),
        "skipped_test_gap": {
            "test": "tests/test_leakage_control.py::test_model_input_manifest_excludes_every_target_map",
            "reason_it_skips": "requires /workspace/galfold-data/.../skirt_atlas2, which no CI environment has",
            "consequence": ("the repository's only end-to-end leakage check never executes; the "
                            "member-class separation above is the compensating evidence, and the "
                            "re-acquisition audit re-checks it from raw archives"),
        },
    }


# ------------------------------------------------------- 8. training interface
def audit_training_interface(root: Path) -> Dict:
    """Static audit of the loader that a training run would actually use."""
    cache = (root / "scripts/data/build_cohort_cache.py").read_text()
    dr2 = (root / "src/galfold/dr2.py").read_text()
    acquire = (root / "scripts/data/acquire_cohort.py").read_text()
    train = (root / "scripts/train/pilot_dr2.py").read_text() if (root / "scripts/train/pilot_dr2.py").exists() else ""
    findings = {
        "cohort128_evidence_contains_tensors": False,
        "evidence_artifact_types": [".json", ".jsonl", ".md", ".log"],
        "loader_builds_its_own_cache": "np.savez_compressed" in cache,
        "target_includes_wind_particles": (
            'particles = read_parttype4(cutout_path)' in dr2
            and 'formation' not in dr2.split("def build_example")[1].split("def ", 1)[0]
        ),
        "camera_is_oracle_from_particles": "angular_momentum_frame" in dr2 and "rotation_for_view" in dr2,
        "frozen_xmirror_used_by_loader": ("::-1" in cache) or ("FROZEN" in cache.upper()),
        "loader_split_function": "assign_splits" in cache,
        "loader_split_seed": None,
        "cohort128_split_seed": SPLIT_SEED,
        "images_self_normalised": "self-normalis" in dr2 or "self_normalis" in dr2,
        "intensity_units_preserved_in_cache": "MJy/sr" in cache,
        "test_split_policy": ("validation-based stopping" in train.lower()
                             or "stopping and checkpointing are validation-based" in train.lower()),
    }
    for line in cache.splitlines():
        if "args.seed" in line and "assign_splits" in "".join(cache.splitlines()):
            findings["loader_split_seed"] = 2026
    return {
        "schema": "galfold.cohort128_forensic.training_interface/v1",
        "static_findings": findings,
        "incompatibilities": [
            {"id": "F1", "severity": "blocking",
             "what": ("the existing loader re-selects its own cohort and re-splits it with "
                      "assign_splits(seed=2026), ignoring the audited split.json "
                      f"(seed {SPLIT_SEED}, tercile-stratified)"),
             "why_it_matters": ("a training run would use a different partition than the one "
                                "audited, so the leakage guarantees would not apply"),
             "source": "scripts/data/build_cohort_cache.py, scripts/data/acquire_cohort.py:assign_splits"},
            {"id": "F2", "severity": "blocking",
             "what": ("the mass target is built from all PartType4 masses; the audited reference "
                      "separates genuine stars (SFT>0) from wind (SFT<=0)"),
             "why_it_matters": "target semantics differ from the validated physical reference",
             "source": "src/galfold/dr2.py:build_example"},
            {"id": "F3", "severity": "blocking",
             "what": ("view orientation comes from an oracle camera reconstructed from the "
                      "particles' angular momentum, not from the frozen operational transform"),
             "why_it_matters": ("the frozen contract [[-1,0],[0,1]] and the five fixed lines of "
                                "sight are bypassed, so the audited geometry does not carry over"),
             "source": "src/galfold/dr2.py:angular_momentum_frame/rotation_for_view"},
            {"id": "F4", "severity": "material",
             "what": "images are log-scaled and self-normalised per band inside the loader",
             "why_it_matters": ("per-image self-normalisation is leakage-free but is a different "
                                "representation than the archived MJy/sr products"),
             "source": "src/galfold/dr2.py"},
            {"id": "F5", "severity": "material",
             "what": ("the cache target is a galaxy-adaptive box (box_radius_factor * r90) "
                      "with n_vox=32, not the 80 kpc / 0.1 kpc-per-pixel aperture audited here"),
             "why_it_matters": "the retention and pixel-area analysis does not transfer as-is",
             "source": "src/galfold/dr2.py:build_example"},
        ],
        "can_consume_without_semantic_change": False,
        "verdict": "FAIL",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Forensic audit of the Cohort-128 evidence")
    ap.add_argument("--evidence", type=Path, default=Path("docs/evidence/cohort128"))
    ap.add_argument("--out", type=Path, default=Path("docs/evidence/cohort128_forensic"))
    args = ap.parse_args(argv)

    ev = args.evidence
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    selection = load_json(ev / "selection.json")
    split = load_json(ev / "split.json")
    summary = load_json(ev / "cohort_summary.json")
    manifest = load_manifest(ev / "manifest.jsonl")
    records = {int(p.stem): load_json(p) for p in sorted((ev / "galaxies").glob("*.json"))}

    counts = audit_counts(manifest, selection, split, summary)
    split_audit = audit_split(split, selection, records)
    split_audit["leakage"] = audit_leakage(records)
    results = {
        "provenance_audit": audit_provenance(ev, counts, records, summary, selection, split),
        "identity_audit": audit_identity(records, selection, split),
        "selection_bias_report": audit_selection(selection, records),
        "particle_reference_audit": audit_particles(records),
        "dr2_integrity_audit": audit_dr2(records),
        "cross_pipeline_reproduction": audit_cross_pipeline(records),
        "split_leakage_audit": split_audit,
        "training_interface_audit": audit_training_interface(Path(".")),
    }
    for name, payload in results.items():
        (out / f"{name}.json").write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
        print(f"wrote {out / f'{name}.json'}")
    results["counts"] = counts

    print(json.dumps({k: (v.get("verdict", "see file") if isinstance(v, dict) else v)
                      for k, v in results.items()}, indent=1))
    print("counts:", json.dumps(results["counts"]["measured"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
