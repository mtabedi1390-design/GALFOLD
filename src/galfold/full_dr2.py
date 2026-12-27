"""Full TNG50-SKIRT DR2 contract: inventory, host-grouped split and mass accounting.

Scope, stated once and never blurred: this contract covers the **published DR2 imaging
sample** at snapshot 99 (z = 0) -- 1 154 subhalos listed in
``baes24_tng50_skirt_atlas.txt``. It is *not* every TNG50 subhalo and it is *not* a
multi-snapshot dataset.

What this module owns:

* verification of the authoritative catalogue (bytes, SHA-256, row count, uniqueness);
* the inventory record for every member, including the properties only the TNG API can
  supply (FoF host, snapshot identity, catalogue masses);
* a deterministic, **FoF-host-grouped** split so no host leaks across partitions, with
  the membership hash defined here rather than inherited from Cohort-128;
* availability bookkeeping for the five views x five bands and the derived target;
* mass accounting and target reconciliation against the catalogue.

What it does not own: the target definition (that stays
:data:`galfold.cohort_contract.TARGET_CONTRACT`, unchanged), the view contract, the
preprocessing method, and Cohort-128 (which is never read, written or re-split here).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from galfold import cohort_contract as CC

__all__ = [
    "SCHEMA",
    "CONTRACT_VERSION",
    "CATALOGUE_URL",
    "CATALOGUE_SHA256",
    "CATALOGUE_BYTES",
    "N_MEMBERS",
    "SEED",
    "HOST_FIELDS",
    "PARTITION_FRACTIONS",
    "FULL_DR2_CONTRACT",
    "FullDR2Dataset",
    "verify_catalogue_bytes",
    "parse_catalogue",
    "host_key_of",
    "build_inventory",
    "assign_host_split",
    "membership_sha256",
    "split_payload",
    "validate_inventory",
    "reconcile_masses",
]

SCHEMA = "galfold.full_dr2/v1"
CONTRACT_VERSION = "full-dr2/v1"
CATALOGUE_URL = "https://www.tng-project.org/files/data/baes24_tng50_skirt_atlas.txt"
CATALOGUE_SHA256 = "fcf0b5967ed95827455bacd677e4031a0ee657665817f157832b476ce467edd3"
CATALOGUE_BYTES = 90_024
N_MEMBERS = 1154
SEED = 2029                      # independent of the Cohort-128 seed; see doc 05
PARTITION_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

#: Keys the TNG subhalo metadata may use for the FoF host, in preference order. The one
#: actually used is recorded per galaxy, so a change in the API surface is visible in the
#: evidence rather than silently changing the grouping.
HOST_FIELDS: Tuple[str, ...] = ("fof", "fof_id", "fof_number", "group_number",
                                "subhalo_grnr", "grnr", "halo_id")

SPLIT_SCHEMA = "galfold.full_dr2.split/v1"
INVENTORY_SCHEMA = "galfold.full_dr2.inventory/v1"
MASS_SCHEMA = "galfold.full_dr2.mass_reconciliation/v1"

FULL_DR2_CONTRACT = CC.DatasetContract(
    name="full_dr2",
    split_sha256="",             # filled once the split is computed; never hardcoded
    expected_counts={},          # filled from the split payload
    data_contract_version=CONTRACT_VERSION,
    split_schema=SPLIT_SCHEMA,
)


class FullDR2Error(RuntimeError):
    """Any refusal raised by the Full-DR2 contract."""


# ------------------------------------------------------------------ catalogue
def verify_catalogue_bytes(payload: bytes) -> Dict[str, Any]:
    """Check the catalogue's identity before any row is trusted."""
    digest = hashlib.sha256(payload).hexdigest()
    problems: List[str] = []
    if len(payload) != CATALOGUE_BYTES:
        problems.append(f"length {len(payload)} != {CATALOGUE_BYTES}")
    if digest != CATALOGUE_SHA256:
        problems.append(f"sha256 {digest} != {CATALOGUE_SHA256}")
    return {"url": CATALOGUE_URL, "bytes": len(payload), "sha256": digest,
            "expected_bytes": CATALOGUE_BYTES, "expected_sha256": CATALOGUE_SHA256,
            "ok": not problems, "problems": problems}


def parse_catalogue(text: str) -> List[Dict[str, Any]]:
    """Parse the five catalogue columns; assert uniqueness and the published size."""
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if not parts[0].isdigit():
            continue
        values = [float(part) for part in parts[1:6]]
        while len(values) < 5:
            values.append(float("nan"))
        rows.append({"subhalo_id": int(parts[0]), "snapshot": CC.SNAPSHOT,
                     "stellar_mass_catalogue": values[0], "gas_mass_catalogue": values[1],
                     "dm_mass_catalogue": values[2], "sfr_catalogue": values[3],
                     "catalogue_extra": values[4]})
    ids = [row["subhalo_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise FullDR2Error("duplicate subhalo identifiers in the catalogue")
    if len(ids) != N_MEMBERS:
        raise FullDR2Error(f"catalogue has {len(ids)} rows, the published sample has {N_MEMBERS}")
    return rows


def host_key_of(metadata: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    """Return ``(host_id, field_used)`` from TNG subhalo metadata, or ``(None, None)``."""
    for name in HOST_FIELDS:
        value = metadata.get(name)
        if value is None:
            continue
        try:
            return int(value), name
        except (TypeError, ValueError):
            continue
    return None, None


# ------------------------------------------------------------------ inventory
def build_inventory(catalogue: Sequence[Dict[str, Any]],
                    metadata: Dict[int, Dict[str, Any]],
                    reserved: Sequence[int] = CC.RESERVED_SUBHALO_IDS) -> List[Dict[str, Any]]:
    """One record per catalogue member, with the host and the availability state."""
    reserved_set = set(int(i) for i in reserved)
    inventory: List[Dict[str, Any]] = []
    for row in catalogue:
        sid = int(row["subhalo_id"])
        meta = metadata.get(sid) or {}
        host, host_field = host_key_of(meta)
        inventory.append({
            "subhalo_id": sid,
            "snapshot": int(row.get("snapshot", CC.SNAPSHOT)),
            "fof_host": host if host is not None else sid,
            "host_field": host_field or "subhalo_id_fallback",
            "host_verified": host is not None,
            "catalogue": {key: row.get(key) for key in
                          ("stellar_mass_catalogue", "gas_mass_catalogue",
                           "dm_mass_catalogue", "sfr_catalogue")},
            "api": {key: meta.get(key) for key in
                    ("id", "snap", "mass_stars", "windmass", "mass_gas", "sfr")
                    if key in meta},
            "api_ok": bool(meta.get("ok", False)),
            "api_error": meta.get("error"),
            "reserved_camera_audit": sid in reserved_set,
            "in_split": sid not in reserved_set,
            "products": {"atlas": None, "cutout": None, "target": None},
            "views_present": [],
            "bands_present": [],
            "status": "inventoried",
        })
    return inventory


# ---------------------------------------------------------------------- split
def _host_mass(inventory: Sequence[Dict[str, Any]]) -> Dict[int, float]:
    masses: Dict[int, float] = {}
    for record in inventory:
        if not record.get("in_split", True):
            continue
        mass = (record.get("catalogue") or {}).get("stellar_mass_catalogue") or 0.0
        masses[int(record["fof_host"])] = masses.get(int(record["fof_host"]), 0.0) + float(mass)
    return masses


def assign_host_split(inventory: Sequence[Dict[str, Any]], seed: int = SEED,
                      fractions: Dict[str, float] = PARTITION_FRACTIONS
                      ) -> Dict[str, Any]:
    """Deterministically assign whole FoF hosts to train/val/test.

    Algorithm (documented so it can be re-derived):

    1. members marked ``in_split`` are the eligible pool; the ten reserved camera-audit
       galaxies are excluded from every partition;
    2. hosts are ordered by ``sha256("<seed>:<host>")`` -- a reproducible shuffle, not a
       sorted-id artefact;
    3. hosts are assigned greedily in that order to the partition whose *mass* fraction is
       furthest below its target, breaking ties by count deficit, so both the number of
       galaxies and the stellar-mass coverage stay close to the target fractions;
    4. no host is ever split across partitions.
    """
    eligible = [r for r in inventory if r.get("in_split", True)]
    if not eligible:
        raise FullDR2Error("no eligible galaxies to split")
    host_members: Dict[int, List[int]] = {}
    for record in eligible:
        host_members.setdefault(int(record["fof_host"]), []).append(int(record["subhalo_id"]))
    host_mass = _host_mass(inventory)
    total_mass = sum(host_mass.values())
    n_total = sum(len(v) for v in host_members.values())

    def rank(host: int) -> str:
        return hashlib.sha256(f"{seed}:{host}".encode()).hexdigest()

    names = ["train", "val", "test"]
    counts = {name: 0 for name in names}
    masses = {name: 0.0 for name in names}
    hosts = {name: [] for name in names}
    members = {name: [] for name in names}

    for host in sorted(host_members, key=rank):
        def deficit(name: str) -> Tuple[float, float]:
            mass_gap = fractions[name] * total_mass - masses[name]
            count_gap = fractions[name] * n_total - counts[name]
            return (mass_gap / max(total_mass, 1e-30), count_gap / max(n_total, 1e-30))

        target = max(names, key=deficit)
        counts[target] += len(host_members[host])
        masses[target] += host_mass.get(host, 0.0)
        hosts[target].append(host)
        members[target].extend(sorted(host_members[host]))

    partitions = {name: sorted(members[name]) for name in names}
    payload = split_payload(partitions, inventory, seed=seed, fractions=fractions, hosts=hosts)
    if payload["host_leakage"]:
        raise FullDR2Error(f"host leakage across partitions: {payload['host_leakage'][:5]}")
    return payload


def membership_sha256(partitions: Dict[str, Sequence[int]]) -> str:
    """Membership hash for this contract only; the schema string prevents collisions."""
    payload = json.dumps({"schema": SPLIT_SCHEMA,
                          "partitions": {k: sorted(int(i) for i in v)
                                         for k, v in sorted(partitions.items())}},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def split_payload(partitions: Dict[str, Sequence[int]], inventory: Sequence[Dict[str, Any]],
                  seed: int = SEED, fractions: Dict[str, float] = PARTITION_FRACTIONS,
                  hosts: Optional[Dict[str, List[int]]] = None) -> Dict[str, Any]:
    by_id = {int(r["subhalo_id"]): r for r in inventory}
    masses = {name: [float(((by_id.get(gid) or {}).get("catalogue") or {})
                           .get("stellar_mass_catalogue") or 0.0) for gid in ids]
              for name, ids in partitions.items()}
    host_of = {int(r["subhalo_id"]): int(r["fof_host"]) for r in inventory}
    host_sets = {name: {host_of.get(gid, gid) for gid in ids}
                 for name, ids in partitions.items()}
    leakage = []
    names = list(partitions)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            for host in sorted(host_sets[first] & host_sets[second]):
                leakage.append({"host": host, "partitions": [first, second]})
    stats = {}
    for name, ids in partitions.items():
        values = np.array(masses[name], dtype=float)
        stats[name] = {
            "n": len(ids),
            "n_hosts": len(host_sets[name]),
            "stellar_mass_total": float(values.sum()),
            "stellar_mass_min": float(values.min()) if len(values) else None,
            "stellar_mass_median": float(np.median(values)) if len(values) else None,
            "stellar_mass_max": float(values.max()) if len(values) else None,
            "log_mass_tercile_counts": _tercile_counts(values, masses),
            "realised_count_fraction": None,
        }
    n_all = sum(s["n"] for s in stats.values())
    for name in stats:
        stats[name]["realised_count_fraction"] = stats[name]["n"] / n_all if n_all else None
    all_ids = [int(i) for ids in partitions.values() for i in ids]
    return {
        "schema": SPLIT_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "seed": int(seed),
        "fractions": dict(fractions),
        "assignment_unit": "FoF host (every member of a host stays in one partition)",
        "policy": ("hosts ordered by sha256('<seed>:<host>'); each host assigned to the "
                   "partition furthest below its target mass fraction, ties broken by count"),
        "n_total": len(all_ids),
        "n_unique": len(set(all_ids)),
        "partitions": {k: sorted(int(i) for i in v) for k, v in partitions.items()},
        "hosts": ({k: sorted(int(h) for h in v) for k, v in hosts.items()} if hosts else None),
        "membership_sha256": membership_sha256(partitions),
        "host_leakage": leakage,
        "reserved_excluded": sorted(int(i) for i in CC.RESERVED_SUBHALO_IDS),
        "stats": stats,
        "training_performed": False,
    }


def _tercile_counts(values: np.ndarray, all_masses: Dict[str, List[float]]) -> Dict[str, int]:
    every = np.array([m for v in all_masses.values() for m in v], dtype=float)
    if len(every) < 3:
        return {"1": 0, "2": 0, "3": 0}
    edges = np.quantile(np.log10(np.clip(every, 1e-30, None)), [1 / 3, 2 / 3])
    counts = {"1": 0, "2": 0, "3": 0}
    for value in values:
        log_mass = float(np.log10(max(value, 1e-30)))
        counts["1" if log_mass <= edges[0] else "2" if log_mass <= edges[1] else "3"] += 1
    return counts


# ----------------------------------------------------------------- inventory QA
def validate_inventory(inventory: Sequence[Dict[str, Any]],
                       split: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Completeness and gap report. Missing products are reported, never dropped."""
    gaps: List[Dict[str, Any]] = []
    complete = 0
    for record in inventory:
        problems = []
        if not record.get("api_ok"):
            problems.append("subhalo metadata unavailable")
        if not record.get("host_verified"):
            problems.append("FoF host not verified")
        if len(record.get("views_present") or []) != len(CC.VIEWS):
            problems.append("views missing")
        if len(record.get("bands_present") or []) != len(CC.BANDS):
            problems.append("bands missing")
        if not (record.get("products") or {}).get("target"):
            problems.append("target missing")
        if record.get("reserved_camera_audit"):
            problems.append("reserved camera-audit galaxy: inventoried, excluded from "
                            "training and ordinary evaluation")
        if problems:
            gaps.append({"subhalo_id": record["subhalo_id"], "problems": problems})
        else:
            complete += 1
    ids = [int(r["subhalo_id"]) for r in inventory]
    result = {
        "schema": INVENTORY_SCHEMA,
        "n_members": len(inventory),
        "n_expected": N_MEMBERS,
        "n_unique": len(set(ids)),
        "n_complete_products": complete,
        "n_complete": complete,
        "n_with_gaps": len(gaps),
        "reserved": sorted(int(r["subhalo_id"]) for r in inventory
                           if r.get("reserved_camera_audit")),
        "reserved_count": sum(1 for r in inventory if r.get("reserved_camera_audit")),
        "host_verified": sum(1 for r in inventory if r.get("host_verified")),
        "host_fields_used": sorted({r.get("host_field") for r in inventory}),
        "gaps": gaps[:200],
        "gaps_truncated": max(0, len(gaps) - 200),
        "complete": len(ids) == N_MEMBERS and complete == len(inventory) and not gaps,
    }
    if split is not None:
        result["split"] = {"membership_sha256": split.get("membership_sha256"),
                           "counts": {k: len(v) for k, v in split["partitions"].items()},
                           "n_total": split.get("n_total"),
                           "host_leakage": split.get("host_leakage")}
    return result


# ------------------------------------------------------------- mass accounting
def _as_float(value: Any) -> float:
    """Tolerant numeric view: a missing diagnostic is NaN, never a crash or a zero."""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def reconcile_masses(records: Sequence[Dict[str, Any]],
                     inventory: Sequence[Dict[str, Any]] = (),
                     target: Optional[CC.TargetContract] = None) -> Dict[str, Any]:
    """Per-galaxy target against catalogue mass, with the in/out split made explicit.

    ``records`` carry the values the deposition produced (genuine, in-domain and
    out-of-domain mass, particle counts, conservation residual). The catalogue mass is
    converted with the units the builder recorded, so the comparison is physical.
    """
    catalogue = {int(r["subhalo_id"]): (r.get("api") or {}) for r in inventory}
    rows: List[Dict[str, Any]] = []
    for record in records:
        sid = int(record["subhalo_id"])
        genuine = _as_float(record.get("genuine_mass_msun"))
        in_domain = _as_float(record.get("in_domain_mass_msun"))
        out_domain = _as_float(record.get("out_of_domain_mass_msun"))
        finite = np.isfinite(in_domain) and np.isfinite(out_domain)
        total = in_domain + out_domain if finite else float("nan")
        api_mass = catalogue.get(sid, {}).get("mass_stars")
        api_mass = float(api_mass) * 1e10 / 0.6774 if api_mass is not None else float("nan")
        rows.append({
            "subhalo_id": sid,
            "genuine_mass_msun": genuine,
            "in_domain_mass_msun": in_domain,
            "out_of_domain_mass_msun": out_domain,
            "out_of_domain_fraction": (out_domain / total if total > 0 else float("nan")),
            "out_of_domain_fraction_reported": record.get("out_of_domain_fraction"),
            "n_particles_genuine": record.get("n_particles_genuine"),
            "n_particles_in_domain": record.get("n_particles_in_domain"),
            "relative_conservation_residual": record.get("relative_conservation_residual"),
            "catalogue_mass_msun": api_mass,
            "catalogue_relative_residual": (abs(genuine - api_mass) / api_mass
                                            if api_mass and np.isfinite(api_mass) and api_mass > 0
                                            else None),
            "renormalised": False,
        })
    paired = [(float(r["genuine_mass_msun"]), float(r["out_of_domain_fraction"]))
              for r in rows
              if np.isfinite(r["genuine_mass_msun"])
              and np.isfinite(r["out_of_domain_fraction"])]
    masses = np.array([mass for mass, _ in paired], dtype=float)
    fractions = np.array([frac for _, frac in paired], dtype=float)
    residuals = [r["relative_conservation_residual"] for r in rows
                 if r["relative_conservation_residual"] is not None]
    catalogue_residuals = [r["catalogue_relative_residual"] for r in rows
                           if r["catalogue_relative_residual"] is not None]
    summary = {
        "n_galaxies": len(rows),
        "mass_weighted_out_of_domain_fraction": (
            float(np.sum(masses * fractions) / masses.sum())
            if masses.size and masses.sum() > 0 else None),
        "median_out_of_domain_fraction": float(np.median(fractions)) if len(fractions) else None,
        "max_out_of_domain_fraction": float(fractions.max()) if len(fractions) else None,
        "count_gt_5pct": int((fractions > 0.05).sum()) if len(fractions) else 0,
        "count_gt_10pct": int((fractions > 0.10).sum()) if len(fractions) else 0,
        "count_gt_20pct": int((fractions > 0.20).sum()) if len(fractions) else 0,
        "max_abs_conservation_residual": (float(max(abs(r) for r in residuals))
                                          if residuals else None),
        "max_catalogue_relative_residual": (float(max(catalogue_residuals))
                                            if catalogue_residuals else None),
        "domain": {"extent_kpc": (target or CC.TARGET_CONTRACT).extent_kpc,
                   "n_vox": (target or CC.TARGET_CONTRACT).n_vox,
                   "voxel_kpc": (target or CC.TARGET_CONTRACT).voxel_kpc,
                   "unit": (target or CC.TARGET_CONTRACT).unit,
                   "version": (target or CC.TARGET_CONTRACT).version},
    }
    return {"schema": MASS_SCHEMA, "summary": summary, "per_galaxy": rows}


# -------------------------------------------------------------------- dataset
class FullDR2Dataset(CC.CanonicalDataset):
    """``CanonicalDataset`` bound to the Full-DR2 contract.

    The reader, the sample type and the refusals are the Cohort-128 ones; only the
    membership hash, the expected counts and the dataset schema version differ, and they
    come from the split file that this contract verified.
    """

    def __init__(self, root: str | Path, split_path: Optional[str | Path] = None,
                 require_normalization: bool = True):
        root = Path(root)
        manifest_path = root / "dataset_manifest.json"
        if not manifest_path.exists():
            raise CC.ContractError(f"dataset manifest missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())
        split_source = split_path or manifest.get("split_source")
        if not split_source:
            raise CC.ContractError("Full-DR2 dataset must name its split file "
                                   "(manifest 'split_source' or split_path)")
        target = resolve_target(manifest.get("target_contract"))
        contract = full_dr2_contract(Path(split_source), target=target)
        split = CC.load_contract_split(contract, Path(split_source))
        super().__init__(root, split=split, require_normalization=require_normalization,
                         contract=contract)


def resolve_target(declared: Optional[Dict[str, Any]]) -> CC.TargetContract:
    """Resolve the dataset's target contract, defaulting to the 64^3 baseline.

    A dataset that predates the 128^3 contract (Mission 6) declares
    ``cohort128-target/fov80-n64/v2`` and keeps working unchanged; a 128^3 dataset must
    declare ``full-dr2-target/fov80-n128/v1``. An unknown version is refused rather than
    guessed, because guessing is how a 64^3 tensor ends up trained as if it were 128^3.
    """
    if not declared:
        return CC.TARGET_CONTRACT
    version = declared.get("version")
    return CC.target_by_version(version) if version else CC.TARGET_CONTRACT


def full_dr2_contract(split_path: Path,
                      target: Optional[CC.TargetContract] = None) -> CC.DatasetContract:
    """Build the contract from a verified split file (its hash is the contract's)."""
    payload = json.loads(Path(split_path).read_text())
    if payload.get("schema") != SPLIT_SCHEMA:
        raise FullDR2Error(f"split schema {payload.get('schema')!r} is not {SPLIT_SCHEMA!r}")
    counts = {k: len(v) for k, v in (payload.get("partitions") or {}).items()}
    if sum(counts.values()) != payload.get("n_total"):
        raise FullDR2Error("split partition sizes disagree with its declared n_total")
    return CC.DatasetContract(
        name="full_dr2",
        split_sha256=str(payload["membership_sha256"]),
        expected_counts=counts,
        data_contract_version=CONTRACT_VERSION,
        split_schema=SPLIT_SCHEMA,
        target=target or CC.TARGET_CONTRACT,
        reserved=tuple(CC.RESERVED_SUBHALO_IDS),
    )
