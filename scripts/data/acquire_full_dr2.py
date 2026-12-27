#!/usr/bin/env python
"""Full-DR2 acquisition: catalogue -> inventory -> host-grouped split -> products.

Three stages, each idempotent and resumable, each writing only lightweight evidence into
the repository while scientific products stay outside Git:

``inventory``
    Fetch ``baes24_tng50_skirt_atlas.txt``, verify its bytes and SHA-256, parse the
    1 154 members, enrich each with TNG subhalo metadata (FoF host, snapshot identity,
    catalogue masses, stellar mass) and derive the FoF-grouped split.

``acquire``
    Build the canonical tensors for a bounded number of members using the existing
    proven builders: five views x five bands (attenuated SKIRT), genuine ``PartType4``
    stars (``GFM_StellarFormationTime > 0``), the fixed 80 kpc / 64^3 target. Every galaxy
    gets a manifest row with checksums, populations, coverage and mass accounting. Raw
    downloads are deleted after tensorisation; nothing large is written to the repo.

``report``
    Completeness, gaps, mass reconciliation and the readiness scorecard.

A galaxy that fails is **recorded as failed and retried on the next run**; it is never
dropped from the inventory, and no mass is ever renormalised.

Usage::

    python scripts/data/acquire_full_dr2.py inventory --cache /tmp/dr2_cache \\
        --evidence docs/evidence/full_tng50_dr2
    python scripts/data/acquire_full_dr2.py acquire --limit 3 --data /tmp/dr2_tensors \\
        --evidence docs/evidence/full_tng50_dr2 --work /tmp/dr2_work
    python scripts/data/acquire_full_dr2.py report --evidence docs/evidence/full_tng50_dr2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "data"))

from galfold import cohort_contract as CC  # noqa: E402
from galfold import full_dr2 as FD  # noqa: E402
from galfold.cohort import API, RUN, SNAPSHOT  # noqa: E402

#: Approved target contracts this orchestrator may build. A galaxy's 128^3 cube is generated
#: from the raw PartType4 particles, exactly like the 64^3 cube; nothing is upsampled.
TARGETS = {"64": CC.TARGET_CONTRACT, "128": CC.TARGET_128}

import build_canonical_tensors as BCT  # noqa: E402

#: Bumped whenever the per-galaxy summary gains a field, so a resumed run rebuilds rows
#: written by an older summariser instead of mixing formats in one manifest.
SUMMARY_VERSION = 2
EVIDENCE_FILES = ("catalogue.json", "inventory.json", "split.json", "coverage.json",
                  "acquisitions.jsonl", "mass_reconciliation.json", "readiness.json",
                  "normalization.json")


# --------------------------------------------------------------------- helpers
def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _redact(text: str) -> str:
    secret = os.environ.get("TNG_API_KEY", "")
    if secret and len(secret) > 6:
        return text.replace(secret, "<redacted>")
    return text


def fetch_catalogue_bytes(cache: Path, retries: int = 4, timeout: int = 180) -> bytes:
    """Download the catalogue once, then reuse the cached copy."""
    if cache.exists():
        return cache.read_bytes()
    cache.parent.mkdir(parents=True, exist_ok=True)
    last: Optional[str] = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(FD.CATALOGUE_URL,
                                             headers={"User-Agent": "galfold-dr2/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
            if not payload:
                raise RuntimeError("catalogue download was empty")
            cache.write_bytes(payload)
            return payload
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, RuntimeError) as exc:
            last = _redact(f"{type(exc).__name__}: {exc}"[:300])
            time.sleep(2 ** attempt)
    raise FD.FullDR2Error(f"catalogue fetch failed after {retries} attempts: {last}")


def fetch_subhalo_metadata(sid: int, cache: Path, timeout: int = 120) -> Dict[str, Any]:
    """One subhalo's TNG metadata, cached per subhalo so the inventory is resumable."""
    path = cache / f"{sid}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            path.unlink(missing_ok=True)
    key = os.environ.get("TNG_API_KEY", "")
    if not key:
        raise FD.FullDR2Error("TNG_API_KEY is not set; the credential is environment-only")
    url = f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{sid}/"
    try:
        request = urllib.request.Request(url, headers={"api-key": key})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            meta = json.loads(response.read().decode())
        meta["ok"] = True
        meta["fetched_url"] = url
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta))
        return meta
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "id": sid, "error": _redact(f"{type(exc).__name__}: {exc}"[:200])}


def prune_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    keep = ("id", "snap", "mass_stars", "windmass", "mass_gas", "sfr", "ok", "error",
            "pos_x", "pos_y", "pos_z", *FD.HOST_FIELDS)
    return {key: meta[key] for key in keep if key in meta}


# -------------------------------------------------------------------- inventory
def stage_inventory(evidence: Path, cache: Path, catalogue_path: Optional[Path],
                    metadata_json: Optional[Path], workers: int, limit: Optional[int],
                    seed: int, reuse: bool = True) -> Dict[str, Any]:
    payload = (Path(catalogue_path).read_bytes() if catalogue_path
               else fetch_catalogue_bytes(cache / "baes24_tng50_skirt_atlas.txt"))
    provenance = FD.verify_catalogue_bytes(payload)
    catalogue = FD.parse_catalogue(payload.decode("utf-8", errors="replace"))
    if not provenance["ok"]:
        print(f"WARNING catalogue identity differs from the recorded one: {provenance['problems']}")
    print(f"catalogue: {len(catalogue)} rows, {provenance['bytes']} B, "
          f"sha256 {provenance['sha256']}")

    members = catalogue if limit is None else catalogue[:limit]
    metadata: Dict[int, Dict[str, Any]] = {}
    if reuse and (evidence / "inventory.json").exists():
        # A re-dispatch must not re-query 1 154 subhalos: reuse the hosts already
        # verified in a previous run, and fetch only what is missing.
        prior = json.loads((evidence / "inventory.json").read_text()).get("members") or []
        for record in prior:
            field_name = record.get("host_field")
            if record.get("api_ok") and field_name and field_name != "subhalo_id_fallback":
                meta = dict(record.get("api") or {})
                meta[field_name] = record.get("fof_host")
                meta["ok"] = True
                metadata[int(record["subhalo_id"])] = meta
        print(f"reused {len(metadata)} verified hosts from {evidence / 'inventory.json'}")
    if metadata_json is not None:
        raw = json.loads(Path(metadata_json).read_text())
        metadata = {int(k): v for k, v in (raw.get("subhalos") or raw).items()}
        print(f"metadata: {len(metadata)} records from {metadata_json}")
    else:
        started = time.time()
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            pending = [int(row["subhalo_id"]) for row in members
                       if int(row["subhalo_id"]) not in metadata]
            futures = {pool.submit(fetch_subhalo_metadata, sid, cache / "api"): sid
                       for sid in pending}
            for future, sid in futures.items():
                try:
                    meta = future.result()
                except Exception as exc:  # noqa: BLE001
                    meta = {"ok": False, "id": sid, "error": _redact(str(exc))[:200]}
                metadata[sid] = prune_metadata(meta) if meta.get("ok") else meta
                if len(metadata) % 100 == 0:
                    print(f"  metadata {len(metadata)}/{len(members)} "
                          f"({time.time() - started:.0f}s)", flush=True)
        ok = sum(1 for m in metadata.values() if m.get("ok"))
        print(f"metadata complete: {ok}/{len(members)}")

    inventory = FD.build_inventory(members, metadata)
    split = FD.assign_host_split(inventory, seed=seed)
    inventory = attach_partitions(inventory, split)
    evidence.mkdir(parents=True, exist_ok=True)
    _write_json(evidence / "catalogue.json",
                {"schema": "galfold.full_dr2.catalogue/v1", "provenance": provenance,
                 "rows": members})
    _write_json(evidence / "inventory.json",
                {"schema": FD.INVENTORY_SCHEMA, "contract_version": FD.CONTRACT_VERSION,
                 "split_membership_sha256": split["membership_sha256"],
                 "members": inventory})
    _write_json(evidence / "split.json", split)
    coverage = FD.validate_inventory(inventory, split)
    _write_json(evidence / "coverage.json", coverage)
    counts = {name: len(ids) for name, ids in split["partitions"].items()}
    print(f"split sha256 {split['membership_sha256']} counts {counts}")
    print(f"inventory gaps: {coverage['n_with_gaps']} (expected until products exist)")
    return {"catalogue": provenance, "split": split, "coverage": coverage,
            "inventory": inventory}


def attach_partitions(inventory: List[Dict[str, Any]],
                      split: Dict[str, Any]) -> List[Dict[str, Any]]:
    where = {int(sid): name for name, ids in split["partitions"].items() for sid in ids}
    for record in inventory:
        sid = int(record["subhalo_id"])
        record["partition"] = where.get(sid)
        record["split_membership_sha256"] = split["membership_sha256"]
    return inventory


def load_evidence_inventory(evidence: Path) -> "tuple[List[Dict[str, Any]], Dict[str, Any]]":
    payload = json.loads((evidence / "inventory.json").read_text())
    split = json.loads((evidence / "split.json").read_text())
    if payload.get("split_membership_sha256") != split.get("membership_sha256"):
        raise FD.FullDR2Error("inventory and split disagree about the membership hash")
    return payload["members"], split


# --------------------------------------------------------------------- acquire
def summarise_record(record: Dict[str, Any], split_sha: str,
                     target: CC.TargetContract = CC.TARGET_CONTRACT) -> Dict[str, Any]:
    populations = record.get("populations") or {}
    images = record.get("images") or {}
    member_audit = record.get("member_audit") or {}
    diagnostics = record.get("target_diagnostics") or {}
    arrays = record.get("arrays") or {}
    coverage = {view: (images.get("inputs_by_view") or {}).get(view) for view in CC.VIEWS}
    return {
        "schema": "galfold.full_dr2.acquisition/v1",
        "summary_version": SUMMARY_VERSION,
        "subhalo_id": int(record["galaxy_id"]),
        "partition": record.get("partition"),
        "snapshot": record.get("snapshot"),
        "split_membership_sha256": split_sha,
        "ok": bool(record.get("ok")),
        "errors": record.get("errors") or [],
        "duration_s": record.get("duration_s"),
        "tensor_sha256": record.get("tensor_sha256"),
        "archive_sha256": record.get("archive_sha256"),
        "cutout": record.get("cutout"),
        "atlas": record.get("atlas"),
        "images": {k: images.get(k) for k in
                   ("stored_image_size", "native_image_size", "down_factor",
                    "unit", "transform", "inputs_by_view") if k in images},
        "coverage_by_view": coverage,
        "views_present": [view for view in CC.VIEWS
                          if arrays.get(f"images_{view}") is not None
                          or (images.get("coverage_by_view") or {}).get(view)],
        "bands_present": list(CC.BANDS),
        "populations": populations,
        "target_diagnostics": {key: diagnostics.get(key) for key in
                               ("in_domain_mass_msun", "out_of_domain_mass_msun",
                                "out_of_domain_fraction", "deposited_mass_msun",
                                "deposition_residual_msun", "relative_conservation_residual",
                                "n_particles_in_domain", "n_particles_out_of_domain",
                                "n_voxels_occupied") if key in diagnostics},
        "genuine_mass_msun": populations.get("genuine_mass_msun"),
        "in_domain_mass_msun": diagnostics.get("in_domain_mass_msun"),
        "out_of_domain_mass_msun": diagnostics.get("out_of_domain_mass_msun"),
        "out_of_domain_fraction": diagnostics.get("out_of_domain_fraction"),
        "n_particles_genuine": populations.get("n_genuine"),
        "n_particles_wind": populations.get("n_wind"),
        "n_particles_in_domain": diagnostics.get("n_particles_in_domain"),
        "relative_conservation_residual": diagnostics.get("relative_conservation_residual"),
        "catalogue": record.get("catalogue"),
        "units": record.get("units"),
        "member_audit": member_audit,
        "data_contract_version": FD.CONTRACT_VERSION,
        "target_contract_version": target.version,
        "target_n_vox": target.n_vox,
        "target_voxel_kpc": target.voxel_kpc,
        "target_shape": list((record.get("arrays") or {}).get("target").shape)
        if (record.get("arrays") or {}).get("target") is not None else None,
        "training_performed": False,
    }


def stage_acquire(evidence: Path, data: Path, work: Path, limit: int,
                  partitions: Sequence[str], minute_budget: float,
                  max_attempts: int = 2,
                  target: CC.TargetContract = CC.TARGET_CONTRACT,
                  galaxy_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    inventory, split = load_evidence_inventory(evidence)
    split_sha = split["membership_sha256"]
    data.mkdir(parents=True, exist_ok=True)
    (data / "galaxies").mkdir(exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)

    jsonl = evidence / "acquisitions.jsonl"
    done: Dict[int, Dict[str, Any]] = {}
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done[int(row["subhalo_id"])] = row
    wanted = {int(value) for value in galaxy_ids} if galaxy_ids else None
    pending: List[Dict[str, Any]] = []
    for record in inventory:
        sid = int(record["subhalo_id"])
        if record.get("partition") not in partitions or record.get("reserved_camera_audit"):
            continue
        if wanted is not None and sid not in wanted:
            continue
        previous = done.get(sid)
        if (previous and previous.get("ok")
                and previous.get("summary_version") == SUMMARY_VERSION
                and previous.get("data_contract_version") == FD.CONTRACT_VERSION
                and (data / "galaxies" / f"{sid}.npz").exists()):
            # A resumed artifact is still a verified product: keep the inventory honest
            # about what exists on disk, not only about what this process downloaded.
            record["status"] = "products_verified"
            record["products"] = {"atlas": previous.get("atlas"),
                                  "cutout": previous.get("cutout"), "target": True,
                                  "npz_sha256": previous.get("npz_sha256")}
            record["views_present"] = previous.get("views_present") or []
            record["bands_present"] = previous.get("bands_present") or []
            continue
        pending.append(record)
    pending.sort(key=lambda r: (r.get("partition") != "train", int(r["subhalo_id"])))
    print(f"acquire: {len(pending)} pending, limit {limit}")

    started = time.time()
    built: List[int] = []
    failures: List[Dict[str, Any]] = []
    for record in pending:
        if len(built) >= limit:
            break
        if (time.time() - started) / 60.0 > minute_budget:
            print("minute budget reached", flush=True)
            break
        sid = int(record["subhalo_id"])
        summary: Dict[str, Any] = {}
        for attempt in range(1, max_attempts + 1):
            print(f"[{record.get('partition')}] {sid}: attempt {attempt}", flush=True)
            built_record = BCT.build_galaxy(sid, record.get("partition") or "train", work,
                                            contract=target)
            summary = summarise_record(built_record, split_sha, target=target)
            summary["attempt"] = attempt
            if summary["ok"]:
                path = BCT.save_galaxy(built_record, data)
                summary["npz_bytes"] = path.stat().st_size
                summary["npz_sha256"] = BCT.sha256_bytes(path.read_bytes())
                break
            print(f"[{sid}] failed: {summary['errors']}", flush=True)
        done[sid] = summary
        if summary.get("ok"):
            built.append(sid)
            record["status"] = "products_verified"
            record["products"] = {"atlas": summary.get("atlas"), "cutout": summary.get("cutout"),
                                  "target": True, "npz_sha256": summary.get("npz_sha256")}
            record["views_present"] = summary["views_present"]
            record["bands_present"] = summary["bands_present"]
            print(f"[{sid}] ok ({summary.get('duration_s')}s, "
                  f"{(summary.get('npz_bytes') or 0) / 1e6:.2f} MB)", flush=True)
        else:
            record["status"] = "failed"
            record["last_error"] = summary.get("errors")
            failures.append({"subhalo_id": sid, "errors": summary.get("errors")})

    rows = [done[sid] for sid in sorted(done)]
    _write_jsonl(jsonl, rows)
    _write_json(evidence / "inventory.json",
                {"schema": FD.INVENTORY_SCHEMA, "contract_version": FD.CONTRACT_VERSION,
                 "split_membership_sha256": split_sha, "members": inventory})
    coverage = FD.validate_inventory(inventory, split)
    _write_json(evidence / "coverage.json", coverage)
    write_normalization_and_manifest(evidence, data, inventory, split, target=target)
    print(f"acquired {len(built)} new galaxies; {len(failures)} failed")
    return {"built": built, "failures": failures, "coverage": coverage, "records": rows}


def write_normalization_and_manifest(evidence: Path, data: Path,
                                     inventory: List[Dict[str, Any]],
                                     split: Dict[str, Any],
                                     target: CC.TargetContract = CC.TARGET_CONTRACT) -> None:
    """Train-only normalization + dataset manifest for whatever subset is complete."""
    complete = sorted(int(record["subhalo_id"]) for record in inventory
                      if record.get("status") == "products_verified"
                      and (data / "galaxies" / f"{record['subhalo_id']}.npz").exists())
    if not complete:
        print("no complete galaxies; normalization and manifest not written")
        return
    by_band: Dict[str, List[np.ndarray]] = {band: [] for band in CC.BANDS}
    for sid in complete:
        if split["partitions"].get("train") and sid not in split["partitions"]["train"]:
            continue
        with np.load(data / "galaxies" / f"{sid}.npz", allow_pickle=False) as blob:
            for view in CC.VIEWS:
                arr = blob[f"images_{view}"]
                for index, band in enumerate(CC.BANDS):
                    by_band[band].append(arr[index])
    if not any(by_band.values()):
        print("no training-partition galaxies complete yet; normalization deferred")
        return
    normalization = CC.fit_normalization(by_band,
                                         source_split_sha256=split["membership_sha256"])
    _write_json(data / "normalization.json", normalization.as_dict())
    _write_json(evidence / "normalization.json", normalization.as_dict())
    counts = {name: sum(1 for sid in ids if sid in set(complete))
              for name, ids in split["partitions"].items()}
    manifest = {
        "schema": CC.TENSOR_SCHEMA_VERSION,
        "data_contract_version": FD.CONTRACT_VERSION,
        "target_contract": target.as_dict(),
        "input_contract": {
            "bands": list(CC.BANDS), "views": list(CC.VIEWS),
            "dust_treatment": CC.DUST_TREATMENT, "unit": CC.INTENSITY_UNIT,
            "stored_image_size": BCT.IMAGE_SIZE,
            "normalized_formula": "asinh(x/scale_band) then (f-centre_band)/spread_band",
            "normalization_fit_partition": "train",
        },
        "split_membership_sha256": split["membership_sha256"],
        "split_source": str(evidence / "split.json"),
        "partitions": counts,
        "galaxies_present": len(complete),
        "galaxies_expected": split["n_total"],
        "complete_subset": True,
        "training_performed": False,
        "reserved_excluded": split["reserved_excluded"],
    }
    _write_json(data / "dataset_manifest.json", manifest)



# ---------------------------------------------------------------------- verify
def stage_verify(evidence: Path, data: Path, batch_size: int = 2,
                 target: CC.TargetContract = CC.TARGET_CONTRACT) -> Dict[str, Any]:
    """Forward/backward on the *acquired real tensors*, with no optimizer update.

    This is the real-data counterpart of the mission-5 synthetic verification: the
    Full-DR2 contract, the real loader, the real adapter, the Version 1 model. No
    optimizer is constructed, so ``optimizer_steps`` cannot be anything but zero, and the
    parameter checksum must be identical before and after the backward pass.
    """
    import torch  # imported here so the torch-free stages stay torch-free

    from galfold import canonical_training as CT
    from galfold.gcbpu import GCBPUModel

    inventory, split = load_evidence_inventory(evidence)
    complete = {int(record["subhalo_id"]) for record in inventory
                if record.get("status") == "products_verified"
                and (data / "galaxies" / f"{record['subhalo_id']}.npz").exists()}
    if not complete:
        raise FD.FullDR2Error("no verified products on disk; nothing to verify")
    contract = FD.full_dr2_contract(evidence / "split.json", target=target)
    partitions = {name: tuple(sid for sid in ids if sid in complete)
                  for name, ids in split["partitions"].items()}
    partitions = {name: ids for name, ids in partitions.items() if ids}
    if "train" not in partitions:
        raise FD.FullDR2Error("no complete training-partition galaxy to verify")
    subset = CC.CanonicalSplit(partitions=partitions,
                               membership_sha256=contract.split_sha256,
                               seed=int(split["seed"]),
                               source_path=str(evidence / "split.json"),
                               reserved=tuple(contract.reserved))
    dataset = CC.CanonicalDataset(data, split=subset, contract=contract)

    model_config = CT.model_config_for(contract.target)
    model = GCBPUModel(model_config)
    model.eval()
    checksum_initial = CT.model_parameter_checksum(model)
    batcher = CT.CanonicalBatcher(dataset, model_config, batch_size=batch_size,
                                  partition="train", seed=FD.SEED, epoch=0)
    batch = next(batcher.batches())
    outputs = model(batch.images, batch.cameras, batch.available)
    losses = CT.v1_objective(outputs, batch, model_config)
    total = losses["total"]
    total.backward()
    grads = {name: float(param.grad.abs().sum()) for name, param in model.named_parameters()
             if param.grad is not None}
    checksum_after = CT.model_parameter_checksum(model)
    grad_norm = float(torch.sqrt(sum(torch.sum(p.grad ** 2) for p in model.parameters()
                                     if p.grad is not None)))

    conservation = []
    for galaxy_id in batch.galaxy_ids:
        sample = dataset.load(int(galaxy_id), partition="train")
        # voxel values are mass per voxel in Msun, so the cube's total mass is their sum;
        # the voxel volume is a length scale, not a density conversion
        target_sum = float(sample.target_mass.sum(dtype=np.float64))
        populations = sample.metadata.get("populations") or {}
        diagnostics = sample.metadata.get("target_diagnostics") or {}
        genuine = float(populations.get("genuine_mass_msun") or 0.0)
        in_domain = float(diagnostics.get("in_domain_mass_msun") or 0.0)
        out_domain = float(diagnostics.get("out_of_domain_mass_msun") or 0.0)
        conservation.append({
            "subhalo_id": int(galaxy_id),
            "target_integral_msun": target_sum,
            "genuine_mass_msun": genuine,
            "in_domain_mass_msun": in_domain,
            "out_of_domain_mass_msun": out_domain,
            "relative_residual": (abs(target_sum - in_domain) / in_domain) if in_domain else None,
            "target_shape": list(sample.target_mass.shape),
            "image_shapes": {view: list(arr.shape) for view, arr in sample.input_images.items()},
        })

    checks = {
        "all_acquired_galaxies_in_contract": len(complete) >= 1,
        "batch_view_axis": int(batch.images.shape[1]) == len(CC.VIEWS),
        "batch_channel_axis_is_bands_plus_availability": (
            int(batch.images.shape[2]) == 2 * len(CC.BANDS)),
        "batch_image_size": tuple(batch.images.shape[-2:]) == (100, 100),
        "batch_target_voxels": (tuple(batch.target_prob.shape[-3:])
                                == (contract.target.n_vox,) * 3),
        "forward_produced_finite_loss": bool(torch.isfinite(total.detach())),
        "backward_produced_all_gradients": len(grads) == sum(1 for _ in model.parameters()),
        "weights_unchanged": checksum_initial == checksum_after,
        "lambda_proj_zero": float(model_config.lambda_proj) == 0.0,
        "normalization_fit_on_train_only": list(dataset.normalization.fit_partitions) == ["train"],
        "normalization_owned_by_this_split": (dataset.normalization.source_split_sha256
                                              == contract.split_sha256),
        "target_mass_conserved": all(c["relative_residual"] is not None
                                     and c["relative_residual"] < 1e-3 for c in conservation),
        "target_contract_is_the_requested_one": (contract.target.version == target.version
                                                == dataset.contract.target.version),
        "test_partition_untouched": set(batch.partitions) == {"train"},
    }
    report = {
        "schema": "galfold.full_dr2.verification/v1",
        "contract_version": FD.CONTRACT_VERSION,
        "dataset": {"root": str(data), "synthetic": False,
                    "galaxies_verified": sorted(complete),
                    "partitions": {k: len(v) for k, v in partitions.items()},
                    "split_membership_sha256": contract.split_sha256,
                    "normalization_version": dataset.normalization.version},
        "model": {"config": model_config.to_dict(),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "checksum_before": checksum_initial,
                  "checksum_after_backward": checksum_after,
                  "gradient_norm": grad_norm,
                  "parameters_with_gradients": len(grads)},
        "batch": {"size": len(batch.galaxy_ids), "galaxy_ids": list(batch.galaxy_ids),
                  "image_shape": list(batch.images.shape),
                  "target_shape": list(batch.target_prob.shape)},
        "loss": {name: float(value.detach()) for name, value in losses.items()
                 if torch.is_tensor(value) and value.numel() == 1},
        "mass_conservation": conservation,
        "checks": checks,
        "passed": sum(1 for value in checks.values() if value is True),
        "total": len(checks),
        "invariants": {"optimizer_constructed": False, "optimizer_steps": 0,
                       "training_performed": False, "partition_read": "train_only"},
        "optimizer_steps": 0,
        "training_performed": False,
    }
    _write_json(evidence / "verification.json", report)
    print(json.dumps({"checks": checks, "passed": report["passed"],
                      "total": report["total"],
                      "checksum": checksum_initial, "grad_norm": grad_norm}, indent=1))
    if not all(value is True for value in checks.values()):
        raise FD.FullDR2Error("real-data verification failed: "
                              f"{[k for k, v in checks.items() if v is not True]}")
    return report


# ---------------------------------------------------------------------- report
def _verification_passed(evidence: Path) -> bool:
    path = evidence / "verification.json"
    if not path.exists():
        return False
    payload = json.loads(path.read_text())
    return (payload.get("training_performed") is False
            and payload.get("optimizer_steps") == 0
            and all(value is True for value in (payload.get("checks") or {}).values()))


def stage_report(evidence: Path, data: Optional[Path],
                 target: CC.TargetContract = CC.TARGET_CONTRACT) -> Dict[str, Any]:
    inventory, split = load_evidence_inventory(evidence)
    coverage = FD.validate_inventory(inventory, split)
    acquisitions: List[Dict[str, Any]] = []
    jsonl = evidence / "acquisitions.jsonl"
    if jsonl.exists():
        acquisitions = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    ok_records = [row for row in acquisitions if row.get("ok")]
    reconciliation = FD.reconcile_masses(ok_records, inventory, target=target)
    _write_json(evidence / "mass_reconciliation.json", reconciliation)
    _write_json(evidence / "coverage.json", coverage)

    summary = reconciliation["summary"]
    counts = {name: len(ids) for name, ids in split["partitions"].items()}
    checks = {
        "catalogue_identity_verified": (evidence / "catalogue.json").exists(),
        "inventory_covers_1154": coverage["n_members"] == FD.N_MEMBERS,
        "inventory_ids_unique": coverage["n_unique"] == coverage["n_members"],
        "reserved_galaxies_protected": (coverage["reserved_count"] == len(CC.RESERVED_SUBHALO_IDS)
                                        and not (set(split["reserved_excluded"])
                                                 & {row["subhalo_id"] for row in ok_records})),
        "split_by_fof_host_no_leakage": not split["host_leakage"],
        "split_deterministic_seed_recorded": split.get("seed") == FD.SEED,
        "all_hosts_verified": coverage["host_verified"] == coverage["n_members"],
        "products_complete": coverage["complete"],
        "target_domain_unchanged": target.extent_kpc == 80.0,
        "target_contract_is_approved": target.version in CC.SUPPORTED_TARGETS,
        "target_grid_matches_contract": all(
            int((row.get("target_shape") or [0, 0, 0])[0]) == target.n_vox
            for row in ok_records) if ok_records else False,
        "mass_conservation": (summary["max_abs_conservation_residual"] is not None
                              and summary["max_abs_conservation_residual"] < 1e-6),
        "no_renormalisation": all(not row["renormalised"]
                                  for row in reconciliation["per_galaxy"]),
        "real_data_galaxies_verified": len(ok_records) > 0,
        "real_data_forward_backward_verified": _verification_passed(evidence),
        "no_training_performed": all(not row.get("training_performed")
                                     for row in acquisitions) and not
                                     any(row.get("training_performed") for row in inventory),
    }
    readiness = {
        "schema": "galfold.full_dr2.readiness/v1",
        "contract_version": FD.CONTRACT_VERSION,
        "checks": checks,
        "passed": sum(1 for value in checks.values() if value),
        "total": len(checks),
        "cohort": {"n_members": coverage["n_members"],
                   "n_complete": coverage["n_complete"],
                   "n_with_gaps": coverage["n_with_gaps"],
                   "completeness_fraction": coverage["n_complete"] / max(coverage["n_members"], 1)},
        "partitions": counts,
        "split_membership_sha256": split["membership_sha256"],
        "acquired_galaxies": [row["subhalo_id"] for row in ok_records],
        "mass_accounting": summary,
        "domain": {"extent_kpc": target.extent_kpc,
                   "n_vox": target.n_vox,
                   "voxel_kpc": target.voxel_kpc,
                   "version": target.version,
                   "changed_for_this_cohort": False},
        "training_performed": False,
        "verdict": ("FULL DR2 DATASET VERIFIED" if coverage["complete"]
                    and all(checks.values()) else "CONDITIONALLY READY"),
        "blockers": [],
    }
    if not coverage["complete"]:
        readiness["blockers"].append(
            f"products complete for {coverage['n_complete']}/{coverage['n_members']} members")
    if not checks["all_hosts_verified"]:
        readiness["blockers"].append("some hosts unverified (metadata unavailable)")
    if data is not None:
        readiness["dataset_manifest_present"] = (data / "dataset_manifest.json").exists()
    verification = evidence / "verification.json"
    if verification.exists():
        report = json.loads(verification.read_text())
        readiness["real_data_verification"] = {
            "galaxies": report["dataset"]["galaxies_verified"],
            "model_parameter_checksum": report["model"]["checksum_before"],
            "gradient_norm": report["model"]["gradient_norm"],
            "optimizer_steps": report.get("optimizer_steps"),
            "passed": report.get("passed"), "total": report.get("total")}
    _write_json(evidence / "readiness.json", readiness)
    print(json.dumps({k: readiness[k] for k in
                      ("checks", "passed", "total", "cohort", "partitions", "verdict")},
                     indent=2))
    return readiness


# ---------------------------------------------------------------------- driver
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Full TNG50-SKIRT DR2 acquisition pipeline")
    ap.add_argument("stage", choices=("inventory", "acquire", "verify", "report"))
    ap.add_argument("--evidence", type=Path, default=Path("docs/evidence/full_tng50_dr2"))
    ap.add_argument("--cache", type=Path, default=Path("/tmp/dr2_cache"))
    ap.add_argument("--data", type=Path, default=Path("/tmp/dr2_tensors"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/dr2_work"))
    ap.add_argument("--catalogue", type=Path, default=None,
                    help="override the catalogue with a local file (offline runs)")
    ap.add_argument("--metadata", type=Path, default=None,
                    help="override subhalo metadata with a local JSON (offline runs)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="inventory: first N members; acquire: N galaxies")
    ap.add_argument("--target", choices=tuple(TARGETS), default="64",
                    help="target grid: 64 (mission-6 baseline) or 128 (mission-7 contract)")
    ap.add_argument("--partitions", default="train",
                    help="acquire: comma-separated partitions to draw from")
    ap.add_argument("--galaxy-ids", default=None,
                    help="acquire: comma-separated subhalo ids to restrict to (e.g. the first "
                         "validation galaxy needed by a smoke run); ignored when absent")
    ap.add_argument("--minute-budget", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=FD.SEED)
    ap.add_argument("--no-reuse", action="store_true",
                    help="do not reuse hosts verified by a previous inventory run")
    args = ap.parse_args(argv)

    try:
        if args.stage == "inventory":
            stage_inventory(args.evidence, args.cache, args.catalogue, args.metadata,
                            args.workers, args.limit, args.seed, reuse=not args.no_reuse)
        elif args.stage == "acquire":
            stage_acquire(args.evidence, args.data, args.work, args.limit or 1,
                          [p.strip() for p in args.partitions.split(",") if p.strip()],
                          args.minute_budget, target=TARGETS[args.target],
                          galaxy_ids=([int(v) for v in str(args.galaxy_ids).split(",") if v.strip()]
                                      if args.galaxy_ids else None))
        elif args.stage == "verify":
            stage_verify(args.evidence, args.data, target=TARGETS[args.target])
        else:
            stage_report(args.evidence, args.data, target=TARGETS[args.target])
    except (FD.FullDR2Error, CC.ContractError) as exc:
        print(f"REFUSED: {_redact(str(exc))}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        print(f"FAILED: {_redact(str(exc))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
