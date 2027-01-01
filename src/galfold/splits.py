"""Deterministic leakage-safe dataset assignment at galaxy identity level."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
from typing import Iterable, Mapping


class TemporalGroupingPolicy(str, Enum):
    """How snapshots of an evolving object are grouped.

    OBJECT_LINEAGE requires `group_id` to identify the same physical object
    across snapshots. SNAPSHOT_OBJECT treats each (snapshot, object) pair as a
    distinct group and is unsuitable for temporal generalization claims.
    """

    OBJECT_LINEAGE = "object_lineage"
    SNAPSHOT_OBJECT = "snapshot_object"


@dataclass(frozen=True, order=True)
class GalaxyIdentity:
    simulation: str
    run: str
    snapshot: int
    subhalo_id: int
    group_id: str

    def validate(self) -> None:
        if not self.simulation or not self.run or not self.group_id:
            raise ValueError("simulation, run, and stable group_id are required.")
        if self.snapshot < 0 or self.subhalo_id < 0:
            raise ValueError("snapshot and subhalo_id must be non-negative.")


@dataclass(frozen=True)
class SplitManifest:
    assignments: Mapping[str, str]
    seed: int
    version: str
    fractions: Mapping[str, float]
    temporal_grouping_policy: TemporalGroupingPolicy

    def validate(self) -> None:
        required = {"train", "validation", "test"}
        if set(self.fractions) != required or set(self.assignments.values()) - required:
            raise ValueError("Manifest requires train/validation/test split names.")
        fraction_values = [float(value) for value in self.fractions.values()]
        if not all(math.isfinite(value) for value in fraction_values):
            raise ValueError("Split fractions must be finite.")
        if any(value < 0 for value in fraction_values) or abs(sum(fraction_values) - 1.0) > 1e-12:
            raise ValueError("Split fractions must be non-negative and sum to one.")
        if not self.version:
            raise ValueError("Manifest version must be non-empty.")


def _group_key(identity: GalaxyIdentity, policy: TemporalGroupingPolicy) -> str:
    identity.validate()
    parts = [identity.simulation, identity.run, identity.group_id]
    if policy == TemporalGroupingPolicy.SNAPSHOT_OBJECT:
        parts.append(str(identity.snapshot))
    return "|".join(parts)


def split_counts(n_groups: int, fractions: Mapping[str, float]) -> dict[str, int]:
    """Exact per-split group counts for ``n_groups`` groups (sum equals ``n_groups``).

    ``train`` and ``validation`` are rounded to the nearest integer of their
    fractions; ``test`` receives the remainder so the counts always sum to the
    number of groups (for 1,000 groups and 0.8/0.1/0.1 this is exactly
    800/100/100).
    """
    n_train = int(round(float(fractions["train"]) * n_groups))
    n_validation = int(round(float(fractions["validation"]) * n_groups))
    n_train = min(max(n_train, 0), n_groups)
    n_validation = min(max(n_validation, 0), n_groups - n_train)
    return {"train": n_train, "validation": n_validation, "test": n_groups - n_train - n_validation}


def assign_splits(
    identities: Iterable[GalaxyIdentity],
    *,
    seed: int,
    fractions: Mapping[str, float] | None = None,
    version: str = "1.0.0",
    temporal_grouping_policy: TemporalGroupingPolicy = TemporalGroupingPolicy.OBJECT_LINEAGE,
    exact_counts: bool = False,
) -> SplitManifest:
    """Assign stable galaxy groups deterministically, independent of row order.

    Default (``exact_counts=False``): every group key is hashed with the seed
    and assigned by threshold, so split sizes follow a binomial fluctuation
    around the requested fractions.

    ``exact_counts=True``: the same per-key hash values are *ranked* and the
    groups with the smallest hashes fill ``train`` up to exactly
    ``round(f_train * n)``, the next ones fill ``validation`` and the rest fill
    ``test``. The assignment is still a pure function of ``(seed, group_key)``
    (galaxy identity), deterministic, order-independent and leakage-free, but
    the split sizes are exact — required when a run must train on exactly
    800 / validate on 100 / test on 100 galaxies. For a given seed the ranking
    is a total order on keys, so ties across different keys cannot occur in
    practice; the key itself breaks them deterministically.
    """
    if fractions is None:
        fractions = {"train": 0.8, "validation": 0.1, "test": 0.1}
    normalized = {key: float(value) for key, value in fractions.items()}
    if set(normalized) != {"train", "validation", "test"}:
        raise ValueError("fractions must define exactly train, validation, and test.")
    fraction_values = list(normalized.values())
    if not all(math.isfinite(value) for value in fraction_values):
        raise ValueError("Split fractions must be finite.")
    if any(value < 0 for value in fraction_values) or abs(sum(fraction_values) - 1.0) > 1e-12:
        raise ValueError("Split fractions must be non-negative and sum to one.")

    ids = list(identities)
    for identity in ids:
        identity.validate()
    keys: dict[str, tuple[str, str, int]] = {}
    for identity in ids:
        key = _group_key(identity, temporal_grouping_policy)
        pair = (identity.simulation, identity.run, identity.snapshot)
        if key in keys and keys[key] != pair and temporal_grouping_policy == TemporalGroupingPolicy.SNAPSHOT_OBJECT:
            raise ValueError("Conflicting identity data for snapshot-scoped group.")
        keys[key] = pair

    def hash_value(key: str) -> int:
        return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()[:8], "big")

    assignments: dict[str, str] = {}
    if exact_counts:
        counts = split_counts(len(keys), normalized)
        ordered = sorted(keys, key=lambda key: (hash_value(key), key))
        boundaries = (counts["train"], counts["train"] + counts["validation"])
        for rank, key in enumerate(ordered):
            split = ("train" if rank < boundaries[0]
                     else "validation" if rank < boundaries[1] else "test")
            assignments[key] = split
    else:
        thresholds = (normalized["train"], normalized["train"] + normalized["validation"])
        for key in sorted(keys):
            value = hash_value(key) / 2**64
            split = "train" if value < thresholds[0] else "validation" if value < thresholds[1] else "test"
            assignments[key] = split
    manifest = SplitManifest(assignments, int(seed), version, normalized, temporal_grouping_policy)
    manifest.validate()
    return manifest


def split_for_identity(identity: GalaxyIdentity, manifest: SplitManifest) -> str:
    """Resolve a derived sample's split from its parent galaxy identity."""
    key = _group_key(identity, manifest.temporal_grouping_policy)
    try:
        return manifest.assignments[key]
    except KeyError as exc:
        raise KeyError(f"Galaxy group {key!r} is absent from the split manifest.") from exc


def assert_no_identity_overlap(manifests: Mapping[str, Iterable[str]]) -> None:
    """Raise if any stable galaxy group appears in more than one split."""
    owners: dict[str, str] = {}
    for split, groups in manifests.items():
        for group in groups:
            previous = owners.setdefault(group, split)
            if previous != split:
                raise ValueError(f"Galaxy identity {group!r} appears in both {previous!r} and {split!r}.")
