import numpy as np
import pytest

from galfold.schema import (
    CanonicalParticleCatalog,
    CosmologyMetadata,
    Provenance,
)
from galfold.splits import (
    GalaxyIdentity,
    TemporalGroupingPolicy,
    assert_no_identity_overlap,
    assign_splits,
    split_for_identity,
)


def catalog(**overrides):
    values = {
        "coordinates_physical_kpc": np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
        "masses_msun": np.array([2.0, 3.0]),
        "particle_type": "PartType4",
        "provenance": Provenance(
            simulation="TNG50-1",
            run="TNG50-1",
            snapshot=99,
            subhalo_id=503987,
            source_uri="canonical.h5",
            source_sha256="a" * 64,
            source_coordinate_units="physical_kpc",
            source_mass_units="Msun",
            coordinate_origin="subhalo center",
            centering_method="catalog center",
            cosmology=CosmologyMetadata(1.0, 0.0, 0.6774),
        ),
        "particle_ids": np.array([10, 11]),
    }
    values.update(overrides)
    return CanonicalParticleCatalog(**values)


def test_canonical_catalog_validates_units_provenance_and_particle_alignment():
    value = catalog()
    value.validate()
    assert value.particle_count == 2
    assert value.total_mass_msun == 5.0


@pytest.mark.parametrize(
    "coordinates,masses",
    [
        (np.zeros((2, 2)), np.ones(2)),
        (np.zeros((2, 3)), np.ones(1)),
        (np.array([[np.nan, 0.0, 0.0]]), np.ones(1)),
        (np.zeros((1, 3)), np.array([0.0])),
    ],
)
def test_catalog_rejects_invalid_shapes_and_values(coordinates, masses):
    value = catalog(coordinates_physical_kpc=coordinates, masses_msun=masses, particle_ids=None)
    with pytest.raises(ValueError):
        value.validate()


def test_catalog_rejects_inconsistent_cosmology_and_ambiguous_units():
    value = catalog(provenance=Provenance(
        simulation="TNG50-1", run="TNG50-1", snapshot=99, subhalo_id=503987,
        source_uri="canonical.h5", source_sha256="a" * 64,
        source_coordinate_units="kpc", source_mass_units="Msun",
        coordinate_origin="center", centering_method="catalog",
        cosmology=CosmologyMetadata(0.5, 0.0, 0.6774),
    ))
    with pytest.raises(ValueError):
        value.validate()


def test_galaxy_assignments_are_repeatable_row_order_independent_and_views_inherit():
    identities = [
        GalaxyIdentity("TNG", "TNG50-1", 99, i, f"subhalo-{i}")
        for i in range(100)
    ]
    first = assign_splits(identities, seed=123)
    second = assign_splits(reversed(identities), seed=123)
    assert first.assignments == second.assignments
    assert split_for_identity(identities[0], first) == first.assignments[
        "TNG|TNG50-1|subhalo-0"
    ]
    assert first.version == "1.0.0"
    assert first.seed == 123


def test_lineage_policy_keeps_snapshots_together_and_snapshot_policy_is_explicit():
    identities = [
        GalaxyIdentity("TNG", "TNG50-1", 50, 10, "lineage-10"),
        GalaxyIdentity("TNG", "TNG50-1", 99, 22, "lineage-10"),
    ]
    manifest = assign_splits(identities, seed=7)
    assert len(manifest.assignments) == 1
    assert manifest.temporal_grouping_policy == TemporalGroupingPolicy.OBJECT_LINEAGE
    independent = assign_splits(
        identities, seed=7,
        temporal_grouping_policy=TemporalGroupingPolicy.SNAPSHOT_OBJECT,
    )
    assert len(independent.assignments) == 2


def test_split_overlap_assertion_rejects_identity_leakage():
    assert_no_identity_overlap({"train": ["a"], "validation": ["b"], "test": ["c"]})
    with pytest.raises(ValueError, match="appears in both"):
        assert_no_identity_overlap({"train": ["a"], "validation": ["a"], "test": []})


def test_manifest_rejects_invalid_split_fractions():
    with pytest.raises(ValueError, match="sum to one"):
        assign_splits([], seed=1, fractions={"train": 0.7, "validation": 0.2, "test": 0.2})


@pytest.mark.parametrize(
    "fractions",
    [
        {"train": float("nan"), "validation": 0.0, "test": 1.0},
        {"train": 0.8, "validation": float("inf"), "test": 0.2},
        {"train": 1.0, "validation": 0.0, "test": float("-inf")},
    ],
)
def test_split_assignment_rejects_nonfinite_fractions(fractions):
    with pytest.raises(ValueError, match="finite"):
        assign_splits([], seed=1, fractions=fractions)
