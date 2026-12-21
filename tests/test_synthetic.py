"""Contracts for the synthetic galaxy framework (D-016).

Covers: determinism, physical-shape families, mass accounting across the
projection chain, observation-stage separation, split leakage, and the
input/summary transforms that guard the posterior-vs-prior boundary.
"""

from __future__ import annotations

import numpy as np
import pytest

from galfold.synthetic import (
    FAMILIES,
    SYNTHETIC_UNITS,
    assert_split_disjoint,
    build_dataset,
    input_features,
    make_system,
    observe_numpy,
    project_volume_axes,
    random_rotation,
    split_ids,
    target_summary,
)


def test_random_rotation_is_so3():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = random_rotation(rng)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-12)


def test_make_system_all_families_mass_conserved_and_deterministic():
    for family in FAMILIES:
        a = make_system(np.random.default_rng(42), 16, family)
        b = make_system(np.random.default_rng(42), 16, family)
        np.testing.assert_array_equal(a["volume"], b["volume"])
        vol = a["volume"]
        assert vol.shape == (16, 16, 16)
        assert vol.min() >= 0
        assert vol.sum() == pytest.approx(a["total_mass"], rel=1e-10)
        assert 10.0 <= a["total_mass"] <= 1000.0


def test_project_volume_axes_mass_accounting():
    sys_ = make_system(np.random.default_rng(1), 24, "clumpy")
    views = project_volume_axes(sys_["volume"])
    assert views.shape == (3, 24, 24)
    for v in views:
        assert v.sum() == pytest.approx(sys_["total_mass"], rel=1e-10)


def test_observation_stage_separate_from_intrinsic():
    rng = np.random.default_rng(2)
    surf = rng.random((12, 12)) + 0.2
    observed, meta = observe_numpy(surf, 1.0, 0.0, rng)
    assert meta["quantity"] == "synthetic_observation_of_surface_mass_density"
    assert meta["noise_frac"] == 0.0
    # noise-free observation preserves total signal to border tolerance
    assert observed.sum() == pytest.approx(surf.sum(), rel=1e-2)
    observed_n, meta_n = observe_numpy(surf, 1.0, 0.3, rng)
    assert meta_n["noise_added"] is True
    assert not np.allclose(observed_n, observed)


def test_target_summary_sums_to_one_and_shape():
    frac = np.random.default_rng(3).random((5, 16 ** 3))
    frac /= frac.sum(axis=1, keepdims=True)
    s = target_summary(frac, n=2)
    assert s.shape == (5, 8)
    np.testing.assert_allclose(s.sum(axis=1), 1.0, atol=1e-12)
    with pytest.raises(ValueError):
        target_summary(frac, n=3)  # 16 % 3 != 0


def test_input_features_preserve_absolute_scale():
    small = np.full((4, 4), 1.0)
    large = np.full((4, 4), 100.0)
    f_small = input_features(small, i0=1.0)
    f_large = input_features(large, i0=1.0)
    # max-normalisation would make these identical; fixed-scale must not
    assert not np.allclose(f_small, f_large)
    assert f_large.mean() > f_small.mean()
    # per-image max normalisation equivalence class (the M1.5 defect)
    n_small = small / small.max()
    n_large = large / large.max()
    np.testing.assert_allclose(n_small, n_large)


def test_split_ids_disjoint_complete_deterministic():
    ids = np.arange(40)
    a = split_ids(ids, seed=5)
    b = split_ids(ids, seed=5)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    all_ids = np.concatenate([a[k] for k in ("train", "val", "test")])
    assert sorted(all_ids.tolist()) == ids.tolist()
    assert_split_disjoint(a)
    with pytest.raises(AssertionError, match="leakage"):
        assert_split_disjoint({
            "train": np.array([1, 2]), "val": np.array([2, 3]),
            "test": np.array([4]),
        })


def test_build_dataset_shapes_reproducibility_and_metadata():
    ds1 = build_dataset(n_systems=10, D=16, seed=9, noise_frac=0.1)
    ds2 = build_dataset(n_systems=10, D=16, seed=9, noise_frac=0.1)
    ds3 = build_dataset(n_systems=10, D=16, seed=10, noise_frac=0.1)
    assert ds1["volumes"].shape == (10, 16, 16, 16)
    assert ds1["images"].shape == (10, 3, 16, 16)
    assert ds1["clean_views"].shape == (10, 3, 16, 16)
    np.testing.assert_array_equal(ds1["images"], ds2["images"])
    assert not np.allclose(ds1["images"], ds3["images"])
    assert ds1["units"] == SYNTHETIC_UNITS
    assert ds1["quantity_inputs"].startswith("synthetic_observation")
    assert ds1["quantity_target"] == "intrinsic_stellar_mass_volume"
    np.testing.assert_allclose(ds1["frac"].sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        np.exp(ds1["log_mass"]), ds1["total_mass"], rtol=1e-12
    )
    # every family appears in a large enough draw
    big = build_dataset(n_systems=60, D=16, seed=11)
    assert set(big["families"].tolist()) == set(FAMILIES)


def test_build_dataset_rejects_bad_input():
    with pytest.raises(ValueError):
        build_dataset(n_systems=0)
