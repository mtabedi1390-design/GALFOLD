"""I. Adaptive 1024^3 / 4096^3 field tests: queries, conservation, sparsity."""
import numpy as np
import pytest

from galfold.geolift.adaptive_field import AdaptiveMassField, build_adaptive_field


def _masses(G=32, seed=0, half_extent=16.13):
    rng = np.random.default_rng(seed)
    # concentrated galaxy-like blob: power-law-ish center + noise
    g = np.linspace(-1, 1, G)
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    m = (1.0 / (r + 0.15) ** 2) + rng.uniform(0, 0.05, size=r.shape)
    return (m / m.sum() * 1e10).astype(np.float64)


def test_base_field_construction_and_conservation():
    G = 32
    m = _masses(G)
    f = AdaptiveMassField(m, half_extent=16.13)
    assert f.base_grid == 32
    err = f.conservation_error()
    assert err < 1e-6
    assert np.isclose(f.cells[0].mass, m.sum(), rtol=1e-12)


def test_adaptive_refinement_stays_sparse():
    G = 32
    f = AdaptiveMassField(_masses(G), half_extent=16.13)
    base_cells = len(f.cells)  # 37,449 for the 32^3 base tree
    out = f.refine_adaptive(max_depth=10, mass_threshold=1e-5, max_cells=50000)
    stats = f.stats()
    # refinement actually happened (mass-criterion, traceable)
    assert out["mass"] > 0
    # adaptive total stays bounded and far below any dense 1024^3 = 1.07e9
    assert base_cells < stats["cells"] < 51000
    assert stats["cells"] < (1024 ** 3) / 1000
    assert stats["max_depth"] <= 10
    assert stats["conservation_error"] < 1e-6


def test_local_refine_to_4096_queryable():
    f = AdaptiveMassField(_masses(32), half_extent=16.13)
    box = ((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))
    created = f.local_refine(box, target_level=12)
    assert created > 0
    stats = f.stats()
    # reached depth 12 (4096 per axis) in the refined region, sparsely
    assert stats["max_depth"] >= 12
    assert stats["cells"] < 100000  # vs 4096^3 = 6.9e10 dense cells
    assert stats["conservation_error"] < 1e-6
    # points inside the box resolve at true 4096-per-axis leaf resolution
    pts = np.array([[0.02, 0.01, -0.01], [0.03, -0.03, 0.0]])
    res = f.resolution_at(pts)
    assert np.allclose(res, 1.0 / 4096, rtol=1e-6)
    # outside the box, resolution stays at the base 32^3 grid
    far = f.resolution_at(np.array([[8.0, -8.0, 8.0]]))
    assert np.isclose(far[0], 1.0 / 32, rtol=1e-6)


def test_query_density_and_mass_semantics():
    f = AdaptiveMassField(_masses(32), half_extent=16.13)
    pts = np.random.default_rng(1).uniform(-5, 5, size=(100, 3))
    dens = f.query_density(pts)
    assert (dens >= 0).all() and np.isfinite(dens).all()
    # leaf volume = size^3: density * volume integrates to leaf mass
    leaf = f._leaf_containing(*pts[0])
    c = f.cells[leaf]
    assert np.isclose(f.query_density(pts[0:1])[0], c.mass / c.size ** 3)


def test_integrated_mass_box():
    m = _masses(32)
    f = AdaptiveMassField(m, half_extent=16.13)
    total = f.integrated_mass(((-16.13, -16.13, -16.13),
                               (16.13, 16.13, 16.13)))
    assert np.isclose(total, m.sum(), rtol=1e-9)
    # a tiny central box holds a strictly positive sub-mass
    inner = f.integrated_mass(((-2, -2, -2), (2, 2, 2)))
    assert 0 < inner < m.sum()


def test_resolution_lineage_uncertainty_queries():
    f = AdaptiveMassField(_masses(32), half_extent=16.13,
                          logvar_density=np.full((32, 32, 32), -0.5))
    box = ((-0.06, -0.06, -0.06), (0.06, 0.06, 0.06))
    f.local_refine(box, target_level=12)
    pts = np.array([[0.03, 0.02, -0.01], [-0.03, 0.01, 0.02]])
    res = f.resolution_at(pts)
    assert (res < 1.0 / 32).all()  # finer than the base grid in refined zone
    unc = f.query_uncertainty(pts)
    assert np.isfinite(unc).all()
    # lineage of a deep leaf walks parent-by-parent to the root
    leaf = f._leaf_containing(*pts[0])
    lin = f.lineage(leaf)
    assert lin[0] == 0
    assert len(lin) == f.cells[leaf].depth + 1


def test_extract_subvolume_dense_array():
    f = AdaptiveMassField(_masses(32), half_extent=16.13)
    box = ((-4, -4, -4), (4, 4, 4))
    vol = f.extract_subvolume(box, level=6)
    # the box spans ~8/32.26 of the domain -> ~16 cells per axis at level 6
    assert vol.shape == (16, 16, 16)
    # extraction conserves mass under the leaf-center-in-box convention
    assert np.isclose(vol.sum(), f.integrated_mass(box), rtol=1e-9)
    # whole-domain extraction at level 5 equals the base volume exactly
    whole = f.extract_subvolume(((-16.13, -16.13, -16.13),
                                 (16.13, 16.13, 16.13)), level=5)
    assert whole.shape == (32, 32, 32)
    assert np.isclose(whole.sum(), f.integrated_mass(
        ((-16.13, -16.13, -16.13), (16.13, 16.13, 16.13))), rtol=1e-9)


def test_build_from_torch_massfield():
    torch = pytest.importorskip("torch")
    m = _masses(32)
    field = {"masses": torch.from_numpy(m).reshape(1, 32 ** 3),
             "logvar_density": None, "half_extent": 16.13}
    f = build_adaptive_field(field, base_grid=32)
    assert np.isclose(f.cells[0].mass, m.sum(), rtol=1e-9)


def test_rejects_wrong_base_grid():
    with pytest.raises(ValueError):
        AdaptiveMassField(np.zeros((16, 16, 16)), half_extent=16.13,
                          base_grid=32)


def test_every_refinement_preserves_parent_mass():
    f = AdaptiveMassField(_masses(32), half_extent=16.13)
    f.refine_adaptive(max_depth=8, mass_threshold=1e-4, max_cells=45000)
    f.local_refine(((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1)), target_level=10)
    for c in f.cells:
        if c.children is not None:
            child_sum = sum(f.cells[k].mass for k in c.children)
            assert abs(child_sum - c.mass) < 1e-9 * max(c.mass, 1e-30) + 1e-12
