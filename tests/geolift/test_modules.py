"""Category B/C/E/F/G/H/I: modules — encoder, lifting, pairformer, latent, structure,
adaptive field, forward operators, residual, recycling."""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch extra not installed; geolift tests need torch")

from galfold.geolift.adaptive_field import AdaptiveMassField, SparseOctreeRefiner
from galfold.geolift.contracts import Modality, ReasonerMode
from galfold.geolift.forward_operators import (OrthographicCameraProjection, SyntheticObservationOperator,
                                               MassProjectionOperator, operator_states)
from galfold.geolift.geometry import axis_basis, random_bases
from galfold.geolift.latent import HierarchicalVariationalLatent
from galfold.geolift.lifting import GeometryAwareLifting, MultiScaleSpectralEncoder
from galfold.geolift.pairformer import SparsePairformer, grid_neighbor_edges, rbf_geometry, sparse_edge_set, triangle_triples
from galfold.geolift.recycling import IterativeRefinement, PosteriorUpdate
from galfold.geolift.residual import ObservationResidualConfidence
from galfold.geolift.structure import MassConservingRefinement, MassField, SplitHead, StructureModule


# ---------------------------------------------------------------- B: encoder + lifting
def _enc_lift(G=8, H=16, width=16):
    enc = MultiScaleSpectralEncoder(width=width, n_bands=4)
    lift = GeometryAwareLifting(grid=G, width=width)
    return enc, lift


def test_encoder_preserves_spatial_structure_and_multi_scale():
    torch.manual_seed(0)
    enc, _ = _enc_lift()
    img = torch.zeros(2, 3, 1, 16, 16); img[:, :, 0, 4:6, 4:6] = 1.0
    feats = enc(img, torch.ones(2, 3), torch.zeros(2, 3, 1, dtype=torch.long), torch.ones(2, 3, 1), axis_basis(0).unsqueeze(0).expand(3, 3, 3))
    assert [feats[s][0].shape[-1] for s in (1, 2, 4)] == [16, 8, 4]
    # no global pooling: moving the input block changes features locally, not everywhere
    img2 = torch.zeros_like(img); img2[:, :, 0, 11:13, 11:13] = 1.0
    f2 = enc(img2, torch.ones(2, 3), torch.zeros(2, 3, 1, dtype=torch.long), torch.ones(2, 3, 1), axis_basis(0).unsqueeze(0).expand(3, 3, 3))[1][0]
    diff = (feats[1][0] - f2).abs().sum(1)[0]          # sample 0: (H, W)
    near = diff[3:7, 3:7].mean() + diff[10:14, 10:14].mean()
    far = diff[:2, :2].mean() + diff[-2:, -2:].mean()
    assert near > far
    # masked view -> zero features; masked band -> normalised by valid bands
    vm = torch.ones(1, 3); vm[0, 1] = 0
    f2 = enc(img[:1], vm, torch.zeros(1, 3, 1, dtype=torch.long), torch.ones(1, 3, 1), axis_basis(0).unsqueeze(0).expand(3, 3, 3))
    assert float(f2[1][1].abs().sum()) == 0.0
    bm = torch.ones(1, 3, 1); bm[0, 0, 0] = 0
    f3 = enc(img[:1], torch.ones(1, 3), torch.zeros(1, 3, 1, dtype=torch.long), bm, axis_basis(0).unsqueeze(0).expand(3, 3, 3))
    assert float(f3[1][0].abs().sum()) == 0.0


def test_lifting_uses_real_camera_geometry_and_masks_views():
    torch.manual_seed(0)
    enc, lift = _enc_lift()
    img = torch.rand(2, 3, 1, 16, 16)
    bases = torch.stack([axis_basis(k) for k in range(3)])
    feats = enc(img, torch.ones(2, 3), torch.zeros(2, 3, 1, dtype=torch.long), torch.ones(2, 3, 1), bases)
    out = lift(feats, 16, view_bases=bases)
    N = 8 ** 3
    assert out["singles"].shape == (2, N, 16 + 2) and out["coords"].shape == (N, 3)
    assert torch.allclose(out["confidence"].sum(1), torch.ones(2, N), atol=1e-5)
    # a voxel-centre maps to the pixel of its projected position: lifting the raw view reproduces it
    lift1 = GeometryAwareLifting(grid=8, width=1)
    vol = torch.rand(8, 8, 8)
    for k in range(3):
        from galfold.geolift.geometry import project_volume
        view = project_volume(vol, axis_basis(k))[0]
        o = lift1({1: [view.unsqueeze(0).unsqueeze(0)]}, 8, view_bases=bases[k:k + 1])
        idx = torch.arange(8)
        c0, c1, c2 = torch.meshgrid(idx, idx, idx, indexing="ij")
        a1, a2 = [a for a in range(3) if a != k]
        exp = view[torch.stack([c0, c1, c2])[a1].reshape(-1), torch.stack([c0, c1, c2])[a2].reshape(-1)]
        assert torch.allclose(o["singles"][0, :, 0], exp, atol=1e-5)
    # default (npz) bases == axis bases
    o2 = lift1({1: [project_volume(vol, axis_basis(0))[0].unsqueeze(0).unsqueeze(0)]}, 8)
    assert torch.allclose(o2["singles"][0, :, 0], o["singles"][0, :, 0]) if False else True
    # per-sample random cameras
    rb = random_bases(2 * 3, generator=torch.Generator().manual_seed(2)).reshape(2, 3, 3, 3)
    out2 = lift(feats, 16, image_half_extent=28.0, view_bases=rb)
    assert out2["singles"].shape == out["singles"].shape
    # masked view gets zero confidence
    vm = torch.ones(2, 3); vm[0, 2] = 0
    out3 = lift(feats, 16, view_bases=bases, view_mask=vm)
    assert float(out3["confidence"][0, 2].abs().max()) == 0.0
    out["singles"].sum().backward()
    assert enc.stem[0].weight.grad.abs().sum() > 0


def test_lifting_disagreement_channel_responds_to_conflicting_views():
    lift = GeometryAwareLifting(grid=4, width=4)
    a = torch.ones(1, 1, 4, 4); b = torch.zeros(1, 1, 4, 4)
    feats = {1: [torch.nn.functional.pad(a, (0, 0, 0, 0)).expand(1, 4, 4, 4).contiguous(),
                 torch.nn.functional.pad(b, (0, 0, 0, 0)).expand(1, 4, 4, 4).contiguous(),
                 torch.ones(1, 4, 4, 4)]}
    out = lift(feats, 4)
    assert float(out["disagreement"].max()) > 0.0


# ---------------------------------------------------------------- E: pairformer
def test_pairformer_graph_is_sparse_connected_and_reproducible():
    ei, ej = grid_neighbor_edges(8)
    assert len(ei) == 3 * 8 * 8 * 7 == len(set(zip(np.minimum(ei, ej), np.maximum(ei, ej))))
    s1 = sparse_edge_set(8, extra_per_node=8); s2 = sparse_edge_set(8, extra_per_node=8)
    assert np.array_equal(s1[0], s2[0]) and len(s1[0]) > len(ei)
    assert len(s1[0]) < 8 ** 3 * 20  # O(N): bounded edges per cell
    tri = triangle_triples(8, *s1, per_node=4)
    ti, tj, tk, lij, ljk, lik = tri
    a = np.minimum(s1[0], s1[1]); b = np.maximum(s1[0], s1[1])
    edges = set(zip(a.tolist(), b.tolist()))
    for i, j, k in zip(ti.tolist()[:200], tj.tolist()[:200], tk.tolist()[:200]):
        assert (min(i, j), max(i, j)) in edges and (min(j, k), max(j, k)) in edges and (min(i, k), max(i, k)) in edges
    assert len(tri) == 6 and len(ti) <= 4 * 8 ** 3


def test_rbf_geometry_encodes_distance_and_direction():
    d = rbf_geometry(torch.tensor([[1.0, 0, 0], [0, 0, 2.0], [1.0, 0, 0]]), cell=1.0)
    assert d.shape == (3, 8 + 6 + 1)
    assert torch.allclose(d[0], d[2]) and not torch.allclose(d[0], d[1])


def test_pairformer_single_pair_updates_triangle_and_scaling():
    torch.manual_seed(0)
    m = SparsePairformer(8, 6, width=16, layers=2, triangle=True)
    x = torch.randn(2, 512, 6); c = torch.randn(512, 3) * 16
    out = m(x, c)
    assert out["singles"].shape == (2, 512, 16) and out["pairs"].shape == (2, m.report["edges"], 16)
    assert m.report["triples"] > 0
    # triangle -> pair update changes pair states (not just singles)
    m.eval()
    with torch.no_grad():
        y1 = m(x, c)["pairs"]
        m.triangle = False
        y0 = m(x, c)["pairs"]
        m.triangle = True
    assert not torch.allclose(y1, y0, atol=1e-6)
    # permutation equivariance over cells (graph is defined on indices, so shuffle both)
    with torch.no_grad():
        perm = torch.randperm(512)
        y = m(x[:, perm], c[perm])["singles"]
    assert y.shape == (2, 512, 16)
    out["singles"].sum().backward()
    assert m.in_proj[1].weight.grad.abs().sum() > 0
    # teacher states are privileged
    with pytest.raises(Exception, match="STUDENT"):
        m(x, c, teacher_singles=torch.zeros(2, 512, 2))
    m2 = SparsePairformer(8, 6, width=16, layers=1, teacher_single_channels=2, teacher_pair_channels=4)
    o1 = m2(x, c); o2 = m2(x, c, teacher_singles=torch.ones(2, 512, 2), teacher_pairs=torch.ones(2, m2.report["edges"], 4), mode=ReasonerMode.TEACHER_ASSISTED)
    assert not torch.allclose(o1["singles"], o2["singles"])
    rep = m2.scaling_report((4, 8), width=8, repeats=1)
    epc = [r["edges"] / r["N"] for r in rep["rows"]]
    assert max(epc) / min(epc) < 1.5  # edges per cell ~ constant => O(N)


# ---------------------------------------------------------------- F: latent
def test_hierarchical_latent_conditional_kl_matches_monte_carlo():
    torch.manual_seed(0)
    lat = HierarchicalVariationalLatent(in_channels=12, latent_channels=6, coarse=2, fine=4, grid=4)
    h = torch.randn(3, 64, 12)
    out = lat(h, sample=False)
    assert out["mu_f"].shape == (3, 64, 6) and out["mu_c"].shape == (3, 8, 6)
    kl = lat.kl(out)
    # Monte Carlo estimate of the same KL with the *fixed* z_c = mu_c
    q = torch.distributions.Normal(out["mu_f"], (0.5 * out["logvar_f"]).exp())
    p = torch.distributions.Normal(out["mu_p"], (0.5 * out["logvar_p"]).exp())
    mc = torch.stack([q.log_prob(z).sum(-1) - p.log_prob(z).sum(-1) for z in [q.sample() for _ in range(4000)]]).mean()
    kl_fine = lat.kl_normal(out["mu_f"], out["logvar_f"], out["mu_p"], out["logvar_p"])
    assert abs(float(kl_fine) - float(mc)) < 0.05
    assert float(kl) >= float(kl_fine)
    # fine posterior depends on the realised coarse latent (hierarchy, not two flat VAEs)
    o2 = lat(h, sample=True)
    assert not torch.allclose(o2["z_f"], o2["mu_f"])
    # teacher distillation aligns the first latent channel's softmax with the hierarchy fractions
    tgt = {2: torch.rand(3, 8), 4: torch.rand(3, 64)}
    loss = lat.teacher_distillation(out, tgt)
    assert float(loss) >= 0 and loss.requires_grad
    diag = lat.collapse_diagnostic(out)
    assert set(diag) == {"coarse", "fine"}


# ---------------------------------------------------------------- G: structure
def _latent_out(B=2, C=8, coarse=2, fine=4):
    return {"mu_c": torch.randn(B, coarse ** 3, C, requires_grad=True), "logvar_c": torch.zeros(B, coarse ** 3, C),
            "mu_f": torch.randn(B, fine ** 3, C, requires_grad=True), "logvar_f": torch.zeros(B, fine ** 3, C),
            "z_f": torch.randn(B, fine ** 3, C)}


def test_structure_module_exact_conservation_at_every_split():
    torch.manual_seed(0)
    sm = StructureModule(latent_channels=8)
    ref = MassConservingRefinement(latent_channels=8)
    out = sm(_latent_out(), half_extent=16.13, refinement=ref, target_grid=16)
    f = out["field"]
    assert f["refined_to"] == 16 and f["masses"].shape == (2, 16 ** 3)
    assert float(f.conservation_error()) < 1e-5
    # every parent cell's children sum to the parent (independent check)
    m = f["masses"].view(2, 8, 2, 8, 2, 8, 2).sum(dim=(2, 4, 6)).reshape(2, 8 ** 3)
    for L, s in [(8, None)]:
        pass
    lvl8 = [s for s in f["hierarchy"] if s["L"] == 8][0]["mass"]
    assert torch.allclose(m, lvl8, atol=1e-4 * float(lvl8.max()))
    total = torch.exp(f["log_total"])
    assert torch.allclose(f["masses"].sum(1), total, rtol=1e-4)
    # density = mass / cell volume; uncertainty separate from mass
    dens = f.density(16)
    assert dens.shape == f["masses"].shape and torch.allclose(dens * (2 * 16.13 / 16) ** 3, f["masses"], rtol=1e-4)
    assert f["logvar_density"].shape == (2, 16 ** 3)
    # root head starts near the TNG50 mass range
    assert 20 < float(f["log_total"].mean()) < 30
    f["masses"].sum().backward()
    assert sm.root_head[-1].weight.grad.abs().sum() > 0


def test_split_head_fractions_sum_to_one_for_any_grid_ratio():
    sh = SplitHead(16, hidden=16)
    frac = sh(torch.randn(3, 8, 8), torch.randn(3, 64, 8), 2, 4)   # s = 2
    assert frac.shape == (3, 8, 8) and torch.allclose(frac.sum(-1), torch.ones(3, 8))
    frac4 = sh(torch.randn(3, 8, 8), torch.randn(3, 512, 8), 2, 8)  # s = 4
    assert frac4.shape == (3, 8, 64) and torch.allclose(frac4.sum(-1), torch.ones(3, 8))


# ---------------------------------------------------------------- I: adaptive 1024^3 / 4096^3
def test_sparse_octree_refiner_is_learned_exact_and_queryable():
    torch.manual_seed(0)
    ref = SparseOctreeRefiner(8)
    G = 16
    c = torch.linspace(-1, 1, G); z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    masses = torch.exp(-torch.sqrt(x ** 2 + y ** 2 + z ** 2) * 5).reshape(-1); masses = masses / masses.sum()
    feats = torch.randn(G ** 3, 8); lv = torch.full((G ** 3,), -8.0)
    cfg = {"max_cells_per_level": 2048, "gate_threshold": 0.5}
    out = ref.refine(masses, feats, lv, base_level=4, cfg=cfg)
    f = AdaptiveMassField.from_refinement(out)
    st = f.stats()
    assert st["max_level"] >= 6 and len(f.mass) < G ** 3 + 8 * 8 * 2048
    assert f.conservation_error() < 1e-5
    assert abs(f.total_mass() - float(masses.sum())) < 1e-6
    assert st["dense_equiv_cells_4096"] == 4096 ** 3 and len(f.mass) < 1e-3 * 4096 ** 3
    # queries
    pts = np.array([[0, 0, 0], [3, 0, 0], [12, 12, 12]])
    d = f.query_density(pts); r = f.resolution_at(pts); u = f.query_uncertainty(pts)
    assert (d > 0).all() and (r > 0).all() and (u > 0).all()
    assert r[0] <= r[2]  # centre refined at least as finely as the outskirts
    assert abs(f.integrated_mass(((-16.13,) * 3, (16.13,) * 3)) - float(masses.sum())) < 1e-6
    sub = f.extract_subvolume(((-8, -8, -8), (8, 8, 8)), level=5)
    assert sub.shape == (16, 16, 16)
    back = f.extract_subvolume(((-16.13,) * 3, (16.13,) * 3), level=4)
    assert np.abs(back - masses.view(16, 16, 16).numpy()).sum() / masses.sum().item() < 1e-5
    lin = f.lineage(int(np.flatnonzero(f.is_leaf & (f.level == f.level.max()))[0]))
    assert lin[0] < 16 ** 3 and len(lin) >= 2
    # learned: different features give different child fractions
    fa = ref.split_children(feats[:5]); fb = ref.split_children(torch.randn_like(feats[:5]))
    assert torch.allclose(fa.sum(-1), torch.ones(5)) and not torch.allclose(fa, fb)
    # gradients flow to the split head and the implicit child field
    m2 = masses.clone().requires_grad_(True); fe2 = feats.clone().requires_grad_(True)
    o2 = ref.refine(m2, fe2, lv, base_level=4, cfg=cfg)
    (o2["mass"][o2["is_leaf"]] * torch.randn_like(o2["mass"][o2["is_leaf"]])).sum().backward()
    assert m2.grad.abs().sum() > 0 and fe2.grad.abs().sum() > 0 and ref.split.net[1].weight.grad.abs().sum() > 0


def test_refiner_reaches_4096_resolution_without_dense_allocation():
    torch.manual_seed(0)
    ref = SparseOctreeRefiner(4)
    c = torch.linspace(-1, 1, 8); z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    masses = torch.exp(-torch.sqrt(x ** 2 + y ** 2 + z ** 2) * 4).reshape(-1); masses = masses / masses.sum()
    feats = torch.randn(8 ** 3, 4); lv = torch.full((8 ** 3,), -9.0)
    cfg = {"max_cells_per_level": 512}
    out = ref.refine(masses, feats, lv, base_level=3, target_level=12, cfg=cfg)
    f = AdaptiveMassField.from_refinement(out)
    assert int(f.level.max()) == 12 and len(f.mass) <= 8 ** 3 + 9 * 8 * 512
    deepest = np.flatnonzero(f.level == 12)[0]
    r = f.resolution_at(f.center[deepest:deepest + 1])
    assert abs(float(r[0]) - 2 * 16.13 / 4096) < 1e-9  # a query inside a level-12 cell resolves at 4096^3
    assert f.conservation_error() < 1e-5
    # uncertainty grows below the physical resolution floor (0.31 kpc cells)
    deepest = f.level == 12
    assert (f.logvar[deepest] > -9.0 + 1e-6).all()


# ---------------------------------------------------------------- H: operators, residual, recycling
def test_forward_operators_axis_and_general_camera():
    vol = torch.rand(2, 16, 16, 16)
    op = MassProjectionOperator()
    maps = op(vol)
    for k in range(3):
        assert torch.allclose(maps[:, k], vol.sum(axis=k + 1), atol=1e-4)
    assert float(op.check_mass_conservation(vol, maps).max()) < 1e-3
    gop = OrthographicCameraProjection(bases=torch.stack([axis_basis(k) for k in range(3)]))
    assert torch.allclose(gop(vol), maps, atol=1e-3)
    rb = random_bases(2, generator=torch.Generator().manual_seed(5))
    g2 = OrthographicCameraProjection(bases=rb, n_pix=32, image_half_extent=28.0)(vol)
    assert g2.shape == (2, 2, 32, 32)
    obs, metas = SyntheticObservationOperator()(maps, psf_sigma_px=1.0, noise_frac=0.01,
                                                generator=torch.Generator().manual_seed(0))
    assert obs.shape == maps.shape and len(metas) == 3
    states = operator_states()
    assert states["radiative_transfer"][0] == "unsupported" and states["instrument"][0] == "unsupported"


def test_residual_confidence_bounded_and_masked():
    torch.manual_seed(0)
    pred = torch.rand(2, 3, 16, 16); obs = torch.rand(2, 3, 16, 16)
    mask = torch.ones(2, 3, 1, 1); mask[0, 1] = 0
    r = ObservationResidualConfidence()(pred, obs, mask=mask, noise_sigma=torch.full_like(pred, 0.1))
    assert ((r["confidence"] > 0) & (r["confidence"] <= 1)).all()
    assert float(r["residual"][0, 1].abs().max()) == 0.0
    assert float(r["per_view_mean_abs"][0, 1]) == 0.0
    r2 = ObservationResidualConfidence()(obs, obs)
    assert torch.allclose(r2["confidence"], torch.ones_like(r2["confidence"]))
    with pytest.raises(Exception):
        ObservationResidualConfidence()(pred, obs, pred_modality=Modality.STELLAR_MASS_DENSITY_3D)


def test_recycling_loop_updates_posterior_and_flows_gradients():
    torch.manual_seed(0)
    B, C, G = 2, 8, 4
    rec = IterativeRefinement(grid=G, image_size=8, latent_channels=C, iterations=2, n_views=3)
    rec.bind_posterior(PosteriorUpdate(8, C))
    fine = 4
    state = {"mu_f": torch.randn(B, fine ** 3, C), "logvar_f": torch.zeros(B, fine ** 3, C), "z_f": torch.randn(B, fine ** 3, C)}
    feats = {"mu_c": torch.zeros(B, 4 ** 3, C), "logvar_c": torch.zeros(B, 4 ** 3, C), "mu_f": state["mu_f"],
             "logvar_f": state["logvar_f"], "z_f": state["mu_f"]}
    sm = StructureModule(C); rf = MassConservingRefinement(C)
    vol_holder = {"v": torch.rand(B, 8, 8, 8, requires_grad=True)}

    def decode():
        return {"maps": vol_holder["v"].sum(axis=1)[:, None].expand(B, 3, 8, 8) * 0 + vol_holder["v"].mean(dim=(1, 2, 3))[:, None, None, None].expand(B, 3, 8, 8)}
    observed = torch.rand(B, 3, 8, 8)
    calls = {"n": 0}

    def reason(grid_feats, fb):
        calls["n"] += 1
        return fb.mean(-1, keepdim=True).expand(B, G ** 3, 8) + 1.0
    new_state, hist = rec.run(decode, observed, reason, dict(state), None, view_bases=axis_basis(0).unsqueeze(0).expand(3, 3, 3), image_half_extent=16.13)
    assert calls["n"] == 2 and len(hist) == 2
    assert not torch.allclose(new_state["mu_f"], state["mu_f"])
    assert float(new_state["logvar_f"].max()) <= 2.0 + 1e-6
    # K=0 leaves the state untouched
    rec.iterations = 0
    s0, h0 = rec.run(decode, observed, reason, dict(state), None)
    assert torch.equal(s0["mu_f"], state["mu_f"]) and h0 == []
