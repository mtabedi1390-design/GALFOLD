"""E. Sparse Pairformer tests: single/pair updates, graph, triangles, scaling."""
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.contracts import ModalityError, ReasonerMode
from galfold.geolift.pairformer import (
    SparsePairformer, grid_neighbor_edges, grid_triangle_triples,
)

PAIR_CH = 32


def _run(grid=8, width=16, layers=2, in_ch=8, single_ch=None,
         feedback=None, teacher=None, mode=ReasonerMode.STUDENT):
    single_ch = in_ch if single_ch is None else single_ch
    model = SparsePairformer(grid=grid, in_channels=in_ch, width=width,
                             layers=layers)
    B, N = 2, grid ** 3
    singles = torch.randn(B, N, single_ch)
    coords = torch.randn(N, 3)
    out = model(singles, coords, teacher_singles=teacher, feedback=feedback,
                mode=mode)
    return model, out, singles, coords


def test_edge_count_is_sparse_linear():
    for grid in (4, 8, 12):
        ei, ej = grid_neighbor_edges(grid)
        assert len(ei) == 3 * grid * (grid - 1) * grid
        # O(N): edges ~ 3N, never N^2
        assert len(ei) < 4 * grid ** 3
        assert (ej > ei).all()


def test_triangle_legs_resolve_to_real_edges():
    for grid in (4, 6, 8):
        ti, tj, tk, lij, ljk = grid_triangle_triples(grid, per_node=3)
        ei, ej = grid_neighbor_edges(grid)
        # every triangle leg is an actual axis-neighbor edge (graph validity)
        for leg, a, b in ((lij, ti, tj), (ljk, tj, tk)):
            assert np.array_equal(ei[leg], np.minimum(a, b))
            assert np.array_equal(ej[leg], np.maximum(a, b))
        # triangle i != j != k (three distinct cells)
        assert (ti != tj).all() and (tj != tk).all() and (ti != tk).all()


def test_forward_shapes():
    grid = 8
    model, out, _, _ = _run(grid=grid)
    ei, _ = grid_neighbor_edges(grid)
    assert out["singles"].shape == (2, grid ** 3, 16)
    assert out["pairs"].shape == (2, len(ei), PAIR_CH)


def test_single_and_pair_updates_change_state():
    grid = 8
    model, out, singles, coords = _run(grid=grid)
    # output singles differ from the raw projection (single updates happened)
    assert not torch.allclose(out["singles"], model.in_proj(singles))
    # pairs carry nonzero, finite state (pair update path exercised)
    assert float(out["pairs"].abs().sum()) > 0
    assert torch.isfinite(out["pairs"]).all()


def test_teacher_inputs_rejected_in_student_mode():
    with pytest.raises(ModalityError):
        _run(teacher=torch.randn(2, 8 ** 3, 4))


def test_feedback_and_teacher_accepted_in_teacher_mode():
    # in_channels must cover image + teacher + feedback widths (16 = 8+4+4)
    model, out, _, _ = _run(in_ch=16, single_ch=8,
                            teacher=torch.randn(2, 8 ** 3, 4),
                            feedback=torch.randn(2, 8 ** 3, 4),
                            mode=ReasonerMode.TEACHER_ASSISTED)
    assert torch.isfinite(out["singles"]).all()


def test_gradient_flow():
    model, out, singles, coords = _run()
    loss = out["singles"].pow(2).sum() + out["pairs"].pow(2).sum()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_determinism():
    torch.manual_seed(3)
    model = SparsePairformer(grid=6, in_channels=8, width=12, layers=1)
    x = torch.randn(1, 6 ** 3, 8)
    c = torch.randn(6 ** 3, 3)
    with torch.no_grad():
        a = model(x, c)["singles"]
        b = model(x, c)["singles"]
    assert torch.allclose(a, b)


def test_numerical_stability():
    model, out, _, _ = _run(width=8, in_ch=4)
    assert torch.isfinite(out["singles"]).all()
    assert torch.isfinite(out["pairs"]).all()


def test_edge_scaling_sublinear():
    """Edges grow as 3G^2(G-1) ~ O(G^3) = O(N) in cell count (sparse)."""
    for grid in (4, 8, 16):
        ei, _ = grid_neighbor_edges(grid)
        N = grid ** 3
        assert len(ei) < 3.5 * N  # ~3N, never N^2
    small = len(grid_neighbor_edges(4)[0])
    large = len(grid_neighbor_edges(16)[0])
    cells_ratio = (16 ** 3) / (4 ** 3)
    # O(N) growth up to the (G-1)/G boundary factor
    assert (large / small) < cells_ratio * 1.5


def test_efficiency_report_measured():
    grid = 8
    model, out, _, _ = _run(grid=grid)
    rep = model.efficiency_report()
    assert rep["cells"] == grid ** 3
    assert rep["pairs_active"] == len(grid_neighbor_edges(grid)[0])
    assert rep["triples_active"] > 0
    assert rep["params"] > 0
    # forward latency is measurable and finite
    x = torch.randn(1, grid ** 3, 8)
    c = torch.randn(grid ** 3, 3)
    t0 = time.perf_counter()
    with torch.no_grad():
        model(x, c)
    assert (time.perf_counter() - t0) > 0
