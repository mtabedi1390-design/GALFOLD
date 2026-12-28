"""Regression tests for GALFOLD-NEXT (architecture, losses, dataset).

These tests self-skip when ``torch`` or the ``galfold_next`` package is
not importable (for example in the host repository CI, which installs
only the root ``galfold`` package), so a root-wide ``pytest`` collection
never fails because of this subtree.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("galfold_next", reason="galfold_next not importable")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from galfold_next.losses import (kl_divergence, mass_huber,  # noqa: E402
                                 projection_loss, spatial_nll)
from galfold_next.models.gnl_cvae3d import (  # noqa: E402
    GNLConfig, GNLMultiviewCVAE3D, count_parameters)


def _model(**kw):
    return GNLMultiviewCVAE3D(GNLConfig(**kw))


def test_parameter_counts():
    m = _model(base_channels=32, latent=16, enc_channels=(16, 32, 64, 96),
               view_feat=96, phi_dim=96, hidden=192)
    assert 2e6 < count_parameters(m) < 3e6
    m = _model()
    assert 13e6 < count_parameters(m) < 14e6  # flagship v-L
    m = _model(base_channels=192, latent=32, phi_dim=160, view_feat=160,
               hidden=320)
    assert 24e6 < count_parameters(m) < 26e6


def test_forward_shapes_and_mass_conservation():
    torch.manual_seed(0)
    m = _model(base_channels=32, latent=16, enc_channels=(16, 32, 64, 96),
               view_feat=96, phi_dim=96, hidden=192)
    images = torch.randn(2, 3, 1, 32, 32)
    mask = torch.ones(2, 3)
    phi = m.encode_views(images, mask)
    assert phi.shape == (2, 96)
    _, prob, log_mass = m.sample_prior(
        phi, n_samples=4, generator=torch.Generator().manual_seed(1))
    assert prob.shape == (4, 2, 32768)
    assert torch.allclose(prob.sum(-1), torch.ones(4, 2), atol=1e-5)
    vol_mass = prob * torch.exp(log_mass).unsqueeze(-1)
    assert torch.allclose(vol_mass.sum(-1), torch.exp(log_mass), atol=1e-4)


def test_interface_separation():
    """prior/decode paths cannot accept a target summary (deployability)."""
    import inspect
    m = _model()
    phi = torch.randn(2, m.config.phi_dim)
    mu, lv = m.prior(phi)
    assert mu.shape[-1] == m.config.latent
    for fn in (m.prior, m.decode, m.encode_views):
        sig = inspect.signature(fn)
        assert "summary" not in sig.parameters and "target" not in \
            sig.parameters


def test_missing_view_robustness():
    m = _model(base_channels=32, latent=16, enc_channels=(16, 32, 64, 96),
               view_feat=96, phi_dim=96, hidden=192)
    m.eval()
    images = torch.randn(1, 3, 1, 32, 32)
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    partial = m.encode_views(images, mask)
    assert torch.isfinite(partial).all()
    with torch.no_grad():
        _, prob, _ = m.sample_prior(partial, n_samples=1)
        assert torch.allclose(prob.sum(-1), torch.ones(1, 1), atol=1e-5)


def test_losses_finite_and_gradients():
    torch.manual_seed(0)
    prob = torch.softmax(torch.randn(4, 32768, requires_grad=True), -1)
    frac = torch.softmax(torch.randn(4, 32768), -1)
    nll = spatial_nll(prob, frac)
    assert torch.isfinite(nll)
    nll.backward()
    lm = torch.randn(4, requires_grad=True)
    lt = torch.randn(4)
    assert torch.isfinite(mass_huber(lm, lt))
    mq = torch.randn(4, 8, requires_grad=True)
    lq = torch.randn(4, 8, requires_grad=True)
    kl = kl_divergence(mq, lq, mq * 0.9, lq * 0.9)
    assert torch.isfinite(kl)
    x = torch.randn(4, 32768, requires_grad=True)
    p = torch.softmax(x, -1)
    clean = torch.rand(4, 3, 32, 32) + 0.01
    pj = projection_loss(p, lm.detach(), clean, 32)
    assert torch.isfinite(pj)
    pj.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_split_disjointness_and_determinism():
    from galfold_next.tng.dataset import make_splits
    ids = list(range(1000, 1116))
    s1 = make_splits(ids, seed=20261223)
    s2 = make_splits(ids, seed=20261223)
    assert s1 == s2
    allids = [i for v in s1.values() for i in v]
    assert len(allids) == 116 and len(set(allids)) == 116
    assert abs(len(s1["train"]) / 116 - 0.70) < 0.02
    assert abs(len(s1["validation"]) / 116 - 0.15) < 0.02
    assert abs(len(s1["test"]) / 116 - 0.15) < 0.02


def test_block_summary():
    from galfold_next.tng.dataset import block_summary
    v = np.zeros((32, 32, 32))
    v[0:16, 0:16, 0:16] = 1.0
    s = block_summary(v / v.sum(), n=2)
    assert s.shape == (8,)
    assert abs(s[0] - 1.0) < 1e-6 and abs(s.sum() - 1.0) < 1e-6


def test_rotation_deterministic_and_orthonormal():
    from galfold_next.tng.acquire import sample_so3_seeded
    r1 = sample_so3_seeded(42)
    r2 = sample_so3_seeded(42)
    assert np.allclose(r1, r2)
    assert np.allclose(r1 @ r1.T, np.eye(3), atol=1e-10)
    assert abs(np.linalg.det(r1) - 1.0) < 1e-10
