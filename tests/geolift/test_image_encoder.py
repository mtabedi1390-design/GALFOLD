"""B. Multi-scale spectral image encoder tests."""
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.image_encoder import MultiScaleSpectralEncoder, SCALES


def _input(B=2, V=3, Cb=2, H=32):
    return torch.rand(B, V, Cb, H, H) * 5


def test_scales_and_shapes():
    enc = MultiScaleSpectralEncoder(width=16)
    x = _input()
    vm = torch.ones(2, 3)
    bid = torch.zeros(2, 3, 2, dtype=torch.long)
    bm = torch.ones(2, 3, 2)
    feats = enc(x, vm, bid, bm)
    assert sorted(feats.keys()) == sorted(SCALES)
    assert feats[1][0].shape == (2, 16, 32, 32)
    assert feats[2][0].shape == (2, 32, 16, 16)
    assert feats[4][0].shape == (2, 64, 8, 8)


def test_missing_band_masked():
    enc = MultiScaleSpectralEncoder(width=8)
    x = _input()
    vm = torch.ones(2, 3)
    bid = torch.zeros(2, 3, 2, dtype=torch.long)
    bm = torch.ones(2, 3, 2)
    bm[:, :, 1] = 0.0  # drop band 1 entirely
    full = enc(x, vm, bid, bm)
    ref = enc(x[:, :, :1], vm, bid[:, :, :1], bm[:, :, :1])
    # with only band 0 valid, masked fusion == single-band reference
    assert torch.allclose(full[1][0], ref[1][0], atol=1e-4)


def test_missing_view_masked_zero():
    enc = MultiScaleSpectralEncoder(width=8)
    x = _input()
    vm = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    bid = torch.zeros(2, 3, 2, dtype=torch.long)
    bm = torch.ones(2, 3, 2)
    feats = enc(x, vm, bid, bm)
    # invalid views contribute zero features (batch 1, views 1 and 2)
    assert float(feats[1][1][1].abs().sum()) == 0.0
    assert float(feats[1][2][1].abs().sum()) == 0.0
    # valid batch-0 view 1 is nonzero
    assert float(feats[1][1][0].abs().sum()) > 0.0


def test_determinism_and_gradient():
    enc = MultiScaleSpectralEncoder(width=8)
    torch.manual_seed(0)
    x = _input().requires_grad_(True)
    vm = torch.ones(2, 3)
    bid = torch.zeros(2, 3, 2, dtype=torch.long)
    bm = torch.ones(2, 3, 2)
    f1 = enc(x, vm, bid, bm)
    f2 = enc(x, vm, bid, bm)
    assert torch.allclose(f1[1][0], f2[1][0])
    f1[1][0].sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0


def test_band_embedding_changes_features():
    enc = MultiScaleSpectralEncoder(width=8)
    x = _input()
    vm = torch.ones(2, 3)
    bm = torch.ones(2, 3, 2)
    b0 = torch.zeros(2, 3, 2, dtype=torch.long)
    b1 = torch.zeros(2, 3, 2, dtype=torch.long)
    b1[0, 0, 0] = 1
    f0 = enc(x, vm, b0, bm)
    f1 = enc(x, vm, b1, bm)
    assert not torch.allclose(f0[1][0], f1[1][0])
