"""Contracts for the differentiable forward operators (D-016).

Quantity separation is the core contract: intrinsic mass volume ->
intrinsic surface-mass-density projection -> separately identified
observation stage. Cross-implementation parity (torch vs the independent
numpy implementation in ``galfold.synthetic``) is checked at float64.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.forward import (  # noqa: E402
    apply_observation,
    gaussian_blur,
    normalize_map,
    project_volume,
    projection_relative_mse,
)
from galfold.synthetic import gaussian_blur_numpy  # noqa: E402


def test_project_volume_axis_contracts():
    vol = torch.zeros(4, 4, 4)
    vol[0, 1, 2] = 3.0
    # looking along x: sum axis 0 -> image indexed by (y, z)
    px = project_volume(vol, axis="x")
    assert px.shape == (4, 4)
    assert px[1, 2].item() == pytest.approx(3.0)
    py = project_volume(vol, axis="y")
    assert py[0, 2].item() == pytest.approx(3.0)   # (x, z)
    pz = project_volume(vol, axis="z")
    assert pz[0, 1].item() == pytest.approx(3.0)   # (x, y)
    with pytest.raises(ValueError, match="axis"):
        project_volume(vol, axis="w")
    with pytest.raises(ValueError, match="D, D, D"):
        project_volume(torch.zeros(4, 4, 5), axis="z")


def test_project_volume_conserves_total_mass():
    rng = np.random.default_rng(0)
    vol = torch.as_tensor(rng.random((3, 6, 6, 6)))
    total = vol.sum()
    for axis in ("x", "y", "z"):
        assert project_volume(vol, axis=axis).sum().item() == pytest.approx(
            float(total), rel=1e-12
        )


def test_normalize_map_unit_signal():
    rng = np.random.default_rng(1)
    img = torch.as_tensor(rng.random((2, 5, 5)) + 0.1)
    out = normalize_map(img)
    assert out.sum(dim=(-2, -1)).tolist() == pytest.approx([1.0, 1.0])


def test_gaussian_blur_zero_sigma_is_identity():
    rng = np.random.default_rng(2)
    img = torch.as_tensor(rng.random((3, 8, 8)))
    assert torch.equal(gaussian_blur(img, 0.0), img)


def test_gaussian_blur_preserves_total_mass_for_interior_signal():
    # a compact blob far from the borders must not lose mass
    img = torch.zeros(1, 32, 32)
    img[0, 14:18, 14:18] = 1.0
    blurred = gaussian_blur(img, 2.0)
    assert blurred.sum().item() == pytest.approx(float(img.sum()), rel=1e-3)
    assert blurred.min().item() >= -1e-12  # no ringing with replicated borders


def test_gaussian_blur_torch_numpy_parity():
    """Two independent implementations must agree at float64."""
    rng = np.random.default_rng(3)
    img_np = rng.random((7, 7))
    out_np = gaussian_blur_numpy(img_np, 1.3)
    out_t = gaussian_blur(torch.as_tensor(img_np), 1.3)
    np.testing.assert_allclose(out_t.numpy(), out_np, rtol=1e-10, atol=1e-12)


def test_gaussian_blur_rejects_negative_sigma():
    with pytest.raises(ValueError):
        gaussian_blur(torch.zeros(4, 4), -0.1)


def test_apply_observation_stage_contract():
    rng = np.random.default_rng(4)
    surf = torch.as_tensor(rng.random((2, 16, 16)) + 0.5)
    out0, meta0 = apply_observation(surf, 1.0, 0.0)
    assert meta0["noise_added"] is False
    assert meta0["quantity"].startswith("synthetic_observation")
    # noise-free observation equals the blur
    np.testing.assert_allclose(out0.numpy(), gaussian_blur(surf, 1.0).numpy(),
                               rtol=1e-12, atol=1e-14)
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    a, _ = apply_observation(surf, 1.0, 0.2, generator=g1)
    b, _ = apply_observation(surf, 1.0, 0.2, generator=g2)
    assert torch.equal(a, b)
    meta = apply_observation(surf, 1.0, 0.0)[1]
    assert meta["stage"] == "gaussian_psf + additive_gaussian_noise"


def test_projection_relative_mse_scale_invariant_and_zero_at_match():
    rng = np.random.default_rng(6)
    a = torch.as_tensor(rng.random((3, 8, 8)))
    b = torch.as_tensor(rng.random((3, 8, 8)))
    assert projection_relative_mse(a, a).item() == pytest.approx(0.0, abs=1e-15)
    base = projection_relative_mse(a, b).item()
    scaled = projection_relative_mse(a * 7.0, b * 7.0).item()
    assert scaled == pytest.approx(base, rel=1e-10)
    assert base > 0


def test_gradcheck_projection_and_observation_paths():
    """torch.autograd.gradcheck on projection + relative-MSE + blur."""
    g = torch.Generator().manual_seed(7)
    vol = torch.randn(2, 4, 4, 4, generator=g, dtype=torch.float64,
                      requires_grad=True)
    tgt = torch.randn(2, 4, 4, generator=g, dtype=torch.float64)

    def f_proj(v):
        p = project_volume(v, axis="z")
        return projection_relative_mse(p, tgt)

    assert torch.autograd.gradcheck(f_proj, (vol,), eps=1e-6, atol=1e-8)

    img = torch.randn(2, 8, 8, generator=g, dtype=torch.float64,
                      requires_grad=True)

    def f_blur(im):
        return gaussian_blur(im, 1.7).sum()

    assert torch.autograd.gradcheck(f_blur, (img,), eps=1e-6, atol=1e-8)


def test_gradcheck_observation_noise_free_path():
    g = torch.Generator().manual_seed(8)
    surf = torch.randn(2, 8, 8, generator=g, dtype=torch.float64,
                       requires_grad=True)

    def f(s):
        out, _ = apply_observation(s, 1.1, 0.0)
        return out.pow(2).mean()

    assert torch.autograd.gradcheck(f, (surf,), eps=1e-6, atol=1e-8)
