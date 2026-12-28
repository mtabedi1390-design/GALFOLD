"""H-2. Observation residual + confidence tests."""
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.contracts import Modality, ModalityError
from galfold.geolift.residual import ObservationResidualConfidence


def _maps(B=2, V=3, H=8, W=8, seed=0):
    torch.manual_seed(seed)
    return torch.rand(B, V, H, W) * 1e5


def test_residual_values_and_shapes():
    r = ObservationResidualConfidence()
    pred, obs = _maps(seed=0), _maps(seed=1)
    out = r(pred, obs)
    assert out["residual"].shape == pred.shape
    assert torch.allclose(out["residual"], pred - obs)
    assert out["confidence"].shape == (2, 3)


def test_modality_mismatch_rejected():
    r = ObservationResidualConfidence()
    with pytest.raises(ModalityError):
        r(_maps(), _maps(),
          pred_modality=Modality.PROJECTED_SURFACE_MASS_2D,
          obs_modality=Modality.SKIRT_RT_INTENSITY_2D)


def test_confidence_bounds_and_direction():
    r = ObservationResidualConfidence()
    obs = _maps(seed=0)
    zero = r(obs, obs)          # perfect match -> confidence 1
    off = r(obs + 5e4, obs)      # large mismatch -> lower confidence
    assert float(zero["confidence"].max()) == pytest.approx(1.0)
    assert 0 < float(off["confidence"].mean()) < 1.0
    assert float(off["confidence"].mean()) < 1.0
    # bounded in (0, 1] even for extreme residuals
    extreme = r(obs + 1e12, obs)
    assert float(extreme["confidence"].min()) > 0.0
    assert float(extreme["confidence"].max()) <= 1.0


def test_mask_excludes_invalid_pixels():
    r = ObservationResidualConfidence()
    pred, obs = _maps(seed=0), _maps(seed=1)
    mask = torch.zeros(2, 3); mask[0, 0] = 1.0  # only view 0 of batch 0 valid
    out = r(pred, obs, mask=mask.view(2, 3, 1, 1))
    assert torch.allclose(out["residual"][1], torch.zeros_like(obs[1]))
    assert torch.allclose(out["residual"][0, 1:], torch.zeros_like(obs[0, 1:]))
    assert float(out["residual"][0, 0].abs().sum()) > 0


def test_noise_normalization():
    r = ObservationResidualConfidence()
    pred, obs = _maps(seed=0), _maps(seed=1)
    sigma = torch.full_like(pred, 1e4)
    out = r(pred, obs, noise_sigma=sigma)
    expected = (pred - obs) / sigma
    assert torch.allclose(out["norm_residual"], expected, atol=1e-4)
    # same error with larger noise -> HIGHER confidence (correct statistics)
    sigma_big = torch.full_like(pred, 1e5)
    out_big = r(pred, obs, noise_sigma=sigma_big)
    assert float(out_big["confidence"].mean()) > float(out["confidence"].mean())


def test_per_view_stats_tracked():
    r = ObservationResidualConfidence()
    pred, obs = _maps(seed=0), _maps(seed=1)
    out = r(pred, obs)
    assert out["per_view_mean_abs"].shape == (2, 3)
    assert out["confidence_min"].item() > 0
    assert r.last["confidence"].shape == (2, 3)  # structured log retained


def test_gradient_not_corrupted_by_mask():
    r = ObservationResidualConfidence()
    pred, obs = _maps(seed=0), _maps(seed=1)
    pred.requires_grad_(True)
    mask = torch.ones(2, 3); mask[:, 2] = 0.0
    out = r(pred, obs, mask=mask.view(2, 3, 1, 1))
    out["residual"].pow(2).sum().backward()
    # masked views receive zero gradient (invalid pixels do not corrupt grads)
    assert float(pred.grad[:, 2].abs().sum()) == 0.0
    assert float(pred.grad[:, :2].abs().sum()) > 0
