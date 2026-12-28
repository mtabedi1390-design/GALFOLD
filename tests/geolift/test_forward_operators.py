"""H-1. Forward operator tests: modality contracts, conservation, isolation."""
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.contracts import CapabilityError, Modality
from galfold.geolift.forward_operators import (
    CONTRACTS, InstrumentOperator, MassProjectionOperator,
    RadiativeTransferOperator, SyntheticObservationOperator, operator_states,
)


def _volume(B=2, G=8, seed=0):
    torch.manual_seed(seed)
    v = torch.rand(B, G, G, G) * 1e6
    return v


def test_contracts_declare_modalities_and_states():
    states = operator_states()
    assert states["mass_projection"][0] == "supported_validated"
    assert states["synthetic_observation"][0] == "supported_validated"
    # RT and telescope operators are declared UNSUPPORTED, not hidden
    assert states["radiative_transfer"][0] == "unsupported"
    assert states["instrument"][0] == "unsupported"
    assert CONTRACTS["radiative_transfer"].output_modality is \
        Modality.SKIRT_RT_INTENSITY_2D


def test_mass_projection_axis_convention():
    op = MassProjectionOperator(n_views=3)
    vol = _volume(G=8)
    maps = op(vol)
    assert maps.shape == (2, 3, 8, 8)
    # view k = axis-k sum (the verified npz convention; dims -3/-2/-1)
    assert torch.allclose(maps[:, 0], vol.sum(dim=-3), atol=1e-3)
    assert torch.allclose(maps[:, 1], vol.sum(dim=-2), atol=1e-3)
    assert torch.allclose(maps[:, 2], vol.sum(dim=-1), atol=1e-3)


def test_mass_projection_is_mass_conserving():
    op = MassProjectionOperator()
    vol = _volume(G=8)
    maps = op(vol)
    err = op.check_mass_conservation(vol, maps)
    # relative to the total mass (float32 accumulation-order noise only)
    rel = float(err.max()) / float(vol.sum())
    assert rel < 1e-6


def test_mass_projection_differentiable():
    vol = _volume(G=8).requires_grad_(True)
    maps = MassProjectionOperator()(vol)
    maps.sum().backward()
    assert vol.grad is not None and float(vol.grad.abs().sum()) > 0


def test_mass_projection_rejects_non_cubic():
    op = MassProjectionOperator()
    with pytest.raises(ValueError):
        op(torch.rand(2, 8, 8, 9))


def test_synthetic_observation_shape_and_modality():
    op = SyntheticObservationOperator()
    surface = _volume(B=2, G=8).sum(axis=1)  # (B, 8, 8)
    surface = surface.unsqueeze(1).expand(2, 3, 8, 8).contiguous()  # (B, V, H, W)
    obs, metas = op(surface, psf_sigma_px=1.0, noise_frac=0.0)
    assert obs.shape == surface.shape
    assert len(metas) == 3
    assert torch.isfinite(obs).all()
    # no-noise observation stays on the mass modality (positive mass scale)
    assert float(obs.sum()) > 0


def test_rt_operator_raises_not_silently_degrades():
    rt = RadiativeTransferOperator()
    with pytest.raises(CapabilityError):
        rt(torch.rand(1, 8, 8, 8))
    # the message states the modality cannot be produced from mass alone
    with pytest.raises(CapabilityError, match="UNSUPPORTED"):
        rt(torch.rand(1, 8, 8, 8))


def test_instrument_operator_raises():
    inst = InstrumentOperator()
    with pytest.raises(CapabilityError):
        inst(torch.rand(1, 3, 8, 8))


def test_modality_metadata_recorded():
    op = MassProjectionOperator()
    op(_volume(G=4))
    assert op.last_meta["output"] == Modality.PROJECTED_SURFACE_MASS_2D.value
    assert op.last_meta["mass_conservative"] is True
