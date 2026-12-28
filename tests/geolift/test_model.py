"""J. Integration tests: full forward/backward, teacher separation, inference."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.config import GeoLiftConfig, smoke_config
from galfold.geolift.contracts import ModalityError, ReasonerMode
from galfold.geolift.model import GeoLiftHVAEPR
from galfold.geolift.particle import (
    HierarchicalParticleEncoder, ParticleArraySource, ParticleTeacher,
)

IMAGE_SIZE = 32


def _model(**kw):
    params = dict(image_size=IMAGE_SIZE, grid=8, width=16, latent_channels=8,
                  coarse=2, fine=4, target_grid=16, half_extent=16.13,
                  recycling_iterations=1, pair_layers=1)
    params.update(kw)
    return GeoLiftHVAEPR(**params)


def _images(B=2, V=3, Cb=1, seed=0):
    torch.manual_seed(seed)
    return torch.rand(B, V, Cb, IMAGE_SIZE, IMAGE_SIZE) * 5


def _observed(B=2, seed=9):
    """Observed surface-mass maps (B, V, H, W) — the modality contract."""
    torch.manual_seed(seed)
    return torch.rand(B, 3, IMAGE_SIZE, IMAGE_SIZE) * 1e4 + 1.0


def _teacher_states(grid=8):
    rng = np.random.default_rng(7)
    n = 400
    coords = rng.normal(0, 4, size=(n, 3))
    masses = rng.uniform(1e4, 1e5, size=n)
    enc = HierarchicalParticleEncoder(half_extent=16.13, levels=(4, 8),
                                      grid=grid)
    return ParticleTeacher(enc).supervise(ParticleArraySource(coords,
                                                              masses).load())


def test_full_forward_shapes_and_finiteness():
    model = _model()
    out = model(_images())
    assert out["volume"].shape == (2, 16, 16, 16)
    assert out["maps"].shape == (2, 3, 16, 16)
    assert torch.isfinite(out["volume"]).all()
    assert float(out["conservation_error"]) < 1e-4
    assert "latent" in out and "reasoner_report" in out


def test_full_backward_pass():
    model = _model()
    images = _images(seed=1).requires_grad_(True)
    out = model(images, observed=_observed(seed=2))
    loss = out["volume"].pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and sum(float(g.abs().sum()) for g in grads) > 0
    assert images.grad is not None


def test_teacher_assisted_forward():
    model = _model()
    ts = _teacher_states()
    out = model(_images(), teacher_states=ts, observed=_observed(seed=3),
                mode=ReasonerMode.TEACHER_ASSISTED)
    assert torch.isfinite(out["volume"]).all()


def test_teacher_states_rejected_outside_teacher_mode():
    model = _model()
    with pytest.raises(ModalityError):
        model(_images(), teacher_states=_teacher_states(),
              mode=ReasonerMode.STUDENT)


def test_student_inference_without_teacher_or_hdf5(monkeypatch):
    """Inference must succeed with all Teacher/HDF5 access unavailable."""
    import sys

    class _Trap:
        def __getattr__(self, name):
            raise AssertionError(f"h5py.{name} touched at Student inference")

    monkeypatch.setitem(sys.modules, "h5py", _Trap())
    model = _model()
    out = model.infer_student(_images(), observed=_observed(seed=4))
    assert torch.isfinite(out["volume"]).all()
    assert model.diagnostics["recycling"] is not None


def test_recycling_runs_and_updates_diagnostics():
    model = _model(recycling_iterations=2)
    out = model(_images(), observed=_observed(seed=5))
    assert len(model.diagnostics["recycling"]) == 2
    for h in model.diagnostics["recycling"]:
        assert "resid_abs_mean" in h and "confidence_mean" in h


def test_recycling_zero_iterations_ablation():
    model = _model(recycling_iterations=0)
    out = model(_images(), observed=_observed(seed=6))
    assert model.diagnostics["recycling"] == []
    assert torch.isfinite(out["volume"]).all()


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(21)
    model = _model()
    ck = tmp_path / "m.pt"
    torch.save({"model": model.state_dict()}, ck)
    torch.manual_seed(99)  # different init must be fully overwritten
    model2 = _model()
    model2.load_state_dict(torch.load(ck, weights_only=True)["model"])
    model.eval(); model2.eval()
    with torch.no_grad():
        a = model.infer_student(_images(seed=7))["volume"]
        b = model2.infer_student(_images(seed=7))["volume"]
    assert torch.allclose(a, b, atol=1e-6)


def test_reproducibility_same_seed():
    torch.manual_seed(123)
    m1 = _model()
    torch.manual_seed(123)
    m2 = _model()
    m1.eval(); m2.eval()
    with torch.no_grad():
        a = m1.infer_student(_images(seed=8))["volume"]
        b = m2.infer_student(_images(seed=8))["volume"]
    assert torch.allclose(a, b, atol=1e-6)


def test_component_reports_cover_every_architecture_component():
    model = _model()
    model(_images())  # populate measured report fields via a forward pass
    rep = model.component_reports()
    for key in ("encoder", "lifting", "reasoner", "latent", "structure",
                "refinement", "recycling"):
        assert key in rep
    assert rep["reasoner"]["pairs_active"] > 0
    assert rep["reasoner"]["triples_active"] > 0


def test_model_config_presets_match_model_ctor():
    cfg = smoke_config()
    model = GeoLiftHVAEPR(**cfg.model_kwargs())
    out = model.infer_student(_images())
    assert out["volume"].shape[-1] == cfg.target_grid
    assert float(out["conservation_error"]) < 1e-4
