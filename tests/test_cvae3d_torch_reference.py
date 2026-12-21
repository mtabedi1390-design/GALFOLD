"""Equivalence, gradcheck, and historical-defect regression tests for the
float64 PyTorch reference port of the verified NumPy cVAE (D-013).

Evidence targets (docs/M1_6_VERIFICATION_AND_EXPERIMENTS.md):
- forward outputs, sampling, loss components and parameter gradients match
  the NumPy analytic backward at float64 tolerance;
- ``torch.autograd.gradcheck`` passes for inputs and parameters;
- KL gradients match an independent closed-form derivation;
- central-difference checks cover the exact parameter blocks that failed in
  the historical audit (prior-head KL terms; projection-branch posterior
  terms) — regressions for the defects in docs/GRADIENT_AUDIT_2026-12-21.md.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (extra: torch)")

from galfold.models.cvae3d import CVAE3D, ModelConfig
from galfold.models.cvae3d_torch import (
    TorchCVAE3DReference,
    kl_divergence,
    reference_objective,
)

# --------------------------------------------------------------------------
# fixtures / helpers
# --------------------------------------------------------------------------
def _small_config() -> ModelConfig:
    return ModelConfig(in_dim=8, latent=2, hidden=4, coarse=2, out_vox=4, seed=7)


def _random_batch(cfg: ModelConfig, batch: int = 3, seed: int = 11):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(batch, cfg.in_dim))
    summary = rng.random((batch, cfg.summary_dim))
    frac = rng.random((batch, cfg.out_vox ** 3))
    frac /= frac.sum(axis=1, keepdims=True)
    log_mass = np.log(rng.uniform(1e9, 1e10, size=batch))
    eps = rng.normal(size=(batch, cfg.latent))
    return x, summary, frac, log_mass, eps


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a, dtype=np.float64))


def _n(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _central_fd(param_np: np.ndarray, idx, objective_fn, h: float = 1e-6) -> float:
    """Central finite difference of a scalar numpy objective at one entry."""
    orig = param_np[idx]
    param_np[idx] = orig + h
    fp = float(objective_fn().detach())
    param_np[idx] = orig - h
    fm = float(objective_fn().detach())
    param_np[idx] = orig
    return (fp - fm) / (2.0 * h)


# --------------------------------------------------------------------------
# forward / sampling / loss equivalence
# --------------------------------------------------------------------------
def test_forward_equivalence_prob_and_mass():
    cfg = ModelConfig(in_dim=10, latent=4, hidden=16, coarse=2, out_vox=4, seed=3)
    np_model = CVAE3D(cfg)
    torch_model = TorchCVAE3DReference.from_numpy(np_model)
    rng = np.random.default_rng(42)
    x = rng.normal(size=(5, cfg.in_dim))
    z = rng.normal(size=(5, cfg.latent))

    prob_np, lm_np, _, _ = np_model.forward(x, z=z)
    prob_t, lm_t, _, _ = torch_model.forward(_t(x), z=_t(z))

    np.testing.assert_allclose(_n(prob_t), prob_np, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(_n(lm_t), lm_np, rtol=1e-12, atol=1e-13)


def test_sampling_equivalence_posterior_path():
    cfg = ModelConfig(in_dim=10, latent=4, hidden=16, coarse=2, out_vox=4, seed=3)
    np_model = CVAE3D(cfg)
    torch_model = TorchCVAE3DReference.from_numpy(np_model)
    rng = np.random.default_rng(5)
    x = rng.normal(size=(4, cfg.in_dim))
    summary = rng.random((4, 8))
    eps = rng.normal(size=(4, cfg.latent))

    mu_np, lv_np, _ = np_model.encode_posterior(x, summary)
    mu_t, lv_t = torch_model.encode_posterior(_t(x), _t(summary))
    np.testing.assert_allclose(_n(mu_t), mu_np, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(_n(lv_t), lv_np, rtol=1e-12, atol=1e-13)

    # NumPy forward draws its own eps from `rng`; reproduce that exact draw.
    _, _, z_np, _ = np_model.forward(x, summary=summary,
                                     rng=np.random.default_rng(99))
    eps = np.random.default_rng(99).standard_normal(mu_np.shape)
    _, _, z_t, _ = torch_model.forward(_t(x), summary=_t(summary), eps=_t(eps))
    np.testing.assert_allclose(_n(z_t), z_np, rtol=1e-12, atol=1e-13)


def test_loss_components_equivalence_with_and_without_projection():
    cfg = ModelConfig(in_dim=10, latent=4, hidden=16, coarse=2, out_vox=4, seed=3)
    np_model = CVAE3D(cfg)
    torch_model = TorchCVAE3DReference.from_numpy(np_model)
    rng = np.random.default_rng(9)
    x = rng.normal(size=(4, cfg.in_dim))
    summary = rng.random((4, 8))
    frac = rng.random((4, cfg.out_vox ** 3))
    frac /= frac.sum(axis=1, keepdims=True)
    log_mass = np.log(rng.uniform(1e9, 1e10, size=4))
    eps = rng.normal(size=(4, cfg.latent))
    target_proj = rng.random((4, cfg.out_vox, cfg.out_vox))
    target_proj /= target_proj.sum(axis=(1, 2), keepdims=True)

    for w_proj in (0.0, 0.3):
        g_np, ls_np = _numpy_backward(np_model, x, summary, frac, log_mass, eps,
                                      w_proj, target_proj)
        comps_t = reference_objective(
            torch_model, _t(x), _t(summary), _t(frac), _t(log_mass), _t(eps),
            w_spatial=1.0, w_mass=1.0, w_kl=0.01, w_proj=w_proj,
            target_proj=None if w_proj == 0.0 else _t(target_proj),
        )
        for key in ls_np:
            np.testing.assert_allclose(
                comps_t[key].item(), ls_np[key], rtol=1e-11, atol=1e-13,
                err_msg=f"component {key} (w_proj={w_proj})",
            )
        assert g_np is not None


def _numpy_backward(np_model, x, summary, frac, log_mass, eps, w_proj, target_proj):
    """Run the NumPy analytic backward with an explicit z (same eps)."""
    mu_q, lv_q, _ = np_model.encode_posterior(x, summary)
    z = mu_q + np.exp(0.5 * lv_q) * eps
    prob, lm, cache = _np3(np_model, x, z)
    return np_model.backward(
        x, summary, frac, log_mass, prob, lm, z, cache, mu_q, lv_q,
        *_np_prior(np_model, x), eps,
        w_spatial=1.0, w_mass=1.0, w_kl=0.01, w_proj=w_proj,
        target_proj=target_proj if w_proj else None,
    )


def _np3(np_model, x, z):
    prob, lm, _, cache = np_model.forward(x, z=z)
    return prob, lm, cache


def _np_prior(np_model, x):
    mu_p, lv_p, _ = np_model.encode_prior(x)
    return mu_p, lv_p


# --------------------------------------------------------------------------
# gradient equivalence vs the NumPy analytic backward
# --------------------------------------------------------------------------
@pytest.mark.parametrize("w_proj", [0.0, 0.3])
def test_parameter_gradient_equivalence_vs_numpy(w_proj):
    """torch autograd must reproduce the verified NumPy analytic gradients.

    Includes the two historical failure classes: prior-head KL terms with
    ``mu_q != mu_p`` (Wp1/Wp2/Wp3) and the projection-branch posterior
    terms (the corrected dlv_q/dmu_q/dWq_* projection path).
    """
    cfg = ModelConfig(in_dim=10, latent=4, hidden=16, coarse=2, out_vox=4, seed=3)
    np_model = CVAE3D(cfg)
    torch_model = TorchCVAE3DReference.from_numpy(np_model)
    rng = np.random.default_rng(17)
    x = rng.normal(size=(4, cfg.in_dim)) * 3.0        # push mu_q, mu_p apart
    summary = rng.random((4, 8)) * 4.0
    frac = rng.random((4, cfg.out_vox ** 3))
    frac /= frac.sum(axis=1, keepdims=True)
    log_mass = np.log(rng.uniform(1e9, 1e10, size=4))
    eps = rng.normal(size=(4, cfg.latent))
    target_proj = rng.random((4, cfg.out_vox, cfg.out_vox))
    target_proj /= target_proj.sum(axis=(1, 2), keepdims=True)

    g_np, ls_np = _numpy_backward(np_model, x, summary, frac, log_mass, eps,
                                  w_proj, target_proj)

    comps = reference_objective(
        torch_model, _t(x), _t(summary), _t(frac), _t(log_mass), _t(eps),
        w_proj=w_proj,
        target_proj=None if w_proj == 0.0 else _t(target_proj),
    )
    comps["total"].backward()

    assert len(g_np) == len(list(torch_model.parameters()))
    for name, p in torch_model.named_parameters():
        assert p.grad is not None, name
        np.testing.assert_allclose(
            p.grad.numpy(), g_np[name], rtol=1e-7, atol=1e-10,
            err_msg=f"gradient mismatch for {name} (w_proj={w_proj})",
        )
    for key in ls_np:
        np.testing.assert_allclose(comps[key].item(), ls_np[key],
                                   rtol=1e-11, atol=1e-13)


# --------------------------------------------------------------------------
# torch.autograd.gradcheck
# --------------------------------------------------------------------------
def _tiny_reference() -> TorchCVAE3DReference:
    return TorchCVAE3DReference(_small_config())


def test_gradcheck_inputs_x_summary_eps():
    model = _tiny_reference()
    cfg = model.config
    x, summary, frac, log_mass, eps = _random_batch(cfg, batch=2, seed=5)

    def f(x_t, s_t, e_t):
        comps = reference_objective(
            model, x_t, s_t, _t(frac), _t(log_mass), e_t
        )
        return comps["total"]

    inputs = tuple(t.requires_grad_(True)
                   for t in (_t(x), _t(summary), _t(eps)))
    assert torch.autograd.gradcheck(f, inputs, eps=1e-6, atol=1e-8, rtol=1e-3)


def test_gradcheck_all_parameters():
    """gradcheck over every parameter via functional_call (float64)."""
    model = _tiny_reference()
    cfg = model.config
    x, summary, frac, log_mass, eps = _random_batch(cfg, batch=2, seed=6)

    class ObjectiveModule(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

        def forward(self, x_t, s_t, f_t, m_t, e_t):
            return reference_objective(
                self.model, x_t, s_t, f_t, m_t, e_t
            )["total"]

    wrapper = ObjectiveModule(model)
    names = [n for n, _ in wrapper.named_parameters()]
    params = tuple(p.detach().clone().requires_grad_(True)
                   for p in wrapper.parameters())

    def f(*param_tensors):
        state = dict(zip(names, param_tensors))
        return torch.func.functional_call(
            wrapper, state,
            (_t(x), _t(summary), _t(frac), _t(log_mass), _t(eps)),
        )

    assert torch.autograd.gradcheck(f, params, eps=1e-6, atol=1e-8, rtol=1e-3)


# --------------------------------------------------------------------------
# independent derivation: closed-form KL gradients
# --------------------------------------------------------------------------
def test_kl_gradients_match_closed_form():
    """KL grads vs hand-derived formulas, including the historical regime
    ``lv_p`` far from ``lv_q`` with ``mu_q != mu_p``."""
    regimes = [
        dict(mu_q=0.0, lv_q=0.0, mu_p=0.0, lv_p=0.0),
        dict(mu_q=2.5, lv_q=-4.0, mu_p=-1.5, lv_p=3.0),   # historical failure shape
        dict(mu_q=-3.0, lv_q=5.0, mu_p=4.0, lv_p=-7.0),
    ]
    for reg in regimes:
        mu_q = torch.tensor([[reg["mu_q"]]], dtype=torch.float64, requires_grad=True)
        lv_q = torch.tensor([[reg["lv_q"]]], dtype=torch.float64, requires_grad=True)
        mu_p = torch.tensor([[reg["mu_p"]]], dtype=torch.float64, requires_grad=True)
        lv_p = torch.tensor([[reg["lv_p"]]], dtype=torch.float64, requires_grad=True)
        kl = kl_divergence(mu_q, lv_q, mu_p, lv_p)
        kl.backward()

        e = np.exp(reg["lv_q"] - reg["lv_p"])
        dm = reg["mu_q"] - reg["mu_p"]
        exp_dlv = e - 1.0
        assert lv_q.grad.item() == pytest.approx(0.5 * exp_dlv, abs=1e-14)
        assert lv_p.grad.item() == pytest.approx(
            0.5 * (1.0 - e - dm ** 2 * np.exp(-reg["lv_p"])), rel=1e-12, abs=1e-14
        )
        assert mu_q.grad.item() == pytest.approx(
            dm * np.exp(-reg["lv_p"]), rel=1e-12, abs=1e-14
        )
        assert mu_p.grad.item() == pytest.approx(
            -dm * np.exp(-reg["lv_p"]), rel=1e-12, abs=1e-14
        )


# --------------------------------------------------------------------------
# central-difference regressions for the historical defect parameter blocks
# --------------------------------------------------------------------------
def test_fd_regression_prior_head_kl_terms():
    """FD vs autograd on the prior head (Wp1/Wp_lv/Wp_mu/bp_*).

    This is the exact block whose analytic KL derivatives were dropped in
    the pre-audit NumPy code (first FD failure ``Wp1`` in
    docs/GRADIENT_AUDIT_2026-12-21.md). ``mu_q != mu_p`` and
    ``lv_p`` far from ``lv_q`` are forced by scaled inputs.
    """
    cfg = ModelConfig(in_dim=8, latent=3, hidden=5, coarse=2, out_vox=4, seed=1)
    np_model = CVAE3D(cfg)
    model = TorchCVAE3DReference.from_numpy(np_model)
    rng = np.random.default_rng(31)
    x = rng.normal(size=(3, cfg.in_dim)) * 4.0
    summary = rng.random((3, 8)) * 5.0
    frac = rng.random((3, cfg.out_vox ** 3))
    frac /= frac.sum(axis=1, keepdims=True)
    log_mass = np.log(rng.uniform(1e9, 1e10, size=3))
    eps = rng.normal(size=(3, cfg.latent))

    def total_from_params():
        comps = reference_objective(
            model, _t(x), _t(summary), _t(frac), _t(log_mass), _t(eps)
        )
        return comps["total"]

    total_from_params().backward()

    for name in ("Wp1", "Wp_lv", "Wp_mu", "bp_lv", "bp_mu", "bp1"):
        p = getattr(model, name)
        grad = p.grad.numpy()
        fd = np.zeros_like(grad)
        flat_p = p.data.numpy()
        flat_g = grad.reshape(-1)
        flat_fd = fd.reshape(-1)
        # check a deterministic subset of entries (keep runtime bounded)
        entries = np.linspace(0, flat_p.size - 1,
                              num=min(7, flat_p.size), dtype=int)
        for e in entries:
            idx = np.unravel_index(e, flat_p.shape)
            flat_fd[e] = _central_fd(flat_p, idx, total_from_params)
        np.testing.assert_allclose(
            flat_fd[entries], flat_g[entries], rtol=1e-4, atol=1e-7,
            err_msg=f"FD mismatch on {name}",
        )
        assert np.max(np.abs(flat_g)) > 0.0, f"{name} got zero gradient"


def test_fd_regression_projection_branch_posterior_terms():
    """FD vs autograd on posterior + decoder with ``w_proj > 0``.

    Regression for the historical projection-branch defect: the NumPy
    backward dropped ``(mu_q-mu_p)^2/var_p``-carrying posterior KL terms
    when the projection term was enabled. The corrected path (both NumPy
    and torch) must pass FD on posterior parameters with w_proj active.
    """
    cfg = ModelConfig(in_dim=8, latent=3, hidden=5, coarse=2, out_vox=4, seed=2)
    np_model = CVAE3D(cfg)
    model = TorchCVAE3DReference.from_numpy(np_model)
    rng = np.random.default_rng(33)
    x = rng.normal(size=(3, cfg.in_dim)) * 4.0
    summary = rng.random((3, 8)) * 5.0
    frac = rng.random((3, cfg.out_vox ** 3))
    frac /= frac.sum(axis=1, keepdims=True)
    log_mass = np.log(rng.uniform(1e9, 1e10, size=3))
    eps = rng.normal(size=(3, cfg.latent))
    target_proj = rng.random((3, cfg.out_vox, cfg.out_vox))
    target_proj /= target_proj.sum(axis=(1, 2), keepdims=True)

    def total_from_params():
        comps = reference_objective(
            model, _t(x), _t(summary), _t(frac), _t(log_mass), _t(eps),
            w_proj=0.7, target_proj=_t(target_proj),
        )
        return comps["total"]

    total_from_params().backward()

    for name in ("Wq1", "Wq_lv", "Wq_mu", "Wd2", "bd2"):
        p = getattr(model, name)
        grad = p.grad.numpy()
        flat_p = p.data.numpy()
        flat_g = grad.reshape(-1)
        fd = np.zeros_like(flat_g)
        entries = np.linspace(0, flat_p.size - 1,
                              num=min(7, flat_p.size), dtype=int)
        for e in entries:
            idx = np.unravel_index(e, flat_p.shape)
            fd[e] = _central_fd(flat_p, idx, total_from_params)
        np.testing.assert_allclose(
            fd[entries], flat_g[entries], rtol=1e-4, atol=1e-7,
            err_msg=f"FD mismatch on {name} with w_proj",
        )
        assert np.max(np.abs(flat_g)) > 0.0


def test_reference_requires_explicit_eps_for_reproducibility():
    model = _tiny_reference()
    cfg = model.config
    x = np.zeros((2, cfg.in_dim))
    summary = np.zeros((2, 8))
    with pytest.raises(ValueError, match="eps"):
        model.forward(_t(x), summary=_t(summary))
    with pytest.raises(ValueError, match="summary"):
        model.forward(_t(x))
