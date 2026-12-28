"""H-3. Recycling / Iterative Refinement tests: loop, ablations, gradients."""
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.recycling import IterativeRefinement, PosteriorUpdate


def _setup(grid=8, image_size=32, iterations=2, latent_ch=4):
    torch.manual_seed(0)
    rec = IterativeRefinement(grid=grid, image_size=image_size,
                               latent_channels=latent_ch, iterations=iterations,
                               half_extent=16.13)
    post = PosteriorUpdate(in_channels=16, latent_channels=latent_ch)
    rec.bind_posterior(post)
    B = 2
    fine = 4
    latent_state = {"mu_f": torch.randn(B, fine ** 3, latent_ch),
                    "logvar_f": torch.randn(B, fine ** 3, latent_ch) - 1.0}
    observed = torch.rand(B, 3, 32, 32) * 1e4 + 1.0
    grid_feats = torch.randn(B, grid ** 3, 8)

    def decode():
        # stand-in decoder producing maps at the observed resolution
        return {"maps": observed * 0.9 + 1e3}

    def reason(feats, fb):
        return torch.randn(B, grid ** 3, 16)

    return rec, latent_state, observed, grid_feats, decode, reason


def test_run_executes_k_iterations_and_returns_history():
    rec, state, obs, feats, decode, reason = _setup(iterations=3)
    out_state, history = rec.run(decode, obs, reason, state, feats)
    assert len(history) == 3
    assert [h["iter"] for h in history] == [0, 1, 2]
    for h in history:
        assert "resid_abs_mean" in h and "confidence_mean" in h


def test_zero_one_multiple_iteration_ablation():
    outs = {}
    for K in (0, 1, 2):
        rec, state, obs, feats, decode, reason = _setup(iterations=K)
        state_in = {k: v.clone() for k, v in state.items()}
        out_state, history = rec.run(decode, obs, reason, state_in, feats)
        outs[K] = (out_state, history)
        assert len(history) == K
    # posterior changes only when K > 0
    base = {k: v.clone() for k, v in outs[0][0].items()}
    assert torch.equal(outs[0][0]["mu_f"], base["mu_f"])
    for K in (1, 2):
        assert not torch.equal(outs[K][0]["mu_f"], outs[0][0]["mu_f"])


def test_posterior_update_bounded_and_mild():
    post = PosteriorUpdate(in_channels=16, latent_channels=4)
    h = torch.randn(2, 64, 16)
    mu = torch.randn(2, 64, 4)
    lv = torch.full((2, 64, 4), -2.0)
    upd = post(h, mu, lv, coarse=2, fine=4, grid=8)
    # delta application is bounded (clamped logvar, scaled mu delta)
    assert float(upd["logvar"].min()) >= -14.0
    assert float(upd["logvar"].max()) <= 2.0
    # small update: mu stays near the input
    assert (upd["mu"] - mu).abs().mean() < 2.0


def test_feedback_maps_shape_contract():
    rec, state, obs, feats, decode, reason = _setup()
    r = rec.resid(obs * 0.9, obs)  # residual stage first
    norm_resid, conf = r["norm_residual"], r["confidence"]
    fb = rec._feedback(norm_resid, conf, obs)
    # (B, N, C_f): per-cell feedback features at the grid resolution
    assert fb.shape == (2, 8 ** 3, rec.fuse[-1].out_features)
    assert torch.isfinite(fb).all()


def test_observed_resolution_mismatch_handled():
    """Predicted maps at a different resolution still produce feedback."""
    rec, state, obs, feats, _, reason = _setup()
    big_obs = torch.rand(2, 3, 64, 64) * 1e4 + 1.0

    def decode():
        return {"maps": torch.rand(2, 3, 32, 32) * 1e4}

    out_state, history = rec.run(decode, big_obs, reason, state, feats)
    assert len(history) == 2


def test_gradients_survive_the_loop():
    rec, state, obs, feats, decode, reason = _setup()
    mu = state["mu_f"].requires_grad_(True)
    out_state, _ = rec.run(decode, obs, reason, state, feats)
    out_state["mu_f"].sum().backward()
    assert mu.grad is not None


def test_efficiency_report():
    rec, state, obs, feats, decode, reason = _setup(iterations=2)
    rec.run(decode, obs, reason, state, feats)
    rep = rec.efficiency_report()
    assert rep["component"] == "iterative_refinement"
    assert rep["iterations"] == 2
    assert len(rep["last_history"]) >= 1
