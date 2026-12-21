"""End-to-end contracts for the training pipeline and evaluation modes
(D-015/D-016).

Evidence covered here: reproducible runs, loss reduction on a small
synthetic problem, checkpoint round-trip, split leakage guards, the
mandatory prior-only vs posterior-assisted labelling, baseline comparison,
null-space (non-identifiability) bookkeeping, and recorded environment
metadata. Runtime is kept small (D=16, tens of steps).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.evaluation import (  # noqa: E402
    evaluate_null_space,
    evaluate_systems,
    mean_predictor_baseline,
    prepare_tensors,
)
from galfold.models.multiview_cvae3d import (  # noqa: E402
    MultiviewCVAE3D,
    MultiviewConfig,
)
from galfold.synthetic import assert_split_disjoint, build_dataset, split_ids  # noqa: E402
from galfold.training import (  # noqa: E402
    TrainConfig,
    environment_metadata,
    load_checkpoint,
    save_checkpoint,
    train_model,
)

D = 16


def _setup(n_systems: int = 24, seed: int = 3):
    ds = build_dataset(n_systems=n_systems, D=D, seed=seed, noise_frac=0.05)
    splits = split_ids(ds["system_ids"], seed=1)
    cfg = MultiviewConfig(
        out_vox=D, decoder_coarse=4, latent=8, feat_dim=16,
        encoder_channels=(8, 16), decoder_base=4, head_hidden=32, seed=0,
    )
    return ds, splits, cfg


def _model(cfg: MultiviewConfig) -> MultiviewCVAE3D:
    # explicit dtype: independent of whatever default dtype earlier tests
    # may have set (prepare_tensors emits float32)
    return MultiviewCVAE3D(cfg).to(torch.float32)


def _small_train_cfg(**kw) -> TrainConfig:
    base = dict(steps=80, batch_size=8, log_every=10, dtype="float32",
                kl_warmup_steps=40, seed=0)
    base.update(kw)
    return TrainConfig(**base)


# --------------------------------------------------------------------------
# training behaviour
# --------------------------------------------------------------------------
def test_training_reduces_loss_and_beats_nothing_trivially():
    """Final train loss must drop below the first logged train loss."""
    ds, splits, cfg = _setup()
    model = _model(cfg)
    res = train_model(model, ds, splits, _small_train_cfg())
    train_recs = [h for h in res["history"] if h["split"] == "train"]
    assert len(train_recs) >= 2
    first, last = train_recs[0], train_recs[-1]
    assert last["loss_total"] < first["loss_total"], (
        f"loss did not decrease: {first['loss_total']} -> "
        f"{last['loss_total']}"
    )
    # KL warmup actually ramps
    assert train_recs[0]["beta_kl"] < res["train_config"]["beta_kl"]
    assert last["beta_kl"] == pytest.approx(res["train_config"]["beta_kl"])
    # validation records are present and labelled
    val_recs = [h for h in res["history"] if h["split"] == "val"]
    assert val_recs and "prior_only" in val_recs[0]
    assert val_recs[0]["posterior_uses_target_summary"] is True
    assert res["best_val"] is not None
    assert res["best_val"]["split"] == "val"


def test_training_is_reproducible_for_fixed_seed():
    ds, splits, cfg = _setup()
    r1 = train_model(_model(cfg), ds, splits, _small_train_cfg(steps=20))
    r2 = train_model(_model(cfg), ds, splits, _small_train_cfg(steps=20))
    t1 = [h for h in r1["history"] if h["split"] == "train"]
    t2 = [h for h in r2["history"] if h["split"] == "train"]
    assert [h["step"] for h in t1] == [h["step"] for h in t2]
    assert [h["loss_total"] for h in t1] == [h["loss_total"] for h in t2]
    v1 = [h for h in r1["history"] if h["split"] == "val"]
    v2 = [h for h in r2["history"] if h["split"] == "val"]
    assert [h["prior_only"]["tv"] for h in v1] == \
           [h["prior_only"]["tv"] for h in v2]


def test_training_seed_changes_trajectory():
    ds, splits, cfg = _setup()
    r1 = train_model(_model(cfg), ds, splits,
                     _small_train_cfg(steps=20, seed=0))
    r2 = train_model(_model(cfg), ds, splits,
                     _small_train_cfg(steps=20, seed=99))
    t1 = [h for h in r1["history"] if h["split"] == "train"]
    t2 = [h for h in r2["history"] if h["split"] == "train"]
    assert t1[0]["loss_total"] != t2[0]["loss_total"]


def test_view_dropout_keeps_at_least_one_view():
    ds, splits, cfg = _setup()
    res = train_model(_model(cfg), ds, splits,
                      _small_train_cfg(steps=16, view_dropout_p=0.9,
                                       log_every=16))
    assert res["history"]  # completed without the "at least one view" error


def test_train_config_validation():
    with pytest.raises(ValueError, match="steps"):
        TrainConfig(steps=0).validate()
    with pytest.raises(ValueError, match="view_dropout_p"):
        TrainConfig(view_dropout_p=1.5).validate()
    with pytest.raises(ValueError, match="scheduler"):
        TrainConfig(scheduler="magic").validate()


# --------------------------------------------------------------------------
# checkpoints and metadata
# --------------------------------------------------------------------------
def test_checkpoint_roundtrip_identical_outputs(tmp_path):
    ds, splits, cfg = _setup()
    model = _model(cfg)
    res = train_model(model, ds, splits, _small_train_cfg(steps=16),
                      out_dir=str(tmp_path))
    path = tmp_path / "checkpoint.pt"
    assert path.exists()

    tensors = prepare_tensors(ds, {"val": splits["val"]})
    model.eval()
    with torch.no_grad():
        phi_a = model.encode_views(tensors["val"]["images"],
                                   tensors["val"]["view_mask"])
        gen = torch.Generator().manual_seed(0)
        _, prob_a, _ = model.sample_prior(phi_a, n_samples=3, generator=gen)

    ckpt, restored = load_checkpoint(str(path))
    assert ckpt["step"] == 16
    assert ckpt["model_config"]["out_vox"] == D
    assert "environment" in ckpt["metadata"]
    assert ckpt["metadata"]["dataset"]["units"].startswith("arbitrary")
    assert set(ckpt["metadata"]["splits"]) == {"train", "val", "test"}
    assert ckpt["train_config"]["steps"] == 16

    with torch.no_grad():
        phi_b = restored.encode_views(tensors["val"]["images"],
                                      tensors["val"]["view_mask"])
        gen = torch.Generator().manual_seed(0)
        _, prob_b, _ = restored.sample_prior(phi_b, n_samples=3,
                                             generator=gen)
    assert torch.equal(prob_a, prob_b)
    assert res["checkpoint"]["metadata"]["environment"]["torch"] == \
        environment_metadata()["torch"]


def test_environment_metadata_contents():
    meta = environment_metadata()
    for key in ("python", "platform", "torch", "numpy",
                "torch_cuda_available", "cpu_count"):
        assert key in meta
    assert meta["torch_cuda_available"] in ("True", "False")


def test_save_checkpoint_creates_parents(tmp_path):
    path = tmp_path / "nested" / "dir" / "ck.pt"
    save_checkpoint({"x": torch.zeros(1)}, str(path))
    assert path.exists()


# --------------------------------------------------------------------------
# evaluation mode separation and baselines
# --------------------------------------------------------------------------
def test_evaluation_modes_are_labelled_and_distinct():
    ds, splits, cfg = _setup()
    model = _model(cfg)
    tensors = prepare_tensors(ds, splits)
    prior = evaluate_systems(model, tensors["val"], mode="prior_only",
                             n_samples=4, seed=1)
    post = evaluate_systems(model, tensors["val"],
                            mode="posterior_assisted", seed=1)
    assert prior["mode"] == "prior_only"
    assert prior["uses_target_summary"] is False
    assert post["mode"] == "posterior_assisted"
    assert post["uses_target_summary"] is True
    for rec in (prior, post):
        m = rec["metrics"]
        for key in ("tv", "mass_rel_err", "projection_mse",
                    "sample_diversity_tv", "voxel_sample_std"):
            assert key in m
            assert np.isfinite(m[key])
        assert len(m["tv_per_system"]) == rec["n_systems"]
    # prior samples are genuinely stochastic; diversity recorded
    assert prior["metrics"]["sample_diversity_tv"] > 0
    with pytest.raises(ValueError, match="mode"):
        evaluate_systems(model, tensors["val"], mode="cheating")


def test_mean_predictor_baseline_uses_train_statistics_only():
    ds, splits, cfg = _setup()
    tensors = prepare_tensors(ds, splits)
    base = mean_predictor_baseline(tensors["train"], tensors["val"])
    assert base["mode"] == "mean_predictor"
    assert base["uses_target_summary"] is False
    # a constant predictor has zero sample diversity
    assert base["metrics"]["sample_diversity_tv"] == 0.0
    assert base["metrics"]["tv"] > 0


def test_baseline_projection_mse_zero_for_identical_train_eval():
    """Regression: projection metrics must compare the SAME quantity.

    If the predicted volume is projected in unit-probability space while
    the target ``clean_views`` are in mass units (the bug fixed in M1.6),
    a perfect mean predictor would score ~1 instead of ~0 here.
    """
    from galfold.forward import project_volume

    rng = np.random.default_rng(0)
    one = rng.random((8, 8, 8))
    one /= one.sum()
    vol = np.repeat(one[None], 6, axis=0)   # all systems identical
    frac = vol.reshape(6, -1).copy()
    log_mass = np.full(6, np.log(50.0))
    clean = np.stack(
        [[vol[i].sum(axis=a) for a in (0, 1, 2)] for i in range(len(vol))],
        axis=0,
    )  # (n, 3, 8, 8) mass-unit projections per system
    clean = clean * np.exp(log_mass)[:, None, None, None]
    t = {
        "target_frac": torch.as_tensor(frac, dtype=torch.float32),
        "log_mass_true": torch.as_tensor(log_mass, dtype=torch.float32),
        "clean_views": torch.as_tensor(clean, dtype=torch.float32),
    }
    base = mean_predictor_baseline(t, t)
    assert base["metrics"]["tv"] == pytest.approx(0.0, abs=1e-6)
    assert base["metrics"]["mass_rel_err"] == pytest.approx(0.0, abs=1e-6)
    assert base["metrics"]["projection_mse"] == pytest.approx(0.0, abs=1e-4)


def test_null_space_invariance_and_floor_bookkeeping():
    ds, splits, cfg = _setup()
    model = _model(cfg)
    tensors = prepare_tensors(ds, splits)
    rec = evaluate_null_space(model, tensors["val"], max_systems=4)
    # projection invariance must be exact (within float64/float32 rounding)
    assert rec["max_projection_invariance_error"] < 1e-9
    assert rec["mean_irreducible_floor"] > 0
    for r in rec["records"]:
        # the floor is a lower bound on worst-case error: model can't be
        # expected to beat it on BOTH members simultaneously
        assert r["model_max_tv"] >= 0
        assert r["irreducible_error_floor"] == pytest.approx(
            r["tv_between_pair_members"] / 2.0
        )
    assert "lower bound" in rec["note"]
    with pytest.raises(KeyError):
        evaluate_null_space(model, tensors["val"], axis="q")


def test_split_leakage_guard_used_by_pipeline():
    ds, _, _ = _setup(n_systems=12)
    good = split_ids(ds["system_ids"], seed=0)
    assert_split_disjoint(good)
    bad = dict(good)
    bad["val"] = np.concatenate([bad["val"], bad["train"][:1]])
    with pytest.raises(AssertionError, match="leakage"):
        assert_split_disjoint(bad)
