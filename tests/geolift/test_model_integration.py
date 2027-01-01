"""Category D/J: integrated model, Teacher/Student isolation, recycling, adaptive export,
hierarchical supervision; plus training/evaluation pipeline behaviour."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch extra not installed; geolift tests need torch")

from galfold.geolift.config import smoke_config
from galfold.geolift.contracts import Modality, ModalityError, ReasonerMode
from galfold.geolift.data import SyntheticNativePopulation, batch_collate
from galfold.geolift.evaluation import (ablation_report, aggregate, calibration_report, evaluate_baselines,
                                        evaluate_dataset, tv_distance)
from galfold.geolift.model import GeoLiftHVAEPR
from galfold.geolift.particle import HierarchicalParticleEncoder, ParticleTeacher, volume_macro_particles
from galfold.geolift.training import GeoLiftTrainer


def _model(cfg=None, **kw):
    cfg = cfg or smoke_config()
    cfg.image_size = cfg.image_size or cfg.target_grid
    torch.manual_seed(0)
    return GeoLiftHVAEPR(**{**cfg.model_kwargs(), **kw}), cfg


def _batch(n=2, G=16, particles=True):
    ds = SyntheticNativePopulation(n_galaxies=30, split="train", target_grid=G, image_size=G,
                                   realisations_per_family=1, return_particles=particles, max_particles=40_000)
    ds.split_indices = ds.split_indices[:n]
    return batch_collate([ds[i] for i in range(n)]), ds


def test_full_forward_backward_student_mode_all_components_connected():
    m, cfg = _model()
    m.recycling.iterations = 2
    batch, _ = _batch()
    out = m(batch["images"], observed=batch["views_mass"], view_bases=batch["view_bases"])
    G = m.target_grid
    assert out["volume"].shape == (2, G, G, G) and out["maps"].shape == (2, 3, G, G)
    assert out["pairs"].shape[0] == 2 and out["pairs"].shape[2] == m.width
    assert out["reasoner_singles"].shape == (2, m.grid ** 3, m.width)
    assert len(m.diagnostics["recycling"]) == 2
    assert float(out["conservation_error"]) < 1e-5
    assert out["modality"]["input"] == Modality.PROJECTED_SURFACE_MASS_2D.value
    assert out["modality"]["output"] == Modality.STELLAR_MASS_DENSITY_3D.value
    assert out["adaptive"] is None
    # total decoded mass equals exp(log_total): absolute scale enters once
    assert torch.allclose(out["volume"].sum(dim=(1, 2, 3)), torch.exp(out["field"]["log_total"]), rtol=1e-4)
    loss = (out["volume"].sum() + out["maps"].sum() + out["pairs"].sum() + out["latent"]["mu_f"].sum()
            + out["field"]["logvar_density"].sum())
    loss.backward()
    named = dict(m.named_parameters())
    for n in ["encoder.stem.0.weight", "encoder.levels.1.0.weight", "lifting.gate.0.weight",
              "lifting_coarse.4.gate.0.weight", "scale_proj.4.weight", "reasoner.in_proj.1.weight",
              "reasoner.blocks.0.tri_pair.1.weight", "reasoner.final_pair2single.1.weight",
              "latent.post_c.1.weight", "structure.root_head.3.weight", "structure.split.net.1.weight",
              "refinement.split.net.1.weight", "recycling.fuse.1.weight", "posterior_update.delta_mu.1.weight",
              "posterior_update.delta_logvar.3.weight"]:
        assert named[n].grad is not None and named[n].grad.abs().sum().item() > 0, n
    assert m.parameter_count()["total"] == sum(p.numel() for p in m.parameters())


def test_teacher_assisted_mode_uses_teacher_pairs_and_singles_and_hierarchy_loss():
    m, cfg = _model()
    batch, _ = _batch()
    teacher = ParticleTeacher(HierarchicalParticleEncoder(cfg.half_extent, levels=(cfg.coarse, cfg.fine), grid=cfg.grid,
                                                          refinement_levels=(cfg.coarse, cfg.fine, 2 * cfg.fine)))
    ts = teacher.supervise_batch(list(batch["particles"]), edges=m.edge_set(), cell_coords=m.cell_coords())
    assert ts.pairs["default"].shape[1] == m.reasoner.report["edges"]
    out = m(batch["images"], observed=batch["views_mass"], view_bases=batch["view_bases"],
            teacher_states=ts, mode=ReasonerMode.TEACHER_ASSISTED)
    hier = m.supervised_split_levels(out, ts)
    assert float(hier) > 0 and hier.requires_grad
    hier.backward()
    assert m.structure.split.net[1].weight.grad.abs().sum() > 0
    assert m.teacher_proj[1].weight.grad.abs().sum() > 0  # teacher singles reached the reasoner
    # teacher-assisted and student-only reasoner states differ
    out_s = m(batch["images"], observed=batch["views_mass"], view_bases=batch["view_bases"])
    assert not torch.allclose(out["reasoner_singles"], out_s["reasoner_singles"])


def test_teacher_states_are_rejected_in_student_mode_and_no_hdf5_at_inference(monkeypatch):
    m, cfg = _model()
    batch, _ = _batch()
    teacher = ParticleTeacher(HierarchicalParticleEncoder(cfg.half_extent, grid=cfg.grid))
    ts = teacher.supervise_batch(volume_macro_particles(batch["volume"].numpy(), cfg.half_extent))
    with pytest.raises(ModalityError):
        m(batch["images"], teacher_states=ts, mode=ReasonerMode.STUDENT)
    # Student inference must never open an HDF5 file
    import h5py

    def _trap(*a, **k):
        raise AssertionError("HDF5 accessed during Student inference")
    monkeypatch.setattr(h5py, "File", _trap)
    out = m.infer_student(batch["images"], observed=batch["views_mass"], view_bases=batch["view_bases"])
    assert out["volume"].shape[0] == 2


def test_random_cameras_end_to_end():
    m, cfg = _model(n_views=4, image_size=24)   # n_views = maximum views; fewer via view_mask
    m.image_half_extent = 16.13 * 1.8
    ds = SyntheticNativePopulation(n_galaxies=6, split="train", target_grid=16, image_size=24, random_cameras=True,
                                   n_views=4, realisations_per_family=1, max_particles=30_000)
    b = batch_collate([ds[i] for i in range(2)])
    out = m(b["images"], observed=b["views_mass"], view_bases=b["view_bases"])
    assert out["maps"].shape == (2, 4, 24, 24)
    assert torch.allclose(out["maps"].sum(dim=(-2, -1)), out["volume"].sum(dim=(-3, -2, -1))[:, None], rtol=1e-3)


def test_adaptive_export_conserves_mass_and_round_trips_to_the_dense_field():
    m, cfg = _model()
    batch, _ = _batch()
    out = m.infer_student(batch["images"], observed=batch["views_mass"], view_bases=batch["view_bases"],
                          refine_adaptive=True)
    for b, f in enumerate(out["adaptive"]):
        st = f.stats()
        assert st["max_level"] >= int(np.log2(m.target_grid)) and f.conservation_error() < 1e-5
        assert abs(f.total_mass() - float(out["volume"][b].sum())) / float(out["volume"][b].sum()) < 1e-5
        base = int(np.log2(m.target_grid))
        back = f.extract_subvolume(((-f.half_extent,) * 3, (f.half_extent,) * 3), level=base)
        assert np.abs(back - out["volume"][b].detach().numpy()).sum() / float(out["volume"][b].sum()) < 1e-5


def test_recycling_ablation_changes_the_field_and_iterates():
    m, cfg = _model()
    batch, _ = _batch()
    m.recycling.iterations = 0
    o0 = m.infer_student(batch["images"], observed=batch["views_mass"])
    m.recycling.iterations = 2
    o2 = m.infer_student(batch["images"], observed=batch["views_mass"])
    assert len(m.diagnostics["recycling"]) == 2
    assert not torch.allclose(o0["volume"], o2["volume"])
    assert float(o2["conservation_error"]) < 1e-5


def test_uncertainty_is_separate_from_mass_and_positive():
    m, cfg = _model()
    batch, _ = _batch()
    out = m.infer_student(batch["images"], observed=batch["views_mass"])
    lv = out["field"]["logvar_density"]
    assert lv.shape == out["field"]["masses"].shape and torch.isfinite(lv).all()
    assert (torch.exp(0.5 * lv) > 0).all()
    assert torch.isfinite(out["field"]["log_sigma_total"]).all() and (torch.exp(out["field"]["log_sigma_total"]) > 0).all()


def test_trainer_runs_curriculum_validation_checkpoint_and_resume(tmp_path):
    cfg = smoke_config()
    cfg.epochs = 3; cfg.teacher_epochs = 1; cfg.distill_epochs = 1; cfg.batch_size = 2; cfg.log_every = 1000
    cfg.target_grid = 16; cfg.image_size = 16; cfg.grid = 8; cfg.amp = False
    m = GeoLiftHVAEPR(**cfg.model_kwargs())
    ds = SyntheticNativePopulation(n_galaxies=60, split="train", target_grid=16, image_size=16, return_particles=True,
                                   realisations_per_family=1, max_particles=40_000)
    ds.split_indices = ds.split_indices[:6]
    val = SyntheticNativePopulation(n_galaxies=60, split="validation", target_grid=16, image_size=16,
                                    realisations_per_family=1, max_particles=40_000)
    tr = GeoLiftTrainer(m, cfg, str(tmp_path / "run"), device="cpu", train_ds=ds, val_ds=val)
    res = tr.train()
    assert res["steps"] == 9 and tr.best["epoch"] >= 0
    assert (tmp_path / "run" / "checkpoint_best.pt").exists() and (tmp_path / "run" / "checkpoint_last.pt").exists()
    events = [json.loads(l) for l in open(tmp_path / "run" / "events.jsonl")]
    stages = {e["epoch"]: e["stage"] for e in events if e["event"] == "epoch"}
    assert stages == {0: "teacher_assisted", 1: "student", 2: "refinement"}
    assert all(float(e["conservation_err"]) < 1e-5 for e in events if e["event"] == "epoch")
    assert any(e["event"] == "validation" and "val_tv" in e for e in events)
    # resume continues from the stored epoch/step with identical weights
    m2 = GeoLiftHVAEPR(**cfg.model_kwargs())
    tr2 = GeoLiftTrainer(m2, cfg, str(tmp_path / "run"), device="cpu", train_ds=ds, val_ds=val)
    tr2.load_checkpoint(str(tmp_path / "run" / "checkpoint_last.pt"))
    assert tr2.epoch == 3 and tr2.step == 9
    for a, b in zip(m.parameters(), m2.parameters()):
        assert torch.equal(a, b)


def test_evaluation_metrics_baselines_ablations_and_calibration():
    m, cfg = _model()
    batch, _ = _batch(n=3)
    ds = SyntheticNativePopulation(n_galaxies=30, split="test", target_grid=16, image_size=16,
                                   realisations_per_family=1, max_particles=40_000)
    ds.split_indices = ds.split_indices[:3]
    loader = torch.utils.data.DataLoader(ds, batch_size=3, collate_fn=batch_collate)
    rep = evaluate_dataset(m, loader, device="cpu", half_extent=cfg.half_extent, with_ablation=True,
                           train_volumes=batch["volume"])
    agg = rep["aggregate"]
    for k in ("mean_tv", "mean_mass_rel_err", "mean_view_rel_mse", "mean_profile_mae", "mean_coverage_2sigma", "mean_conservation_err"):
        assert k in agg and np.isfinite(agg[k])
    assert agg["n_galaxies"] == 3 and len(rep["ids"]) == 3
    abl = rep["baselines_and_ablations"]
    for k in ("projection_average_tv", "views_1_tv", "views_3_tv", "recycling_0_tv", "recycling_1_tv",
              "adaptive_conservation_err_max", "adaptive_base_roundtrip_rel_err"):
        assert k in abl
    assert abl["adaptive_conservation_err_max"] < 1e-5 and abl["adaptive_base_roundtrip_rel_err"] < 1e-5
    # baselines are geometric null models, not the model
    base = evaluate_baselines(batch, 16)
    assert 0 <= base["projection_average_tv"] <= 1 and abs(base["projection_average_mass_rel_err"]) < 1e-4
    # calibration report: a perfectly known field with tiny sigma is over-confident; huge sigma under-confident
    v = batch["volume"].clamp(min=0); v = v / v.sum(dim=(1, 2, 3), keepdim=True)
    tight = torch.full_like(v, -30.0); wide = torch.full_like(v, 10.0)
    assert calibration_report(v.reshape(3, -1), v.reshape(3, -1), tight.reshape(3, -1))["coverage_1sigma"] == 1.0
    noisy = v * (1 + 0.5 * torch.randn_like(v))
    r_t = calibration_report(v.reshape(3, -1), noisy.reshape(3, -1), tight.reshape(3, -1))
    r_w = calibration_report(v.reshape(3, -1), noisy.reshape(3, -1), wide.reshape(3, -1))
    assert r_t["coverage_1sigma"] < r_w["coverage_1sigma"] and r_w["ece"] > 0.1
    assert 0 <= tv_distance(v[0], v[0]) < 1e-6
    rows = aggregate([{"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 4.0}])
    assert rows == {"mean_a": 2.0, "mean_b": 3.0, "n_galaxies": 2}
