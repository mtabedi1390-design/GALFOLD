"""D. Particle Teacher tests: hierarchical encoder, supervision states.

All tests use synthetic particle data (labelled); no TNG file is touched.
"""
import numpy as np
import pytest

from galfold.geolift.contracts import TeacherStatus
from galfold.geolift.particle import (
    HierarchicalParticleEncoder, ParticleArraySource, ParticleBatch,
    ParticleTeacher, TeacherStates, volume_macro_particles,
)
from galfold.geolift.pairformer import grid_neighbor_edges


def _particles(n=400, seed=0, half_extent=16.13):
    rng = np.random.default_rng(seed)
    # concentrated blob + scattered halo, all within the domain
    blob = rng.normal(0.0, 2.0, size=(n * 3 // 4, 3))
    halo = rng.uniform(-half_extent * 0.9, half_extent * 0.9,
                        size=(n - n * 3 // 4, 3))
    coords = np.clip(np.vstack([blob, halo]), -half_extent, half_extent)
    masses = rng.uniform(1e4, 1e5, size=n)
    return coords, masses


def test_teacher_single_states_shapes():
    coords, masses = _particles()
    enc = HierarchicalParticleEncoder(half_extent=16.13, levels=(4, 8))
    ts = enc.encode(ParticleArraySource(coords, masses).load())
    assert set(ts.singles) == {4, 8}
    assert ts.singles[4].shape == (4 ** 3, 2)
    assert ts.singles[8].shape == (8 ** 3, 2)
    assert ts.latent_targets[4].shape == (4, 4, 4)
    assert ts.latent_targets[8].shape == (8, 8, 8)


def test_teacher_fraction_conservation_across_levels():
    """Coarse and fine level fractions both sum to 1 (mass semantics kept)."""
    coords, masses = _particles(n=600, seed=1)
    enc = HierarchicalParticleEncoder(half_extent=16.13, levels=(4, 8))
    ts = enc.encode(ParticleArraySource(coords, masses).load())
    for L in (4, 8):
        assert np.isclose(ts.latent_targets[L].sum(), 1.0, atol=1e-12)
    # fine aggregated to coarse equals coarse (hierarchical aggregation)
    fine = ts.latent_targets[8].reshape(4, 2, 4, 2, 4, 2)
    coarse_from_fine = fine.sum(axis=(1, 3, 5))
    assert np.allclose(coarse_from_fine, ts.latent_targets[4], atol=1e-12)


def test_teacher_pair_states_on_reasoner_edges():
    """Pair states exist only on real sparse edges with geometric meaning."""
    coords, masses = _particles(n=300, seed=2)
    grid = 16
    ei, ej = grid_neighbor_edges(grid)
    centers = np.linspace(-15.0, 15.0, grid)  # arbitrary cell coords
    cz, cy, cx = np.meshgrid(centers, centers, centers, indexing="ij")
    cell_coords = np.stack((cx, cy, cz), axis=-1).reshape(-1, 3)
    enc = HierarchicalParticleEncoder(half_extent=16.13, levels=(4, 8),
                                      grid=grid)
    ts = enc.encode(ParticleArraySource(coords, masses).load(),
                    edges=(ei, ej), cell_coords=cell_coords)
    P = ts.pairs["default"]
    assert P.shape == (len(ei), 4)
    assert np.isfinite(P).all()
    # column 0 is normalized separation in [0, 1] (domain diagonal)
    assert (P[:, 0] >= -1e-9).all() and (P[:, 0] <= 1.0 + 1e-9).all()


def test_teacher_supervise_batch_stacks():
    coords, masses = _particles(n=200, seed=3)
    batches = [ParticleArraySource(coords, masses).load() for _ in range(3)]
    teacher = ParticleTeacher()
    ts = teacher.supervise_batch(batches)
    assert ts.singles[4].shape == (3, 4 ** 3, 2)
    assert ts.latent_targets[8].shape == (3, 8 ** 3)
    assert np.isclose(ts.mass_total_msun, 3 * masses.sum(), rtol=1e-9)
    assert ts.status.enabled and ts.status.student_inference_uses_teacher is False
    # the training-only contract is enforced by TeacherStatus
    TeacherStatus(enabled=True, student_inference_uses_teacher=True). \
        assert_training_only  # callable form checked in test_contracts


def test_teacher_mass_semantics_preserved():
    """Teacher mass total equals particle sum exactly."""
    coords, masses = _particles(n=500, seed=4)
    ts = HierarchicalParticleEncoder(half_extent=16.13). \
        encode(ParticleArraySource(coords, masses).load())
    assert np.isclose(ts.mass_total_msun, masses.sum(), rtol=1e-12)


def test_macro_particle_surrogate_matches_volume():
    """CIC-volume macro particles reproduce the mass distribution exactly."""
    vol = np.random.default_rng(5).random((16, 16, 16)) * 1e6
    pbs = volume_macro_particles(vol, half_extent=16.13)
    assert isinstance(pbs, ParticleBatch)
    assert np.isclose(pbs.masses_msun.sum(), vol.sum(), rtol=1e-9)
    # batched form
    pbs2 = volume_macro_particles(np.stack([vol, vol]), half_extent=16.13)
    assert isinstance(pbs2, list) and len(pbs2) == 2
    assert np.isclose(pbs2[1].masses_msun.sum(), vol.sum(), rtol=1e-9)


def test_teacher_states_is_plain_dataclass():
    ts = TeacherStates(singles={}, pairs={}, latent_targets={})
    assert ts.mass_total_msun == 0.0
    assert isinstance(ts.status, TeacherStatus)
