"""Run a reproducible Level 1 projection pilot on a synthetic Plummer sphere."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from galfold import CanonicalParticleCatalog, CosmologyMetadata, Provenance, project_stellar_mass, sample_so3


def sample_plummer(n: int, seed: int, scale_kpc: float) -> tuple[np.ndarray, np.ndarray]:
    """Draw particle positions from an isotropic Plummer spatial distribution."""
    rng = np.random.default_rng(seed)
    u = np.clip(rng.random(n), np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    radius = scale_kpc / np.sqrt(u ** (-2 / 3) - 1)
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    return radius[:, None] * direction, np.ones(n, dtype=np.float64)


def run(output_dir: Path, *, seed: int, particles: int) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Output path already exists: {output_dir}")
    xyz, masses = sample_plummer(particles, seed, scale_kpc=1.0)
    source_hash = hashlib.sha256(xyz.tobytes() + masses.tobytes()).hexdigest()
    catalog = CanonicalParticleCatalog(
        coordinates_physical_kpc=xyz,
        masses_msun=masses,
        particle_type="PartType4",
        provenance=Provenance(
            simulation="GALFOLD_SYNTHETIC_PLUMMER",
            run="controlled_fixture",
            snapshot=0,
            subhalo_id=0,
            source_uri="generated-in-memory",
            source_sha256=source_hash,
            source_coordinate_units="physical_kpc",
            source_mass_units="Msun",
            coordinate_origin="synthetic origin",
            centering_method="analytic distribution center",
            cosmology=CosmologyMetadata(1.0, 0.0, 0.6774),
        ),
    )
    catalog.validate()
    rotation = sample_so3(seed + 1)
    projected = project_stellar_mass(
        catalog.coordinates_physical_kpc,
        catalog.masses_msun,
        rotation=rotation,
        pixels=64,
        extent_kpc=(-8.0, 8.0),
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
        ).stdout.strip()
    )
    output_dir.mkdir(parents=True)
    np.savez_compressed(
        output_dir / "synthetic_projection_pilot.npz",
        Coordinates_physical_kpc=xyz,
        Masses_Msun=masses,
        Projected_intrinsic_stellar_mass_Msun=projected.mass_Msun,
        rotation_matrix=rotation,
    )
    manifest = {
        "experiment_id": output_dir.name,
        "status": "completed",
        "scope": "synthetic_level_1_geometric_projection_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_working_tree_dirty": dirty,
        "seed": seed,
        "particle_count": catalog.particle_count,
        "synthetic_model": "isotropic Plummer spatial profile; scale=1 physical kpc; equal particle masses",
        "rotation_matrix": rotation.tolist(),
        "projection": {
            "quantity": projected.quantity,
            "projection_level": projected.projection_level,
            "pixel_shape": list(projected.mass_Msun.shape),
            "extent_kpc": projected.extent_kpc,
            "pixel_size_kpc": projected.pixel_size_kpc,
            "input_mass_Msun": projected.input_mass_Msun,
            "in_grid_mass_Msun": projected.in_grid_mass_Msun,
            "out_of_grid_mass_Msun": projected.out_of_grid_mass_Msun,
            "deposited_mass_Msun": projected.deposited_mass_Msun,
            "deposition_error_Msun": projected.deposited_mass_Msun - projected.in_grid_mass_Msun,
        },
        "provenance": {
            "schema_name": catalog.schema_name,
            "schema_version": catalog.schema_version,
            "source_sha256": source_hash,
            "simulation": catalog.provenance.simulation,
            "stellar_light_or_telescope_observation": False,
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "artifacts": ["synthetic_projection_pilot.npz", "experiment_manifest.json"],
    }
    (output_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--particles", type=int, default=100_000)
    args = parser.parse_args()
    if args.particles < 1:
        parser.error("--particles must be positive")
    result = run(args.output_dir, seed=args.seed, particles=args.particles)
    print(json.dumps(result["projection"], indent=2))
    print(f"MANIFEST={args.output_dir / 'experiment_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
