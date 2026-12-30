"""GeoLift-HVAE-PR: full architecture package.

Components (see docs/GEOLIFT_HVAE_PR_IMPLEMENTATION.md for the required
topology and docs/GEOLIFT_HVAE_PR_STATUS.md for the evidence ledger):

- contracts: modalities, capability states, mode/teacher contracts
- image_encoder: multi-view multi-band multi-scale spectral encoder
- lifting: geometry-aware voxel/cell lifting (camera-frame aware)
- particle: hierarchical particle encoder + Particle Teacher (training only)
- pairformer: sparse single/pair/triangle geometric reasoner
- latent: hierarchical variational latent (coarse -> fine)
- structure: mass-conserving field decoder + refinement (exact splits)
- forward_operators: modality-aware differentiable operators + capability
  contracts (RT/instrument declared UNSUPPORTED)
- residual: observation residual + confidence
- recycling: iterative refinement loop
- adaptive_field: adaptive 1024^3 representation, 4096^3 queryable
- model: the integrated GeoLiftHVAEPR model
- data: verified npz data contract + leakage-safe splits
- training / evaluation: staged trainer and metrics
"""
from .contracts import (CapabilityError, CapabilityState, GeometryStatus, Modality, ModalityError,
                        OperatorContract, ReasonerMode, StudentInput, TeacherStatus)
from .adaptive_field import AdaptiveMassField, SparseOctreeRefiner
from .data import (GalaxyNpzDataset, RawCutoutDataset, SyntheticNativePopulation, dataset_info,
                   sample_galaxy, verify_npz_convention)
from .forward_operators import (CONTRACTS, InstrumentOperator, MassProjectionOperator,
                                OrthographicCameraProjection, RadiativeTransferEmulator,
                                RadiativeTransferOperator, SyntheticObservationOperator)
from .geometry import axis_basis, npz_bases, orthonormal_basis, project_volume, random_bases
from .latent import HierarchicalVariationalLatent
from .lifting import GeometryAwareLifting, MultiScaleSpectralEncoder
from .model import GeoLiftHVAEPR
from .pairformer import SparsePairformer
from .particle import (HierarchicalParticleEncoder, ParticleTeacher, RawTNGCutoutReader,
                       refinement_targets, volume_macro_particles)
from .recycling import IterativeRefinement, PosteriorUpdate
from .residual import ObservationResidualConfidence
from .structure import MassConservingRefinement, MassField, SplitHead, StructureModule
from .training import GeoLiftTrainer

__all__ = [
    "AdaptiveMassField", "CapabilityError", "CapabilityState", "CONTRACTS", "GeoLiftHVAEPR",
    "GeoLiftTrainer", "GalaxyNpzDataset", "GeometryAwareLifting", "GeometryStatus",
    "HierarchicalParticleEncoder", "HierarchicalVariationalLatent", "InstrumentOperator",
    "IterativeRefinement", "MassConservingRefinement", "MassField", "MassProjectionOperator",
    "Modality", "ModalityError", "MultiScaleSpectralEncoder", "ObservationResidualConfidence",
    "OperatorContract", "OrthographicCameraProjection", "ParticleTeacher", "PosteriorUpdate",
    "RadiativeTransferEmulator", "RadiativeTransferOperator", "RawCutoutDataset",
    "RawTNGCutoutReader", "ReasonerMode", "SparseOctreeRefiner", "SparsePairformer",
    "SplitHead", "StudentInput", "StructureModule", "SyntheticNativePopulation",
    "SyntheticObservationOperator", "TeacherStatus", "axis_basis", "dataset_info",
    "npz_bases", "orthonormal_basis", "project_volume", "random_bases", "refinement_targets",
    "sample_galaxy", "verify_npz_convention", "volume_macro_particles",
]
