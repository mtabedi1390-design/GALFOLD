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
from .contracts import (CapabilityError, CapabilityState, Modality, ModalityError,
                        OperatorContract, ReasonerMode, TeacherStatus)
from .adaptive_field import AdaptiveMassField, build_adaptive_field
from .data import GalaxyNpzDataset, verify_npz_convention
from .forward_operators import (CONTRACTS, InstrumentOperator,
                                  MassProjectionOperator,
                                  RadiativeTransferOperator,
                                  SyntheticObservationOperator)
from .image_encoder import MultiScaleSpectralEncoder
from .lifting import GeometryAwareLifting
from .model import GeoLiftHVAEPR
from .pairformer import SparsePairformer
from .particle import (HierarchicalParticleEncoder, ParticleTeacher,
                        RawTNGCutoutReader, volume_macro_particles)
from .residual import ObservationResidualConfidence
from .structure import MassConservingRefinement, MassField, StructureModule

__all__ = [
    "AdaptiveMassField", "build_adaptive_field", "CapabilityError",
    "CapabilityState", "CONTRACTS", "GeoLiftHVAEPR", "GalaxyNpzDataset",
    "GeometryAwareLifting", "HierarchicalParticleEncoder", "InstrumentOperator",
    "MassConservingRefinement", "MassField", "MassProjectionOperator",
    "Modality", "ModalityError", "MultiScaleSpectralEncoder",
    "ObservationResidualConfidence", "OperatorContract", "ParticleTeacher",
    "RadiativeTransferOperator", "RawTNGCutoutReader", "ReasonerMode",
    "SparsePairformer", "StructureModule", "SyntheticObservationOperator",
    "TeacherStatus", "verify_npz_convention", "volume_macro_particles",
]
