# GeoLift-HVAE-PR — Architecture Implementation Brief

This document is the implementation brief for the architecture agreed for GALFOLD. The accompanying architecture diagram is the visual source of truth; this file records its required topology.

## Required architecture

**Image / Student path**  
Multi-view, Multi-band Images → Multi-scale Spectral Image Encoder → Geometry-aware Voxel / Cell Lifting → Spatial Single Representations.

**Particle / Teacher path**  
Raw HDF5 Particle Data → Hierarchical Particle Encoder → Particle Teacher: Single + Pair States.  
The Teacher supplies privileged supervision during training only; it must not be required or accessed during Student inference.

**Geometric reasoning core**  
Image-derived Spatial Single representations, Teacher Single + Pair states during training, and Recycling feedback enter the Sparse Pairformer / Geometric Reasoner. Implement actual sparse Single/Pair geometric reasoning—not a generic Transformer renamed Pairformer.

**Probabilistic reconstruction**  
Sparse Pairformer / Geometric Reasoner → Hierarchical Variational Latent → Structure Module: Mass-conserving Field Decoder.

**Observation-feedback loop**  
Decoded field → Differentiable Forward Operator → Observation Residual + Confidence → Recycling / Iterative Refinement → Sparse Pairformer / Geometric Reasoner.

**Resolution hierarchy**  
Structure Module → Adaptive 1024³ Representation → Mass-conserving Refinement → 4096³ Queryable High-resolution Field. The 4096³ field must be adaptive/queryable; do not materialize a dense 4096³ tensor.

## Scientific invariants

- Primary target: intrinsic 3D stellar mass density from genuine TNG PartType4 stars (GFM_StellarFormationTime > 0).
- Keep intrinsic stellar mass, projected mass maps, SKIRT radiative-transfer images and telescope observations semantically distinct. Never compare mass directly with optical intensity.
- HDF5 particle data are Teacher-only training information. Student inference must operate from observational inputs alone.
- Preserve spatial information through image encoding and geometry-aware lifting. Respect the existing camera-frame audit; unresolved conventions remain unverified.
- Represent uncertainty meaningfully; the inverse problem is not uniquely identifiable.
- Enforce parent-to-child mass conservation through every refinement level.
- Keep dark-matter reconstruction separate from this stellar-mass objective.

## Implementation directive

Inspect the current repository, branches, existing GALFOLD implementations, data contracts, tests and experiment records before changing code. Reuse validated components; do not rebuild working infrastructure or replace this architecture with a simpler one.

Implement and integrate every component and connection above. Use the available GitHub repository and Kaggle environment directly: verify actual access, inspect available data and accelerators, and run real experiments where feasible. Do not assume GPU/TPU availability or claim execution without logs.

Work on an isolated branch, preserve existing work, test each component and the integrated Student path, and commit the implementation. Do not stop at an audit, proposal, toy prototype or disconnected modules.

Report evidence separately as implemented, unit-tested, integration-tested, real-data-tested, GPU-executed, trained and independently validated. Never present synthetic tests as real-data results or implementation as scientific validation.
