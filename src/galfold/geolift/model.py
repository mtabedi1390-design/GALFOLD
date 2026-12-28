"""GeoLift-HVAE-PR: the integrated model.

Composition (per docs/GEOLIFT_HVAE_PR_IMPLEMENTATION.md):

    Student path:   multi-view images -> MultiScaleSpectralEncoder ->
                    GeometryAwareLifting -> spatial Singles
    Teacher path:   particles -> HierarchicalParticleEncoder -> Teacher
                    singles/pairs (training only)
    Reasoner:       Singles (+ teacher in TEACHER_ASSISTED mode) (+ recycling
                    feedback) -> SparsePairformer -> fine features
    Probabilistic:  HierarchicalVariationalLatent -> StructureModule ->
                    mass-conserving MassField (+ refinement to target grid)
    Feedback loop:  MassProjectionOperator -> ObservationResidualConfidence ->
                    IterativeRefinement -> posterior update -> re-reason

Student inference runs with mode=STUDENT: no teacher object may be
constructed or HDF5 file opened (the integration test monkeypatches h5py
to prove it). The full forward returns the decoded field at the target
grid, predicted views, residuals/confidences, latent state, and
diagnostics.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn

from .contracts import ReasonerMode
from .image_encoder import MultiScaleSpectralEncoder
from .latent import HierarchicalVariationalLatent
from .lifting import GeometryAwareLifting
from .forward_operators import MassProjectionOperator
from .pairformer import SparsePairformer
from .recycling import IterativeRefinement, PosteriorUpdate
from .residual import ObservationResidualConfidence
from .structure import MassConservingRefinement, StructureModule


class GeoLiftHVAEPR(nn.Module):
    def __init__(self, image_size: int = 32, grid: int = 16, width: int = 48,
                 latent_channels: int = 16, coarse: int = 4, fine: int = 8,
                 target_grid: int = 32, half_extent: float = 16.13,
                 recycling_iterations: int = 2, pair_layers: int = 2,
                 n_bands: int = 4, feedback_channels: int = 4):
        super().__init__()
        self.image_size = image_size
        self.grid = grid
        self.target_grid = target_grid
        self.half_extent = half_extent
        self.fine = fine
        self.width = width
        self.feedback_channels = feedback_channels
        self.encoder = MultiScaleSpectralEncoder(width=width, n_bands=n_bands)
        self.lifting = GeometryAwareLifting(grid=grid, half_extent=half_extent)
        # reasoner input: image singles + teacher slot + feedback slot
        self.reasoner = SparsePairformer(
            grid=grid, in_channels=width + width + feedback_channels,
            width=width, layers=pair_layers)
        self.teacher_proj = nn.Sequential(  # projects teacher singles (2 ch)
            nn.Linear(2, width), nn.SiLU())
        self.latent = HierarchicalVariationalLatent(
            in_channels=width, latent_channels=latent_channels,
            coarse=coarse, fine=fine, grid=grid)
        self.structure = StructureModule(latent_channels=latent_channels)
        self.refinement = MassConservingRefinement(latent_channels=latent_channels)
        self.project = MassProjectionOperator()
        self.residual = ObservationResidualConfidence()
        self.posterior_update = PosteriorUpdate(width, latent_channels)
        self.recycling = IterativeRefinement(
            grid=grid, image_size=image_size, latent_channels=latent_channels,
            iterations=recycling_iterations, half_extent=half_extent,
            feedback_channels=feedback_channels)
        self.recycling.bind_posterior(self.posterior_update)
        self.mode_reasoning = ReasonerMode.STUDENT
        self.diagnostics: dict = {}

    # ---- paths -----------------------------------------------------------------

    def _lift(self, images, view_mask, band_ids, band_mask):
        feats = self.encoder(images, view_mask, band_ids, band_mask)
        return self.lifting(feats, self.image_size, view_mask=view_mask, scale=1)

    def _volume_from_field(self, field) -> torch.Tensor:
        """(B, target^3) masses -> dense (B, target, target, target)."""
        G = field["refined_to"]
        return field["masses"].view(-1, G, G, G)

    def decode(self, latent_out: dict) -> dict:
        out = self.structure(latent_out, half_extent=self.half_extent,
                             refinement=self.refinement,
                             target_grid=self.target_grid)
        field = out["field"]
        vol = self._volume_from_field(field)
        maps = self.project(vol)
        return {"field": field, "volume": vol, "maps": maps}

    def forward(self, images: torch.Tensor, view_mask: Optional[torch.Tensor] = None,
                band_ids: Optional[torch.Tensor] = None,
                band_mask: Optional[torch.Tensor] = None,
                teacher_states: Optional[dict] = None,
                observed: Optional[torch.Tensor] = None,
                mode: ReasonerMode = ReasonerMode.STUDENT,
                use_sample: bool = False) -> dict:
        """Full forward with the observation-feedback loop.

        teacher_states: dict from ParticleTeacher.supervise() — allowed
        only when mode is TEACHER_ASSISTED (training); STUDENT inference
        must pass None (enforced by the reasoner's contract).
        """
        B, V = images.shape[0], images.shape[1]
        if view_mask is None:
            view_mask = torch.ones(B, V, device=images.device)
        if band_ids is None:
            band_ids = torch.zeros(B, V, images.shape[2], dtype=torch.long,
                                    device=images.device)
        if band_mask is None:
            band_mask = torch.ones(B, V, images.shape[2], device=images.device)
        lifted = self._lift(images, view_mask, band_ids, band_mask)
        singles, coords = lifted["singles"], lifted["coords"]

        teacher_singles = None
        if teacher_states is not None:
            if mode is not ReasonerMode.TEACHER_ASSISTED:
                from .contracts import ModalityError
                raise ModalityError(
                    "teacher_states provided outside TEACHER_ASSISTED mode")
            fine = max(teacher_states.singles)
            arr = np.asarray(teacher_states.singles[fine])
            if arr.ndim == 2:  # single-sample states (N, 2)
                arr = np.repeat(arr[None], B, axis=0)
            t = torch.as_tensor(arr, dtype=singles.dtype)  # (B, N_t, 2)
            if t.shape[1] != singles.shape[1]:  # resample to grid cells
                t = _interp_teacher(t, fine, self.grid)
            teacher_singles = self.teacher_proj(t)

        def pad(feat, channels, dtype, device):
            if feat is not None and feat.shape[-1] == channels:
                return feat
            return torch.zeros(B, singles.shape[1], channels, dtype=dtype,
                               device=device)

        def reasoner_input(teacher=None, feedback=None):
            # constant-width input: image + teacher slot + feedback slot
            # (zero padding carries no information; the modality contract is
            # enforced before this point)
            return torch.cat([singles,
                               pad(teacher, self.width, singles.dtype, singles.device),
                               pad(feedback, self.feedback_channels, singles.dtype,
                                   singles.device)], dim=-1)

        def reason_once(teacher=None, feedback=None):
            r = self.reasoner(singles=reasoner_input(teacher, feedback),
                              coords=coords, mode=ReasonerMode.STUDENT)
            return r["singles"]

        h = reason_once(teacher_singles)
        latent_out = self.latent(h, sample=use_sample)

        def decode_current():
            return self.decode(latent_out)

        if observed is not None and self.recycling.iterations > 0:
            state = {"mu_f": latent_out["mu_f"], "logvar_f": latent_out["logvar_f"]}

            def decode_state():
                merged = dict(latent_out)
                merged["mu_f"] = state["mu_f"]
                merged["logvar_f"] = state["logvar_f"]
                merged["z_f"] = state["mu_f"]
                return self.decode(merged)

            def reason_fb(grid_feats, fb):
                r = self.reasoner(
                    singles=reasoner_input(teacher_singles, fb), coords=coords,
                    mode=ReasonerMode.STUDENT)
                return r["singles"]

            state, history = self.recycling.run(
                decode_state, observed, reason_fb, state, singles,
                view_mask=view_mask, diagnostics=[])
            latent_out["mu_f"] = state["mu_f"]
            latent_out["logvar_f"] = state["logvar_f"]
            latent_out["z_f"] = state["mu_f"]
            self.diagnostics["recycling"] = history
        else:
            self.diagnostics["recycling"] = []

        final = self.decode(latent_out)
        out = dict(final)
        out["latent"] = latent_out
        out["lifted"] = lifted
        if observed is not None:
            obs_r = observed
            if out["maps"].shape[-1] != observed.shape[-1]:
                obs_r = torch.nn.functional.interpolate(
                    observed, size=out["maps"].shape[-2:], mode="bilinear",
                    align_corners=False, antialias=True)
            r = self.residual(out["maps"], obs_r,
                              mask=view_mask.unsqueeze(-1).unsqueeze(-1))
            out["residual"] = r
        out["conservation_error"] = final["field"].conservation_error()
        out["reasoner_report"] = self.reasoner.efficiency_report()
        return out

    @torch.no_grad()
    def infer_student(self, images, view_mask=None, band_ids=None,
                      band_mask=None, observed=None) -> dict:
        """Student inference: observational inputs only, no teacher."""
        return self.forward(images, view_mask=view_mask, band_ids=band_ids,
                            band_mask=band_mask, teacher_states=None,
                            observed=observed,
                            mode=ReasonerMode.STUDENT, use_sample=False)

    def component_reports(self) -> dict:
        return {"encoder": "MultiScaleSpectralEncoder",
                "lifting": "GeometryAwareLifting",
                "reasoner": self.reasoner.efficiency_report(),
                "latent": self.latent.efficiency_report(),
                "structure": self.structure.efficiency_report(),
                "refinement": self.refinement.efficiency_report(),
                "recycling": self.recycling.efficiency_report()}


def _interp_teacher(t: torch.Tensor, L_src: int, grid: int) -> torch.Tensor:
    """Nearest-neighbor sample of teacher fine-grid features onto grid cells."""
    B, N, C = t.shape
    src = t.view(B, L_src, L_src, L_src, C).permute(0, 4, 1, 2, 3).reshape(B * C, 1, L_src, L_src, L_src)
    up = torch.nn.functional.interpolate(src, size=(grid,)*3, mode="nearest")
    return up.reshape(B, C, grid ** 3).permute(0, 2, 1)
