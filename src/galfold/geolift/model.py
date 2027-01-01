"""GeoLift-HVAE-PR: the integrated model (v2).

Architecture graph (docs/GEOLIFT_HVAE_PR_IMPLEMENTATION.md):

    Student path      images (B,V,Cb,H,W) + cameras -> MultiScaleSpectralEncoder
                      -> GeometryAwareLifting (real camera bases, reliability-gated
                         view fusion) -> spatial Singles (B, G^3, W+2)
    Teacher path      particles -> ParticleTeacher -> Single (B, G^3, 8) + Pair
                      (B, E, 4) states -- TEACHER_ASSISTED training only
    Reasoner          Singles (+ feedback) (+ teacher slots) -> SparsePairformer
                      (RBF pair geometry, triangle->pair updates) -> h, pairs
    Probabilistic     HierarchicalVariationalLatent (conditional prior) ->
                      StructureModule (exact softmax splits) -> MassConservingRefinement
                      (to target grid) -> mass field + density uncertainty
    Feedback          field -> OrthographicCameraProjection (real cameras) ->
                      ObservationResidualConfidence -> IterativeRefinement ->
                      re-reason + posterior update -> re-decode
    Resolution        decoded grid -> SparseOctreeRefiner -> sparse octree with
                      nominal level 10 (1024^3) and queryable level 12 (4096^3)

STUDENT inference never touches Teacher objects or HDF5 files (the
integration test monkeypatches h5py). Every tensor carries an explicit
modality; mass projections are never compared with RT intensity.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
from torch import nn

from .adaptive_field import AdaptiveMassField, SparseOctreeRefiner, build_adaptive_field
from .contracts import Modality, ModalityError, ReasonerMode, StudentInput
from .forward_operators import OrthographicCameraProjection
from .geometry import axis_basis, pixel_coords
from .latent import HierarchicalVariationalLatent, pool_cells_to_level
from .lifting import GeometryAwareLifting, MultiScaleSpectralEncoder
from .pairformer import SparsePairformer
from .particle import PAIR_FEATURES, SINGLE_FEATURES
from .recycling import IterativeRefinement, PosteriorUpdate
from .residual import ObservationResidualConfidence
from .structure import MassConservingRefinement, StructureModule


class GeoLiftHVAEPR(nn.Module):
    def __init__(self, image_size: int = 32, grid: int = 16, width: int = 48,
                 latent_channels: int = 16, coarse: int = 4, fine: int = 8,
                 target_grid: int = 32, half_extent: float = 16.13,
                 recycling_iterations: int = 2, pair_layers: int = 2,
                 n_bands: int = 4, feedback_channels: int = 4, n_views: int = 3,
                 extra_per_node: int = 8, use_teacher_slots: bool = True,
                 phys_cell_kpc: float = 0.31, adaptive_levels: int = 7,
                 image_half_extent: Optional[float] = None):
        super().__init__()
        self.image_size, self.grid, self.target_grid = image_size, grid, target_grid
        # physical half-extent of the image plane (defaults to the box half-extent,
        # the npz convention; rotated cameras need sqrt(3) * half_extent or more)
        self.image_half_extent = float(image_half_extent) if image_half_extent else float(half_extent)
        self.half_extent, self.width = half_extent, width
        self.feedback_channels = feedback_channels
        self.phys_cell_kpc = phys_cell_kpc
        self.n_views = n_views
        self.encoder = MultiScaleSpectralEncoder(in_channels=1, width=width, n_bands=n_bands)
        self.lifting = GeometryAwareLifting(grid=grid, half_extent=half_extent, width=width)
        self.scales_used = (1, 2, 4)
        # one lifting block per encoder scale (gates sized to that scale's channels)
        self.lifting_coarse = nn.ModuleDict({
            str(sc): GeometryAwareLifting(grid=grid, half_extent=half_extent, width=self.encoder.out_channels[i])
            for i, sc in enumerate(self.scales_used) if sc != 1})
        # project each coarser scale's lifted features (W_s + 2) onto the fine width
        self.scale_proj = nn.ModuleDict({str(sc): nn.Linear(self.encoder.out_channels[i] + 2, width + 2)
                                         for i, sc in enumerate(self.scales_used) if sc != 1})
        ts = SINGLE_FEATURES if use_teacher_slots else 0
        tp = PAIR_FEATURES if use_teacher_slots else 0
        self.reasoner = SparsePairformer(grid=grid, in_channels=width + 2 + feedback_channels,
                                         width=width, layers=pair_layers,
                                         teacher_single_channels=ts, teacher_pair_channels=tp,
                                         extra_per_node=extra_per_node)
        self.teacher_proj = nn.Sequential(nn.LayerNorm(SINGLE_FEATURES), nn.Linear(SINGLE_FEATURES, width),
                                          nn.SiLU(), nn.Linear(width, SINGLE_FEATURES)) if use_teacher_slots else None
        self.latent = HierarchicalVariationalLatent(in_channels=width, latent_channels=latent_channels,
                                                    coarse=coarse, fine=fine, grid=grid)
        self.structure = StructureModule(latent_channels=latent_channels)
        self.refinement = MassConservingRefinement(latent_channels=latent_channels)
        self.refiner = SparseOctreeRefiner(latent_channels=latent_channels, split_head=self.structure.split)
        self.project = OrthographicCameraProjection(half_extent=half_extent)
        self.residual = ObservationResidualConfidence()
        self.posterior_update = PosteriorUpdate(width, latent_channels)
        self.recycling = IterativeRefinement(grid=grid, image_size=image_size,
                                             latent_channels=latent_channels,
                                             iterations=recycling_iterations,
                                             half_extent=half_extent, n_views=n_views,
                                             feedback_map_channels=3)
        self.recycling.bind_posterior(self.posterior_update)
        self.register_buffer("npz_bases", torch.stack([axis_basis(a) for a in range(3)]), persistent=False)
        self.adaptive_levels = adaptive_levels
        self.activation_checkpointing = False  # recompute recycling passes in backward (training only)
        self.mode_reasoning = ReasonerMode.STUDENT
        self.diagnostics: dict = {}
        self.modality_in = Modality.PROJECTED_SURFACE_MASS_2D
        self.modality_out = Modality.STELLAR_MASS_DENSITY_3D

    # ---- helpers ---------------------------------------------------------------
    def edge_set(self):
        """Sparse edge set of the reasoner (for the Teacher's pair states)."""
        return (self.reasoner.ei.detach().cpu().numpy(), self.reasoner.ej.detach().cpu().numpy())

    def cell_coords(self):
        return self.lifting.coords.detach().cpu().numpy()

    def _cameras(self, view_bases, B, V, device):
        if view_bases is None:
            return self.npz_bases.to(device)[[v % 3 for v in range(V)]].unsqueeze(0).expand(B, V, 3, 3)
        b = view_bases.to(device)
        if b.dim() == 2:
            b = b.unsqueeze(0)
        if b.shape[0] != B:
            b = b.unsqueeze(0).expand(B, -1, -1, -1) if b.dim() == 3 else b.expand(B, -1, -1, -1)
        return b.expand(B, V, 3, 3)

    def _teacher_tensors(self, teacher_states, B, device, dtype):
        """(B, N, 8) teacher singles and (B, E, 4) teacher pairs on the reasoner graph."""
        if teacher_states is None:
            return None, None
        singles = teacher_states.singles
        L = max(singles)
        arr = torch.as_tensor(np.asarray(singles[L]), dtype=dtype, device=device)
        if arr.dim() == 2:
            arr = arr.unsqueeze(0).expand(B, -1, -1)
        ts = self._resample_cells(arr, L)
        if self.teacher_proj is not None:
            ts = self.teacher_proj(ts)
        pairs = teacher_states.pairs.get("default")
        tp = None
        if pairs is not None:
            tp = torch.as_tensor(np.asarray(pairs), dtype=dtype, device=device)
            if tp.dim() == 2:
                tp = tp.unsqueeze(0).expand(B, -1, -1)
        return ts, tp

    def _resample_cells(self, t: torch.Tensor, L: int) -> torch.Tensor:
        """(B, L^3, C) teacher cells -> (B, G^3, C) on the reasoner grid (nearest)."""
        B, N, C = t.shape
        G = self.grid
        if L == G:
            return t
        src = t.view(B, L, L, L, C).permute(0, 4, 1, 2, 3).reshape(B * C, 1, L, L, L)
        up = torch.nn.functional.interpolate(src, size=(G, G, G), mode="nearest")
        return up.reshape(B, C, G ** 3).permute(0, 2, 1)

    def _decode(self, latent_out: dict) -> dict:
        out = self.structure(latent_out, half_extent=self.half_extent,
                             refinement=self.refinement, target_grid=self.target_grid)
        return out["field"]

    def _project(self, vol: torch.Tensor, bases) -> torch.Tensor:
        # predicted maps live on the input image grid (n_pix = image_size) and extent
        self.project.n_pix, self.project.image_half_extent = self.image_size, self.image_half_extent
        if bases is None:
            return self.project(vol, self.npz_bases.to(vol.device)[: self.n_views])
        return self.project(vol, bases)

    # ---- forward -----------------------------------------------------------------
    def forward(self, images: torch.Tensor, view_mask: Optional[torch.Tensor] = None,
                band_ids: Optional[torch.Tensor] = None, band_mask: Optional[torch.Tensor] = None,
                view_bases: Optional[torch.Tensor] = None, view_quality: Optional[torch.Tensor] = None,
                teacher_states=None, observed: Optional[torch.Tensor] = None,
                noise_sigma: Optional[torch.Tensor] = None,
                mode: ReasonerMode = ReasonerMode.STUDENT, use_sample: bool = False,
                refine_adaptive: bool = False, adaptive_cfg: Optional[dict] = None) -> dict:
        B, V, Cb, H, W = images.shape
        device = images.device
        if view_mask is None:
            view_mask = torch.ones(B, V, device=device)
        if band_ids is None:
            band_ids = torch.zeros(B, V, Cb, dtype=torch.long, device=device)
        if band_mask is None:
            band_mask = torch.ones(B, V, Cb, device=device)
        bases = self._cameras(view_bases, B, V, device)
        ihe = self.image_half_extent  # physical half-extent covered by the images

        # Mixed precision: only the encoder / lifting / reasoner run under autocast;
        # every mass-bearing computation (decoder, projection, recycling arithmetic,
        # losses) runs in fp32 because stellar masses ~1e10 Msun overflow fp16.
        amp_dtype = getattr(self, "amp_dtype", None)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float16,
                            enabled=amp_dtype is not None):
            feats = self.encoder(images, view_mask, band_ids, band_mask, bases, view_quality)
            # multi-scale lifting: every encoder scale is back-projected through the real
            # cameras and fused (scale 1 = detail, 2/4 = context); no scale is discarded
            lifted = self.lifting(feats, H, ihe, bases, view_mask, view_quality, scale=1)
            singles, coords = lifted["singles"].float(), lifted["coords"]
            ctx = [self.scale_proj[str(sc)](self.lifting_coarse[str(sc)](feats, H // sc, ihe, bases, view_mask, view_quality, scale=sc)["singles"].float())
                   for sc in self.scales_used if sc != 1]
            if ctx:
                singles = singles + torch.stack(ctx).sum(0)

        if teacher_states is not None and mode is not ReasonerMode.TEACHER_ASSISTED:
            raise ModalityError("teacher_states provided outside TEACHER_ASSISTED mode")
        ts, tp = (None, None)
        if teacher_states is not None:
            ts, tp = self._teacher_tensors(teacher_states, B, device, singles.dtype)

        def reasoner_input(feedback=None):
            if feedback is None:
                z = torch.zeros(B, singles.shape[1], self.feedback_channels, device=device, dtype=singles.dtype)
                return torch.cat([singles, z], dim=-1)
            return torch.cat([singles, feedback], dim=-1)

        def reason(grid_feats=None, feedback=None):
            # grid_feats are the closed-over lifted singles (recycling passes None)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float16,
                                enabled=amp_dtype is not None):
                if ts is not None:
                    t_ = ts.float(); tp_ = tp.float() if tp is not None else None
                else:
                    t_, tp_ = None, None
                r = self.reasoner(singles=reasoner_input(feedback).float(), coords=coords,
                                  teacher_singles=t_, teacher_pairs=tp_, mode=mode)
            return {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in r.items()}

        def reason_tb(grid_feats=None, feedback=None):  # recycling callback: tensor out
            return reason(feedback=feedback)["singles"]

        r0 = reason()
        latent_out = self.latent(r0["singles"], sample=use_sample)

        def decode_state(state=None) -> dict:
            merged = dict(latent_out)
            if state is not None:
                merged["mu_f"] = state["mu_f"]; merged["logvar_f"] = state["logvar_f"]
                merged["z_f"] = state["mu_f"] if not use_sample else state["z_f"]
            field = self._decode(merged)
            G = field["refined_to"]
            vol = field["masses"].view(-1, G, G, G)
            maps = self._project(vol, bases if view_bases is not None else None)
            return {"field": field, "volume": vol, "maps": maps}

        if observed is not None and self.recycling.iterations > 0:
            state = {"mu_f": latent_out["mu_f"], "logvar_f": latent_out["logvar_f"],
                     "z_f": latent_out["z_f"]}
            # Activation checkpointing of the recycling passes (opt-in, training only):
            # the decode and reasoner activations of every recycling iteration are
            # recomputed in backward instead of being kept. The state tensors are
            # passed explicitly so the recomputation sees the same inputs although
            # the recycling loop mutates ``state`` afterwards.
            if getattr(self, "activation_checkpointing", False) and self.training \
                    and torch.is_grad_enabled():
                def decode_ckpt(mu, lv, z):
                    return decode_state({"mu_f": mu, "logvar_f": lv, "z_f": z})

                def reason_ckpt(fb):
                    return reason(feedback=fb)["singles"]

                def decode_call():
                    return torch.utils.checkpoint.checkpoint(
                        decode_ckpt, state["mu_f"], state["logvar_f"], state["z_f"], use_reentrant=False)

                def reason_fb(grid_feats, fb):
                    return torch.utils.checkpoint.checkpoint(reason_ckpt, fb, use_reentrant=False)
            else:
                decode_call = lambda: decode_state(state)  # noqa: E731
                reason_fb = reason_tb  # recycling callback: tensor out
            state, history = self.recycling.run(
                decode_call, observed, reason_fb, state, None,
                view_mask=view_mask, diagnostics=[],
                view_bases=bases if view_bases is not None else None,
                image_half_extent=ihe, noise_sigma=noise_sigma)
            latent_out["mu_f"] = state["mu_f"]; latent_out["logvar_f"] = state["logvar_f"]
            latent_out["z_f"] = state["z_f"]
            self.diagnostics["recycling"] = history
        else:
            self.diagnostics["recycling"] = []

        final = decode_state()
        out = dict(final)
        out["latent"] = latent_out
        out["lifted"] = {"support": lifted["support"], "disagreement": lifted["disagreement"]}
        out["pairs"] = r0["pairs"]
        out["reasoner_singles"] = r0["singles"]
        if observed is not None:
            obs_r = observed
            if out["maps"].shape[-1] != observed.shape[-1]:
                from .recycling import resize_maps_mass_conserving
                obs_r = resize_maps_mass_conserving(observed, out["maps"].shape[-1])
            r = self.residual(out["maps"], obs_r, mask=view_mask.unsqueeze(-1).unsqueeze(-1),
                              noise_sigma=noise_sigma)
            out["residual"] = r
        out["conservation_error"] = final["field"].conservation_error()
        out["reasoner_report"] = self.reasoner.efficiency_report()
        out["modality"] = {"input": self.modality_in.value, "output": self.modality_out.value,
                           "forward_operator": "orthographic_mass_projection"}
        out["adaptive"] = None
        if refine_adaptive:
            out["adaptive"] = self.export_adaptive(final["field"], adaptive_cfg)
        return out

    @torch.no_grad()
    def export_adaptive(self, field: dict, cfg: Optional[dict] = None):
        """Sparse octree export of every sample (nominal 1024^3, queryable 4096^3)."""
        base_level = int(round(math.log2(field["refined_to"])))
        target = min(SparseOctreeRefiner.QUERY_LEVEL, base_level + max(1, self.adaptive_levels))
        cfg = {"max_cells_per_level": 4096, **(cfg or {})}
        fields = []
        for b in range(field["masses"].shape[0]):
            feats = field.get("features_refined", field["features"])
            ref = self.refiner.refine(field["masses"][b].detach().cpu(),
                                      feats[b].detach().cpu(),
                                      field["logvar_density"][b].detach().cpu(), base_level,
                                      target_level=target, cfg=cfg,
                                      half_extent=self.half_extent, phys_cell_kpc=self.phys_cell_kpc)
            fields.append(AdaptiveMassField.from_refinement(ref))
        return fields

    def supervised_split_levels(self, out: dict, teacher_states, max_level: Optional[int] = None) -> torch.Tensor:
        """Multinomial NLL of every hierarchy split against Teacher child fractions.

        ``teacher_states.refinement_targets[L]`` = (frac (B, L^3, 8), valid (B, L^3))
        for parent level L; the decoded hierarchy records ``frac`` (B, L^3, 8)
        for every 8-way split. Parents are weighted by their mass fraction so
        empty cells do not dominate. Statistically this is a multinomial
        likelihood over mass quanta — the interpretation is stated explicitly
        in the docs and is only applied at levels the particles resolve.
        """
        if teacher_states is None or not getattr(teacher_states, "refinement_targets", None):
            return torch.zeros((), device=out["volume"].device)
        # a split of level-L parents into 8 children is the hierarchy entry
        # whose *child* level is 2L
        hier = {int(s["L"]): s for s in out["field"]["hierarchy"] if s.get("frac") is not None}
        loss, n = None, 0
        for L, (tgt, valid) in teacher_states.refinement_targets.items():
            child_level = 2 * int(L)
            if child_level not in hier or (max_level is not None and int(L) > max_level):
                continue
            pred = hier[child_level]["frac"]  # (B, L^3, 8)
            t = torch.as_tensor(np.asarray(tgt), dtype=pred.dtype, device=pred.device)
            v = torch.as_tensor(np.asarray(valid), dtype=torch.bool, device=pred.device)
            if pred.shape[1] != t.shape[1]:
                continue
            parent_mass = hier[int(L)]["mass"].detach() if int(L) in hier else None
            if parent_mass is None or parent_mass.shape[1] != pred.shape[1]:
                continue
            w = parent_mass / parent_mass.sum(dim=1, keepdim=True).clamp(min=1e-30)
            nll = -(t * torch.log(pred.clamp(min=1e-8))).sum(dim=-1)  # (B, L^3)
            term = (w * nll * v).sum(dim=1) / (w * v).sum(dim=1).clamp(min=1e-30)
            loss = term.mean() if loss is None else loss + term.mean()
            n += 1
        if loss is None:
            return torch.zeros((), device=out["volume"].device)
        return loss / max(n, 1)

    def refiner_supervision(self, out: dict, teacher_states, max_cells: int = 4096,
                           structure_threshold: float = 0.05) -> dict:
        """Train the sparse octree refiner on the first split beyond the decoded grid.

        For a subsample of decoded cells the refiner predicts 8 child fractions
        (through its implicit child field); the Teacher supplies the particle-
        derived child fractions at the same level (multinomial mass-quanta NLL)
        and a gate target (1 where the children are non-uniform, i.e. where
        resolvable sub-structure exists). Only levels the particles resolve are
        supervised; deeper levels remain a learned prior.
        """
        field = out["field"]
        # teacher refinement targets are keyed by the parent grid's cells-per-axis
        base_cells = int(field["refined_to"])
        tgt = teacher_states.refinement_targets.get(base_cells) if teacher_states is not None else None
        if tgt is None:
            zero = torch.zeros((), device=out["volume"].device)
            return {"split_nll": zero, "gate_bce": zero}
        frac_t, valid = torch.as_tensor(np.asarray(tgt[0]), dtype=field["masses"].dtype, device=field["masses"].device), \
            torch.as_tensor(np.asarray(tgt[1]), dtype=torch.bool, device=field["masses"].device)
        feats = field.get("features_refined", field["features"])
        B, N, C = feats.shape
        flat_f = feats.reshape(B * N, C); flat_t = frac_t.reshape(B * N, 8); flat_v = valid.reshape(B * N)
        idx = torch.nonzero(flat_v).squeeze(-1)
        if idx.numel() == 0:
            zero = torch.zeros((), device=flat_f.device)
            return {"split_nll": zero, "gate_bce": zero}
        if idx.numel() > max_cells:
            sel = torch.randperm(idx.numel(), device=idx.device)[:max_cells]
            idx = idx[sel]
        pred = self.refiner.split_children(flat_f[idx])  # (n, 8) exact softmax
        split_nll = -(flat_t[idx] * torch.log(pred.clamp(min=1e-8))).sum(-1).mean()
        pos = self.refiner.child_positions(flat_f.device, flat_f.dtype).unsqueeze(0).expand(idx.shape[0], -1, -1).reshape(-1, 3)
        gate = self.refiner.gate(flat_f[idx].unsqueeze(1).expand(-1, 8, -1).reshape(-1, C), pos).reshape(-1, 8)
        gate_target = ((flat_t[idx] - 1.0 / 8.0).abs().sum(-1) > structure_threshold).float()
        gate_bce = torch.nn.functional.binary_cross_entropy(gate[:, 0], gate_target)
        return {"split_nll": split_nll, "gate_bce": gate_bce}

    @torch.no_grad()
    def infer_student(self, images, view_mask=None, band_ids=None, band_mask=None,
                      view_bases=None, view_quality=None, observed=None, refine_adaptive=False) -> dict:
        """Student inference: observational inputs only; no teacher, no HDF5."""
        self.diagnostics = {}
        return self.forward(images, view_mask=view_mask, band_ids=band_ids, band_mask=band_mask,
                            view_bases=view_bases, view_quality=view_quality, teacher_states=None,
                            observed=observed, mode=ReasonerMode.STUDENT, use_sample=False,
                            refine_adaptive=refine_adaptive)

    def component_reports(self) -> dict:
        return {"encoder": "MultiScaleSpectralEncoder", "lifting": "GeometryAwareLifting",
                "reasoner": self.reasoner.efficiency_report(),
                "latent": self.latent.efficiency_report(),
                "structure": self.structure.efficiency_report(),
                "refinement": self.refinement.efficiency_report(),
                "refiner": self.refiner.efficiency_report(),
                "recycling": self.recycling.efficiency_report()}

    def parameter_count(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        per = {n: sum(p.numel() for p in m.parameters()) for n, m in self.named_children()}
        return {"total": int(total), "per_module": per}
