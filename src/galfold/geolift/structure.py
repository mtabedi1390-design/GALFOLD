"""Structure Module: Mass-Conserving Field Decoder (+ refinement).

The decoder maps the hierarchical latent onto a stellar-mass field with
EXACT parent-to-child mass conservation at every octree level:

- the root total mass is predicted as log-normal (mean + log-sigma), the
  only place absolute scale enters;
- every split is a softmax over the parent's children: a shared head emits
  ONE logit per child position (input = broadcast parent feature + child
  feature + positional encoding); children fractions sum to exactly 1, so
  sum(children) == parent up to float round-off (verified in tests);
- per-cell density = mass / cell volume on the declared domain
  (half-extent E; cell volume = (2E/G)^3);
- per-cell density uncertainty (log-variance) is predicted SEPARATELY from
  mass so conservation is untouched by the uncertainty head;
- the hierarchy runs [root, ..., latent-fine^3] inside
  :class:`StructureModule` and extends to the target grid (16^3, 32^3)
  through :class:`MassConservingRefinement` with the same softmax splits.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
from torch import nn

POS_DIM = 6  # normalized (rx, ry, rz) child-in-parent + one-hot octant


def _child_pos(L_parent: int, L_child: int, device) -> torch.Tensor:
    """Positional encoding of every child cell within its parent cell."""
    s = L_child // L_parent
    lin = torch.arange(L_child ** 3, device=device)
    z = lin // (L_child * L_child); y = (lin // L_child) % L_child; x = lin % L_child
    rx = ((x % s).float() + 0.5) / s; ry = ((y % s).float() + 0.5) / s
    rz = ((z % s).float() + 0.5) / s
    ox = 2 * (x % s) + (s - 1); oy = 2 * (y % s) + (s - 1); oz = 2 * (z % s) + (s - 1)
    # octant one-hot-ish scaled coords in [0, 1] (works for any s)
    return torch.stack([rx, ry, rz, ox / (2 * s - 1 + 1e-9),
                         oy / (2 * s - 1 + 1e-9), oz / (2 * s - 1 + 1e-9)], dim=1)


class SplitHead(nn.Module):
    """One scalar logit per child position -> exact softmax split."""

    def __init__(self, feat_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(feat_dim + POS_DIM),
                                  nn.Linear(feat_dim + POS_DIM, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 1))

    def forward(self, parent_feat: torch.Tensor, child_feat: torch.Tensor,
                L_parent: int, L_child: int) -> torch.Tensor:
        """Returns child fractions (B, P, n_child) summing to 1 per parent."""
        B, P, C = parent_feat.shape
        s = L_child // L_parent
        n_child = s ** 3
        rep = torch.repeat_interleave(parent_feat, n_child, dim=1)  # (B, C_L, C)
        pos = _child_pos(L_parent, L_child, rep.device).unsqueeze(0).expand(B, -1, -1)
        logits = self.net(torch.cat([rep, child_feat, pos], dim=-1))  # (B, L_child^3, 1)
        logits = logits.view(B, P, n_child)
        return torch.softmax(logits, dim=-1)


class StructureModule(nn.Module):
    """Latent -> hierarchy of mass-conserving cells (to the latent fine grid)."""

    def __init__(self, latent_channels: int, hidden: int = 64):
        super().__init__()
        self.root_head = nn.Sequential(nn.LayerNorm(latent_channels),
                                        nn.Linear(latent_channels, hidden), nn.SiLU(),
                                        nn.Linear(hidden, 2))  # log Mtot, log sigma
        self.split = SplitHead(2 * latent_channels, hidden)
        self.uncert = nn.Sequential(nn.LayerNorm(latent_channels),
                                     nn.Linear(latent_channels, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 1))
        self.report = {"component": "mass_conserving_field_decoder"}

    @staticmethod
    def _pool_to(z: torch.Tensor, fine: int, L: int) -> torch.Tensor:
        B, N, C = z.shape
        s = fine // L
        g = z.view(B, L, s, L, s, L, s, C).permute(0, 1, 3, 5, 2, 4, 6, 7)
        return g.mean(dim=(4, 5, 6)).reshape(B, L ** 3, C)

    @staticmethod
    def _interp_to(z: torch.Tensor, fine: int, L: int) -> torch.Tensor:
        B, N, C = z.shape
        z3 = z.view(B, fine, fine, fine, C).permute(0, 4, 1, 2, 3).reshape(B * C, 1, fine, fine, fine)
        up = torch.nn.functional.interpolate(z3, size=(L, L, L), mode="trilinear", align_corners=False)
        return up.reshape(B, C, L ** 3).permute(0, 2, 1)

    def _level_feats(self, mu_f: torch.Tensor, fine: int, levels: List[int]) -> Dict[int, torch.Tensor]:
        out = {}
        for L in levels:
            if L < fine:
                out[L] = self._pool_to(mu_f, fine, L)
            elif L == fine:
                out[L] = mu_f
            else:
                out[L] = self._interp_to(mu_f, fine, L)
        return out

    def forward(self, out: dict, half_extent: float,
                refinement: Optional["MassConservingRefinement"] = None,
                target_grid: Optional[int] = None,
                use_sample: bool = False) -> dict:
        z_f = out["z_f"] if (use_sample and out.get("z_f") is not None) else out["mu_f"]
        fine = int(round(z_f.shape[1] ** (1 / 3)))
        coarse = int(round(out["mu_c"].shape[1] ** (1 / 3)))
        root_feat = out["mu_c"].mean(dim=1, keepdim=True)  # (B, 1, C)
        logM, log_sigmaM = self.root_head(root_feat).chunk(2, dim=-1)
        logM = logM.reshape(-1); log_sigmaM = log_sigmaM.reshape(-1)
        levels = sorted({coarse, fine})
        feats = self._level_feats(out["mu_f"], fine, levels)
        mass = torch.exp(logM)[:, None]  # (B, 1) root
        hierarchy: List[dict] = [{"L": 1, "frac": None, "mass": mass}]
        cur = 1
        for L in levels:
            parent_feat = root_feat if cur == 1 else feats[cur]
            frac = self.split(parent_feat, feats[L], cur, L)
            B = mass.shape[0]
            mass = (mass.view(B, cur ** 3, 1) * frac).reshape(B, L ** 3)
            hierarchy.append({"L": L, "frac": frac, "mass": mass})
            cur = L
        unc = self.uncert(out["mu_f"]).squeeze(-1)  # (B, fine^3) log-var
        field = MassField(masses=mass, log_total=logM, log_sigma_total=log_sigmaM,
                          hierarchy=hierarchy, fine_grid=fine,
                          logvar_density=unc, half_extent=half_extent,
                          features=out["mu_f"])
        if target_grid is not None and refinement is not None and target_grid > fine:
            field = refinement.extend(field, target_grid)
        self.report.update({"decoded_levels": levels, "fine_grid": fine})
        return {"field": field}

    def efficiency_report(self) -> dict:
        return dict(self.report)


class MassField(dict):
    """Mass-field container with conservation audit utilities."""

    def __init__(self, masses, log_total, log_sigma_total, hierarchy, fine_grid,
                 logvar_density, half_extent, features=None, refined_to=None):
        super().__init__(masses=masses, log_total=log_total,
                         log_sigma_total=log_sigma_total, hierarchy=hierarchy,
                         fine_grid=fine_grid, logvar_density=logvar_density,
                         half_extent=half_extent, features=features,
                         refined_to=refined_to or fine_grid)

    @property
    def total_mass(self):
        return self["masses"].sum(dim=-1)

    def density(self, grid: Optional[int] = None) -> torch.Tensor:
        G = grid or self["refined_to"]
        cell_vol = (2.0 * self["half_extent"] / G) ** 3
        return self["masses"] / cell_vol

    def conservation_error(self) -> torch.Tensor:
        """Max |sum(children) - parent| over every recorded split level."""
        err = torch.zeros((), device=self["masses"].device)
        parent = torch.exp(self["log_total"])[:, None]
        for step in self["hierarchy"]:
            if step["frac"] is None:
                if step["L"] == 1:
                    parent = step["mass"]
                continue
            child_sum = (parent.view(parent.shape[0], -1, 1) * step["frac"]).sum(dim=-1)
            err = torch.maximum(err, (child_sum - parent.reshape(child_sum.shape)).abs().max())
            parent = (parent.view(parent.shape[0], -1, 1) * step["frac"]).reshape(parent.shape[0], -1)
        return err

    def to_dict(self) -> dict:
        return dict(self)


class MassConservingRefinement(nn.Module):
    """Extend a hierarchy to finer grids with exact-conserving splits."""

    def __init__(self, latent_channels: int, hidden: int = 64):
        super().__init__()
        self.split = SplitHead(2 * latent_channels, hidden)
        self.report = {"component": "mass_conserving_refinement"}

    def extend(self, field: MassField, target_grid: int) -> MassField:
        fine = field["fine_grid"]
        cur = field["refined_to"]
        ratio = target_grid // cur if target_grid % cur == 0 else 0
        if target_grid < cur or ratio == 0 or (ratio & (ratio - 1)) != 0:
            raise ValueError(
                "target grid must be a power-of-two multiple of the field grid")
        masses = field["masses"]
        feats = field["features"]  # (B, fine^3, C) at the latent fine level
        B, N = masses.shape
        while cur < target_grid:
            nxt = cur * 2
            if feats is None:
                raise ValueError("refinement requires latent features")
            child_feat = StructureModule._interp_to(feats, fine, nxt)
            parent_feat = StructureModule._pool_to(child_feat, nxt, cur)
            frac = self.split(parent_feat, child_feat, cur, nxt)
            masses = (masses.unsqueeze(-1) * frac).reshape(B, nxt ** 3)
            cur = nxt
        new = MassField(masses=masses, log_total=field["log_total"],
                        log_sigma_total=field["log_sigma_total"],
                        hierarchy=field["hierarchy"] + [],
                        fine_grid=fine, logvar_density=field["logvar_density"],
                        half_extent=field["half_extent"], features=feats,
                        refined_to=cur)
        return new

    def efficiency_report(self) -> dict:
        return dict(self.report)
