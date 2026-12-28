"""G. Structure Module tests: mass conservation, density, hierarchy."""
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.structure import (
    MassConservingRefinement, MassField, StructureModule,
)


def _latent_out(B=2, latent_ch=8, coarse=2, fine=4, seed=0):
    torch.manual_seed(seed)
    mu_c = torch.randn(B, coarse ** 3, latent_ch)
    mu_f = torch.randn(B, fine ** 3, latent_ch)
    return {"mu_c": mu_c, "mu_f": mu_f, "z_f": mu_f.clone(),
            "logvar_c": torch.zeros_like(mu_c) - 0.5,
            "logvar_f": torch.zeros_like(mu_f) - 0.5,
            "hier": [(coarse, mu_c, torch.zeros_like(mu_c)),
                     (fine, mu_f, torch.zeros_like(mu_f))]}


def test_decoder_hierarchical_levels_and_shapes():
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    res = sm(out, half_extent=16.13)
    field = res["field"]
    assert field["masses"].shape == (2, 4 ** 3)
    assert [s["L"] for s in field["hierarchy"]] == [1, 2, 4]


def test_exact_parent_child_conservation_every_level():
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    field = sm(out, half_extent=16.13)["field"]
    err = field.conservation_error()
    assert float(err) < 1e-5  # float32 round-off only
    # root: sum of all children equals predicted total mass
    assert torch.allclose(field["masses"].sum(dim=-1),
                          field.total_mass, atol=1e-5)


def test_refinement_extends_to_target_grid_exactly():
    torch.manual_seed(11)
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    ref = MassConservingRefinement(latent_channels=8)
    base = sm(out, half_extent=16.13)["field"]
    field = sm(out, half_extent=16.13, refinement=ref,
               target_grid=16)["field"]
    assert field["masses"].shape == (2, 16 ** 3)
    assert field["refined_to"] == 16
    assert float(field.conservation_error()) < 1e-5
    # refinement conserves the SAME decode's total mass exactly
    assert torch.allclose(field["masses"].sum(-1), base["masses"].sum(-1),
                          rtol=1e-5)


def test_refinement_rejects_non_power_of_two():
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    field = sm(out, half_extent=16.13)["field"]
    ref = MassConservingRefinement(latent_channels=8)
    with pytest.raises(ValueError):
        ref.extend(field, 24)


def test_density_uses_cell_volume():
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    field = sm(out, half_extent=16.13)["field"]
    G = field["refined_to"]
    dens = field.density()
    cell_vol = (2.0 * 16.13 / G) ** 3
    assert torch.allclose(dens, field["masses"] / cell_vol, rtol=1e-5)
    # integrated mass == total mass (density integrates to the total)
    assert torch.allclose(dens.sum(-1) * cell_vol, field.total_mass,
                          rtol=1e-4)


def test_uncertainty_head_separate_from_mass():
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    f1 = sm(out, half_extent=16.13)["field"]
    # perturbing only the uncertainty head leaves the decoded MASS untouched
    sm.uncert[-1].weight.data += 0.1
    f2 = sm(out, half_extent=16.13)["field"]
    assert torch.allclose(f2["masses"], f1["masses"], atol=1e-6)
    assert not torch.allclose(f2["logvar_density"], f1["logvar_density"],
                              atol=1e-8)
    assert set(f1.keys()) >= {"masses", "logvar_density"}


def test_use_sample_switch():
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    f_mean = sm(out, half_extent=16.13, use_sample=False)["field"]
    f_samp = sm(out, half_extent=16.13, use_sample=True)["field"]
    # sampled and mean decodes share the same conservation invariant
    assert float(f_mean.conservation_error()) < 1e-5
    assert float(f_samp.conservation_error()) < 1e-5


def test_gradient_reaches_latent_heads():
    out = _latent_out()
    out["mu_c"].requires_grad_(True)
    out["mu_f"].requires_grad_(True)
    out["z_f"] = out["mu_f"]
    sm = StructureModule(latent_channels=8)
    field = sm(out, half_extent=16.13)["field"]
    field["masses"].pow(2).sum().backward()
    assert out["mu_c"].grad is not None
    assert out["mu_f"].grad is not None


def test_massfield_container_and_total():
    out = _latent_out()
    sm = StructureModule(latent_channels=8)
    field = sm(out, half_extent=16.13)["field"]
    assert isinstance(field, MassField)
    assert field["half_extent"] == 16.13
    assert torch.isfinite(field.total_mass).all()
