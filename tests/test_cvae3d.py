"""Model invariants and a finite-difference gradient check."""
import numpy as np
import pytest
from galfold.models.cvae3d import CVAE3D, ModelConfig

def build(in_dim=32, seed=0):
    return CVAE3D(ModelConfig(in_dim=in_dim, latent=4, hidden=16, coarse=4, out_vox=8, seed=seed))

def batch(m=3, d=32, seed=1):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(m,d)); summary=rng.normal(size=(m,8))
    frac=rng.random((m,8**3)); frac/=frac.sum(axis=1,keepdims=True)
    return x,summary,frac,np.log(rng.uniform(1e9,1e10,size=m))

def test_shapes_and_normalisation():
    m=build(); x,s,_,_=batch()
    prob,lm,z,_=m.forward(x,summary=s,rng=np.random.default_rng(0))
    assert prob.shape==(3,8**3); assert np.allclose(prob.sum(axis=1),1.0)
    assert (prob>=0).all(); assert lm.shape==(3,); assert np.isfinite(lm).all()

def test_voxel_masses_are_nonnegative_and_conserve_predicted_mass():
    m=build(); x,s,_,_=batch(); prob,lm,_,_=m.forward(x,summary=s,rng=np.random.default_rng(0))
    voxel=prob*np.exp(lm)[:,None]
    assert (voxel>=0).all(); assert np.allclose(voxel.sum(axis=1),np.exp(lm))

def test_deterministic_inference_with_fixed_z():
    m=build(); x,_,_,_=batch(); z=np.zeros((3,4))
    a=m.forward(x,z=z)[0]; b=m.forward(x,z=z)[0]
    assert np.array_equal(a,b)

def test_stochastic_samples_differ_but_are_normalised():
    m=build(); x,s,_,_=batch()
    a=m.forward(x,summary=s,rng=np.random.default_rng(1))[0]
    b=m.forward(x,summary=s,rng=np.random.default_rng(2))[0]
    assert not np.allclose(a,b); assert np.allclose(b.sum(axis=1),1.0)

def test_kl_is_nonnegative_and_zero_when_identical():
    mu=np.zeros((2,4)); lv=np.zeros((2,4))
    assert CVAE3D.kl(mu,lv,mu,lv)==pytest.approx(0.0,abs=1e-12)
    assert CVAE3D.kl(mu+1.0,lv,mu,lv)>0

def test_spatial_loss_prefers_the_correct_distribution():
    t=np.array([[1.0,0.0,0.0,0.0]])
    good=np.array([[0.97,0.01,0.01,0.01]]); bad=np.array([[0.25,0.25,0.25,0.25]])
    assert CVAE3D.spatial_nll(good,t)<CVAE3D.spatial_nll(bad,t)

def test_mass_loss_is_robust_and_signed():
    assert CVAE3D.mass_huber(np.array([10.0]),np.array([10.0]))==pytest.approx(0.0)
    far=CVAE3D.mass_huber(np.array([20.0]),np.array([10.0]))
    near=CVAE3D.mass_huber(np.array([10.5]),np.array([10.0]))
    assert far>near>0

def test_gradients_match_finite_differences():
    m=build(in_dim=16); x,s,frac,lmt=batch(m=2,d=16)
    def loss_and_grad():
        mu_q,lv_q,_=m.encode_posterior(x,s); mu_p,lv_p,_=m.encode_prior(x)
        eps=np.zeros_like(mu_q); z=mu_q; prob,lm,_,cache=m.forward(x,z=z)
        g,ls=m.backward(x,s,frac,lmt,prob,lm,z,cache,mu_q,lv_q,mu_p,lv_p,eps)
        return ls["total"],g
    _,g=loss_and_grad()
    for key in ("Wd1","Wd2","Wm1","Wm2","Wq1","Wq_mu","Wq_lv","Wp1","Wp_mu","Wp_lv"):
        idx=tuple(0 for _ in m.p[key].shape); orig=m.p[key][idx]; h=1e-5
        m.p[key][idx]=orig+h; plus,_=loss_and_grad()
        m.p[key][idx]=orig-h; minus,_=loss_and_grad()
        m.p[key][idx]=orig; numeric=(plus-minus)/(2*h)
        assert abs(numeric-g[key][idx])<2e-4*max(1.0,abs(numeric)),key

def test_no_target_information_reaches_the_prior():
    m=build(); x,s,_,_=batch(); a=m.encode_prior(x)[0]; b=m.encode_prior(x)[0]
    assert np.array_equal(a,b); assert "summary" not in m.encode_prior.__code__.co_varnames

def test_clipped_log_variance_heads_have_zero_gradient_outside_bounds():
    m=build(in_dim=16); x,s,frac,lmt=batch(m=2,d=16)
    m.p["bq_lv"][:]=100.0; m.p["bp_lv"][:]=100.0
    mu_q,lv_q,_=m.encode_posterior(x,s); mu_p,lv_p,_=m.encode_prior(x)
    eps=np.zeros_like(mu_q); z=mu_q; prob,log_mass,_,cache=m.forward(x,z=z)
    grads,_=m.backward(x,s,frac,lmt,prob,log_mass,z,cache,mu_q,lv_q,mu_p,lv_p,eps)
    assert np.array_equal(grads["bq_lv"],np.zeros_like(grads["bq_lv"]))
    assert np.array_equal(grads["bp_lv"],np.zeros_like(grads["bp_lv"]))
