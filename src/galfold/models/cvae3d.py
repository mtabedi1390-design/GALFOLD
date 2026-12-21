"""Conditional 3D variational autoencoder for 2D -> 3D stellar-mass inference.

Implemented in numpy with hand-written gradients so the model has no heavy
dependency and every gradient can be checked by finite differences. The decoder
emits a coarse 8^3 logit volume that is nearest-neighbour upsampled to the 64^3
output and softmaxed, giving a normalised spatial mass distribution; a separate
head predicts the total mass inside the domain. Voxel mass is the product, so
the spatial shape and the mass normalisation are learned independently.

The model never sees the target mass or the target volume: the encoder consumes
images only.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

@dataclass
class ModelConfig:
    in_dim: int
    latent: int = 16
    hidden: int = 256
    coarse: int = 8
    out_vox: int = 64
    summary_dim: int = 8
    seed: int = 0
    @property
    def coarse_voxels(self) -> int: return self.coarse ** 3
    @property
    def out_voxels(self) -> int: return self.out_vox ** 3

def _relu(x): return np.maximum(x, 0.0)
def _glorot(rng, n_in, n_out):
    limit = np.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-limit, limit, size=(n_in, n_out))
def _log_softmax(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))
def _softmax(x): return np.exp(_log_softmax(x))

class CVAE3D:
    def __init__(self, config: ModelConfig):
        self.cfg = config
        rng = np.random.default_rng(config.seed); c = config
        self.p = {
            "Wq1": _glorot(rng,c.in_dim+c.summary_dim,c.hidden), "bq1":np.zeros(c.hidden),
            "Wq_mu":_glorot(rng,c.hidden,c.latent), "bq_mu":np.zeros(c.latent),
            "Wq_lv":_glorot(rng,c.hidden,c.latent), "bq_lv":np.zeros(c.latent),
            "Wp1":_glorot(rng,c.in_dim,c.hidden), "bp1":np.zeros(c.hidden),
            "Wp_mu":_glorot(rng,c.hidden,c.latent), "bp_mu":np.zeros(c.latent),
            "Wp_lv":_glorot(rng,c.hidden,c.latent), "bp_lv":np.zeros(c.latent),
            "Wd1":_glorot(rng,c.latent,c.hidden), "bd1":np.zeros(c.hidden),
            "Wd2":_glorot(rng,c.hidden,c.coarse_voxels), "bd2":np.zeros(c.coarse_voxels),
            "Wm1":_glorot(rng,c.latent,32), "bm1":np.zeros(32),
            "Wm2":_glorot(rng,32,1), "bm2":np.zeros(1),
        }

    def encode_posterior(self,x,summary):
        p=self.p; a=np.concatenate([x,summary],axis=1); h=_relu(a@p["Wq1"]+p["bq1"])
        mu=h@p["Wq_mu"]+p["bq_mu"]
        lv=np.clip(h@p["Wq_lv"]+p["bq_lv"],-8.0,6.0)
        return mu,lv,{"a":a,"h":h}
    def encode_prior(self,x):
        p=self.p; h=_relu(x@p["Wp1"]+p["bp1"]); mu=h@p["Wp_mu"]+p["bp_mu"]
        lv=np.clip(h@p["Wp_lv"]+p["bp_lv"],-8.0,6.0)
        return mu,lv,{"h":h}
    def decode(self,z):
        p=self.p; h=_relu(z@p["Wd1"]+p["bd1"]); logits=h@p["Wd2"]+p["bd2"]
        coarse=logits.reshape(-1,self.cfg.coarse,self.cfg.coarse,self.cfg.coarse)
        f=self.cfg.out_vox//self.cfg.coarse
        fine=np.repeat(np.repeat(np.repeat(coarse,f,axis=1),f,axis=2),f,axis=3)
        prob=_softmax(fine.reshape(len(z),-1))
        mh=_relu(z@p["Wm1"]+p["bm1"])
        log_mass=(mh@p["Wm2"]+p["bm2"])[:,0]
        return prob,log_mass,{"hd":h,"logits":logits,"mh":mh,"z":z}
    def forward(self,x,summary=None,z=None,rng=None):
        if z is None:
            if summary is None: raise ValueError("need summary for posterior sampling or z explicitly")
            mu,lv,cache=self.encode_posterior(x,summary); rng=rng or np.random.default_rng(0)
            eps=rng.standard_normal(mu.shape); z=mu+np.exp(0.5*lv)*eps
        else: cache={}
        prob,log_mass,dcache=self.decode(z)
        return prob,log_mass,z,{**cache,**dcache}

    @staticmethod
    def kl(mu_q,lv_q,mu_p,lv_p):
        var_q,var_p=np.exp(lv_q),np.exp(lv_p)
        return float((0.5*(lv_p-lv_q+(var_q+(mu_q-mu_p)**2)/var_p-1.0)).sum(axis=1).mean())
    @staticmethod
    def spatial_nll(prob,target_frac,eps=1e-12):
        return float(-(target_frac*np.log(prob+eps)).sum(axis=1).mean())
    @staticmethod
    def mass_huber(log_pred,log_true,delta=0.5):
        d=log_pred-log_true
        return float(np.where(np.abs(d)<=delta,0.5*d**2,delta*(np.abs(d)-0.5*delta)).mean())

    def backward(self,x,summary,target_frac,log_mass_true,prob,log_mass,z,cache,
                 mu_q,lv_q,mu_p,lv_p,eps,w_spatial=1.0,w_mass=1.0,w_kl=0.01,
                 target_proj=None,w_proj=0.0):
        p,c=self.p,self.cfg; n=len(x)
        if "a" not in cache:
            _,_,pcache=self.encode_posterior(x,summary); cache={**pcache,**cache}
        g={k:np.zeros_like(v) for k,v in p.items()}
        nll=self.spatial_nll(prob,target_frac); l_mass=self.mass_huber(log_mass,log_mass_true)
        kl=self.kl(mu_q,lv_q,mu_p,lv_p); loss=w_spatial*nll+w_mass*l_mass+w_kl*kl
        dprob=-(target_frac/(prob+1e-12))/n
        dlogits_fine=prob*(dprob-(prob*dprob).sum(axis=1,keepdims=True))
        f=c.out_vox//c.coarse
        dcoarse=dlogits_fine.reshape(n,c.coarse,f,c.coarse,f,c.coarse,f).sum(axis=(2,4,6))
        dlogits=dcoarse.reshape(n,-1)*w_spatial
        proj_mse=0.0
        if w_proj and target_proj is not None:
            # Projection consistency: L_proj = w_proj * mean((proj - target)^2)
            # over every (sample, pixel) element. The analytic gradient must
            # be the gradient of exactly this reported loss: 2*(proj-target)
            # scaled by w_proj / element-count. An earlier version scaled the
            # gradient by element-count/n instead, i.e. n times the gradient
            # of the reported mean, and omitted w_proj from the reported
            # loss; both inconsistencies are now fixed and covered by
            # finite-difference tests with w_proj > 0.
            vol=prob.reshape(n,c.out_vox,c.out_vox,c.out_vox)
            proj=vol.sum(axis=2)/vol.sum(axis=2).sum(axis=(1,2),keepdims=True)
            residual=proj-target_proj
            proj_mse=float((residual**2).mean())
            dproj=2.0*residual*(w_proj/proj.size)
            dvol=np.repeat(dproj[:,:,None,:],c.out_vox,axis=2)
            dlogits_proj=prob*(dvol.reshape(n,-1)-(prob*dvol.reshape(n,-1)).sum(axis=1,keepdims=True))
            dcoarse_p=dlogits_proj.reshape(n,c.coarse,f,c.coarse,f,c.coarse,f).sum(axis=(2,4,6))
            dlogits+=dcoarse_p.reshape(n,-1)
            loss+=w_proj*proj_mse
        hd=cache["hd"]; g["Wd2"]=hd.T@dlogits; g["bd2"]=dlogits.sum(axis=0)
        dhd=dlogits@p["Wd2"].T
        dpre=dhd*(cache["z"]@p["Wd1"]+p["bd1"]>0)
        g["Wd1"]=cache["z"].T@dpre; g["bd1"]=dpre.sum(axis=0); dz=dpre@p["Wd1"].T
        dmass=w_mass*np.clip(log_mass-log_mass_true,-0.5,0.5)[:,None]/n
        g["Wm2"]=cache["mh"].T@dmass; g["bm2"]=dmass.sum(axis=0)
        dmh=dmass@p["Wm2"].T; dmpre=dmh*(cache["mh"]>0)
        g["Wm1"]=z.T@dmpre; g["bm1"]=dmpre.sum(axis=0); dz+=dmpre@p["Wm1"].T
        dmu_q=dz; dlv_q=dz*eps*0.5*np.exp(0.5*lv_q); dkl=w_kl/n
        dmu_q+=dkl*(mu_q-mu_p)/np.exp(lv_p)
        dlv_q+=dkl*0.5*(np.exp(lv_q)/np.exp(lv_p)-1.0)
        dmu_p=-dkl*(mu_q-mu_p)/np.exp(lv_p)
        # Correct Gaussian KL derivative includes the squared mean offset.
        dlv_p=dkl*0.5*(1.0-(np.exp(lv_q)+(mu_q-mu_p)**2)/np.exp(lv_p))
        hq=cache["h"]; q_lv_pre=hq@p["Wq_lv"]+p["bq_lv"]
        dlv_q*=((q_lv_pre>-8.0)&(q_lv_pre<6.0))
        g["Wq_mu"]=hq.T@dmu_q; g["bq_mu"]=dmu_q.sum(axis=0)
        g["Wq_lv"]=hq.T@dlv_q; g["bq_lv"]=dlv_q.sum(axis=0)
        dhq=(dmu_q@p["Wq_mu"].T+dlv_q@p["Wq_lv"].T)*(hq>0)
        g["Wq1"]=cache["a"].T@dhq; g["bq1"]=dhq.sum(axis=0)
        hp=self.encode_prior(x)[2]["h"]; p_lv_pre=hp@p["Wp_lv"]+p["bp_lv"]
        dlv_p*=((p_lv_pre>-8.0)&(p_lv_pre<6.0))
        g["Wp_mu"]=hp.T@dmu_p; g["bp_mu"]=dmu_p.sum(axis=0)
        g["Wp_lv"]=hp.T@dlv_p; g["bp_lv"]=dlv_p.sum(axis=0)
        dhp=(dmu_p@p["Wp_mu"].T+dlv_p@p["Wp_lv"].T)*(hp>0)
        g["Wp1"]=x.T@dhp; g["bp1"]=dhp.sum(axis=0)
        return g,{"spatial_nll":nll,"mass_huber":l_mass,"kl":kl,
                 "projection_mse":proj_mse,"total":loss}
