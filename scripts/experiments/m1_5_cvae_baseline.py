#!/usr/bin/env python3
"""M1.5: first probabilistic 2D->3D baseline on subhalo 503987.

Input: real DR2 SKIRT band images. Target: the 64^3 CORE stellar-mass volume
with half-extent 5 R_half (M1.4-R2 contract).

Single galaxy, four published views. This is a reconstruction diagnostic, not a
generalisation result: every view belongs to the same galaxy.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import h5py
import numpy as np
from astropy.io import fits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from galfold import volumes
from galfold.models.cvae3d import CVAE3D, ModelConfig

H, BOX = 0.6774, 35000.0
CEN = np.array([34467.65625, 21022.869140625, 3303.837646484375])
BANDS = ["SDSS_i", "SDSS_g", "GALEX_FUV", "WISE_W1"]
VIEWS = ["O1", "O2", "O3", "O4"]
GRID = 16

def downsample(img,n=GRID):
    f=img.shape[0]//n
    return img.reshape(n,f,n,f).mean(axis=(1,3))

def load_inputs(atlas,views):
    xs=[]
    for v in views:
        planes=[]
        for b in BANDS:
            d=fits.open(atlas/f"TNG503987_{v}_{b}.fits")[0].data.astype(np.float64)
            d=np.clip(np.nan_to_num(d),0,None)
            planes.append(downsample(np.log1p(d/(d.max()+1e-12))))
        xs.append(np.stack(planes).reshape(-1))
    x=np.stack(xs); mu,sd=x.mean(0,keepdims=True),x.std(0,keepdims=True)+1e-6
    return (x-mu)/sd

def load_target():
    p="/workspace/galfold-data/source/acquisition/canonical_cutout_with_ids.hdf5"
    with h5py.File(p,"r") as f:
        g=f["PartType4"]; m=np.asarray(g["Masses"],dtype=np.float64)*1e10/H
        c=np.asarray(g["Coordinates"],dtype=np.float64)
    d=c-CEN; d-=BOX*np.round(d/BOX); d/=H
    rh=volumes.half_mass_radius(d,m)
    vol,acc=volumes.cic_volume(d,m,5.0*rh,64)
    return (vol/vol.sum()).reshape(-1),float(np.log(vol.sum())),acc,rh

def summary_of(frac):
    return frac.reshape(2,32,2,32,2,32).sum(axis=(1,3,5)).reshape(-1)

def adam_step(p,g,st,lr,t,b1=0.9,b2=0.999,eps=1e-8):
    for k in p:
        st["m"][k]=b1*st["m"].get(k,0.0)+(1-b1)*g[k]
        st["v"][k]=b2*st["v"].get(k,0.0)+(1-b2)*g[k]**2
        mh=st["m"][k]/(1-b1**t); vh=st["v"][k]/(1-b2**t)
        p[k]-=lr*mh/(np.sqrt(vh)+eps)

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("--atlas",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=300)
    ap.add_argument("--lr",type=float,default=3e-3)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args(argv); a.out.mkdir(parents=True,exist_ok=True)
    x=load_inputs(a.atlas,VIEWS); frac,log_mass,acc,rh=load_target()
    n,d=x.shape; summary=np.stack([summary_of(frac)]*n)
    target_frac=np.stack([frac]*n); log_mass_t=np.full(n,log_mass)
    model=CVAE3D(ModelConfig(in_dim=d,latent=16,hidden=256,seed=a.seed))
    st={"m":{},"v":{}}; rng=np.random.default_rng(a.seed); hist=[]
    for t in range(1,a.steps+1):
        mu_q,lv_q,_=model.encode_posterior(x,summary); mu_p,lv_p,_=model.encode_prior(x)
        eps=rng.standard_normal(mu_q.shape); z=mu_q+np.exp(0.5*lv_q)*eps
        prob,lm,_,cache=model.forward(x,z=z)
        g,ls=model.backward(x,summary,target_frac,log_mass_t,prob,lm,z,cache,
                            mu_q,lv_q,mu_p,lv_p,eps)
        adam_step(model.p,g,st,a.lr,t)
        if t%50==0 or t==1:
            hist.append({"step":t,**ls})
            print(f"step {t:4d} total={ls['total']:.4f} nll={ls['spatial_nll']:.4f} mass={ls['mass_huber']:.4f} kl={ls['kl']:.4f}",flush=True)
    mu_q,lv_q,_=model.encode_posterior(x,summary); prob,lm,_,_=model.forward(x,z=mu_q)
    tgt=target_frac.reshape(n,64,64,64); pred=prob.reshape(n,64,64,64)
    per_view={}
    for i,v in enumerate(VIEWS):
        per_view[v]={"voxel_mae":float(np.abs(pred[i]-tgt[i]).mean()),
                     "total_variation":float(0.5*np.abs(pred[i]-tgt[i]).sum()),
                     "mass_ratio":float(np.exp(lm[i]-log_mass)),
                     "spatial_nll":float(-(tgt[i]*np.log(pred[i]+1e-12)).sum())}
    mu_p,lv_p,_=model.encode_prior(x); samples=[]
    for s in range(5):
        r2=np.random.default_rng(1000+s); zs=mu_p+np.exp(0.5*lv_p)*r2.standard_normal(mu_p.shape)
        ps,lms,_,_=model.forward(x,z=zs); pv=ps.reshape(n,64,64,64)
        samples.append({"seed":1000+s,
                        "tv_vs_target":[float(0.5*np.abs(pv[i]-tgt[i]).sum()) for i in range(n)],
                        "mass_ratio":[float(np.exp(lms[i]-log_mass)) for i in range(n)]})
    result={"experiment":"M1.5_cVAE_real_DR2","galaxy":503987,
            "input":{"bands":BANDS,"views":VIEWS,"downsample":GRID,"in_dim":int(d),"source":"DR2 SKIRT dust-aware images (real data)"},
            "target":{"grid":"64^3","half_extent_kpc":acc["half_extent_kpc"],"voxel_kpc":acc["voxel_kpc"],
                      "f_retained":acc["f_retained"],"eps_dep":acc["eps_dep"],"Rhalf_kpc":rh,
                      "note":"target mass never enters the encoder"},
            "model":{"type":"cVAE3D","latent":16,"hidden":256,"coarse":8,"seed":a.seed},
            "training":{"steps":a.steps,"lr":a.lr,"history":hist},
            "per_view_posterior":per_view,"prior_samples":samples,"final":hist[-1]}
    (a.out/"m1_5_result.json").write_text(json.dumps(result,indent=2)+"\n")
    np.save(a.out/"pred_mean.npy",pred.astype(np.float32))
    np.save(a.out/"target.npy",tgt.astype(np.float32))
    print(json.dumps(per_view,indent=1))
    return 0

if __name__=="__main__":
    sys.exit(main())
