#!/usr/bin/env python3
"""Acquire DR2 atlases and PartType4 cutouts for a cohort slice.

The full 1,154-galaxy cohort needs substantial storage and transfer capacity.
This CLI takes an explicit --limit and records exactly what it achieved; it
never reports more than it downloaded.
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from datetime import datetime, timezone
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/"src"))
from galfold import cohort as C

def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def _summary(root,manifest,done,total,used):
    summary={"cohort_size":total,"atlases":done["atlas"],"cutouts":done["cutout"],
             "bytes_acquired":used,"coverage_fraction":done["atlas"]/total,
             "manifest":str(manifest)}
    (root/"manifests"/"coverage_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=1))
    return 0

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--limit",type=int,default=4)
    ap.add_argument("--kinds",default="atlas,cutout")
    args=ap.parse_args(argv)
    root=args.root; root.mkdir(parents=True,exist_ok=True)
    catalogue=C.fetch_catalogue(root/"catalogue"/"baes24_tng50_skirt_atlas.txt")
    free=shutil.disk_usage(root).free
    proj=C.storage_projection(len(catalogue))
    print(f"cohort={len(catalogue)} full_cohort_gb={proj['total_gb']:.1f} free_gb={free/1e9:.1f}",flush=True)
    manifest=root/"manifests"/"acquisition.jsonl"
    kinds=[k.strip() for k in args.kinds.split(",") if k.strip()]
    budget=free*0.6; used=0; done={"atlas":0,"cutout":0}
    for entry in catalogue[:args.limit]:
        sid=entry["subhalo_id"]
        for kind in kinds:
            need=C.ATLAS_BYTES if kind=="atlas" else C.CUTOUT_BYTES
            if used+need>budget:
                print(f"stopping: storage budget reached at subhalo {sid}",flush=True)
                return _summary(root,manifest,done,len(catalogue),used)
            suffix=".tar.gz" if kind=="atlas" else ".hdf5"
            folder="atlas" if kind=="atlas" else "cutout"
            dest=root/folder/f"TNG{sid}_{kind}{suffix}"
            t0=time.time()
            try: rec=C.download(C.product_url(sid,kind),dest)
            except C.AcquisitionError as exc:
                C.append_manifest(manifest,{"subhalo_id":sid,"kind":kind,"status":"failed","error":str(exc),"utc":_now()})
                print(f"  {sid} {kind}: FAILED {exc}",flush=True); continue
            used+=rec["bytes"]; done[kind]+=1
            C.append_manifest(manifest,{"subhalo_id":sid,"kind":kind,
                "url":C.product_url(sid,kind).split("?")[0],"bytes":rec["bytes"],
                "sha256":rec["sha256"],"status":rec["status"],
                "seconds":round(time.time()-t0,1),"utc":_now(),
                "simulation":C.RUN,"snapshot":C.SNAPSHOT})
            print(f"  {sid} {kind}: {rec['bytes']} B {rec['sha256'][:12]} {rec['status']} {time.time()-t0:.0f}s",flush=True)
    return _summary(root,manifest,done,len(catalogue),used)

if __name__=="__main__":
    sys.exit(main())
