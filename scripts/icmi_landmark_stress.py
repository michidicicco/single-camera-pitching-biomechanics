"""Deterministic synthetic landmark stress tests, with paired event controls."""
import argparse, inspect, json, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from scipy.linalg import subspace_angles
import extract_features as ef

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose-dir",type=Path,required=True)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--common-features",type=Path,default=Path("outputs/icmi/controlled_smoothing/common_features.csv"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/icmi/landmark_stress"))
    p.add_argument("--seeds",type=int,nargs="+",default=[13,37,71])
    p.add_argument("--limit",type=int,default=0)
    a=p.parse_args()
    cols=pd.read_csv(a.common_features).feature.tolist()
    events=["ffc_time_ms","release_time_ms","ffc_to_release_ms"]
    fields=list(dict.fromkeys(events+cols))
    md=ef.load_metadata(a.metadata).set_index("video_file",drop=False)
    if md.index.has_duplicates: raise ValueError("Duplicate metadata")
    params=dict(max_interp_gap_ms=100.,savgol_window_ms=200.,event_savgol_window_ms=100.,ffc_event_savgol_window_ms=50.,ffc_lookback_ms=600.,ffc_stability_hold_ms=50.,ffc_precontact_window_ms=100.,ffc_ground_tolerance_foot_length=.15,release_search_start_frac=.45)
    src=inspect.getsource(ef.process_file); anchor="    sequence_ok = bool("
    if src.count(anchor)!=1: raise RuntimeError("Unexpected extractor version")
    scope=dict(vars(ef))
    exec(compile(src.replace(anchor,"    if _fixed_indices is not None:\n        ffc_idx, release_idx = _fixed_indices\n"+anchor),"<stress>","exec"),scope)
    conditions=[("noise",v,"all") for v in [.0025,.005,.01,.02]]+[("dropout",v,"all") for v in [.01,.05,.10]]+[("occlusion",v,t) for v in [50,100,200] for t in ["wrist","elbow","lead_foot"]]
    paths=sorted(a.pose_dir.glob("*_pose.csv"))
    if a.limit: paths=paths[:a.limit]
    rows=[]; refs=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,path in enumerate(paths):
            df=pd.read_csv(path); fps,valid,_=ef.resolve_fps(df)
            if not valid: continue
            meta=md.loc[df.video_file.iloc[0]].to_dict()
            scope["_fixed_indices"]=None
            ref=scope["process_file"](path,meta,"right",**params)
            scale=float(ref["body_height_proxy"])
            if ref["processing_status"]!="ok" or not np.isfinite(scale) or scale<=0: continue
            fixed=(int(ref["ffc_frame_idx"]),int(ref["release_frame_idx"]))
            side=ef.choose_side_map(meta.get("throwing_side","right"))
            landmarks=sorted(c[:-2] for c in df if c.endswith("_x") and not c.endswith("_world_x") and c[:-2]+"_y" in df)
            targets={"all":landmarks,"wrist":[side["throw_wrist"]],"elbow":[side["throw_elbow"]],"lead_foot":[side["lead_heel"],side["lead_foot_index"],side["lead_ankle"]]}
            refs.append(dict(pitch=i,pitcher=str(ref["pitcher_id"]),fps=fps,**{f:ref[f] for f in fields}))
            for seed in a.seeds:
                for ci,(kind,level,target) in enumerate(conditions):
                    rng=np.random.default_rng(np.random.SeedSequence([seed,i,ci]))
                    sub=df.copy(); n=len(sub)
                    start=None; length=0
                    if kind=="occlusion":
                        length=min(n,max(1,int(round(level*fps/1000))))
                        # Random start overlapping the native FFC-release interval.
                        lo=max(0,fixed[0]-length+1); hi=min(n-length,fixed[1])
                        start=int(rng.integers(lo,hi+1))
                    changed=0
                    for lm in targets[target]:
                        xy=[lm+"_x",lm+"_y"]
                        if not all(c in sub for c in xy): continue
                        vals=sub[xy].apply(pd.to_numeric,errors="coerce").to_numpy(float)
                        finite=np.isfinite(vals).all(axis=1)
                        if kind=="noise":
                            vals[finite]+=rng.normal(0,level*scale,size=(finite.sum(),2))
                            changed+=int(finite.sum())
                        else:
                            mask=(rng.random(n)<level) if kind=="dropout" else ((np.arange(n)>=start)&(np.arange(n)<start+length))
                            changed+=int((mask&finite).sum())
                            vals[mask]=np.nan
                            vis=lm+"_visibility"
                            if vis in sub: sub.loc[mask,vis]=0.
                        sub[xy]=vals
                    dest=Path(tmp)/path.name
                    sub.to_csv(dest,index=False)
                    for mode in ["redetect","fixed"]:
                        scope["_fixed_indices"]=fixed if mode=="fixed" else None
                        r=scope["process_file"](dest,meta,"right",**params)
                        rows.append(dict(pitch=i,seed=seed,kind=kind,level=level,target=target,mode=mode,status=r["processing_status"],changed_landmark_frames=changed,**{f:r[f] for f in fields}))
            print(f"Processed source {i+1}/{len(paths)}; retained {len(refs)}; {len(rows)} stress outputs",flush=True)
    if not refs: raise ValueError("No eligible reference pitches")
    R=pd.DataFrame(refs).set_index("pitch"); T=pd.DataFrame(rows)
    summary=[]; coverage=[]; reprs=[]
    keys=["seed","kind","level","target","mode"]
    for key,g in T.groupby(keys):
        base=dict(zip(keys,key)); g=g.set_index("pitch"); ids=R.index.intersection(g.index)
        okstatus=g.loc[ids,"status"].eq("ok").to_numpy()
        xmat=R.loc[ids,cols].to_numpy(float); ymat=g.loc[ids,cols].to_numpy(float)
        complete=okstatus&np.isfinite(xmat).all(axis=1)&np.isfinite(ymat).all(axis=1)
        coverage.append(dict(**base,n_reference=len(R),n_ok=int(okstatus.sum()),n_complete=int(complete.sum()),changed_landmark_frames=int(g.changed_landmark_frames.sum())))
        for f in fields:
            x=R.loc[ids,f].to_numpy(float); y=g.loc[ids,f].to_numpy(float)
            valid=okstatus&np.isfinite(x)&np.isfinite(y); x=x[valid]; y=y[valid]
            if not len(x): continue
            d=y-x; vx=np.var(x); vy=np.var(y); den=vx+vy+(x.mean()-y.mean())**2
            summary.append(dict(**base,feature=f,n_paired=len(x),pearson_r=np.corrcoef(x,y)[0,1] if len(x)>2 and vx>0 and vy>0 else np.nan,ccc=2*np.mean((x-x.mean())*(y-y.mean()))/den if den>0 else np.nan,mae=np.mean(abs(d)),bias=d.mean(),normalized_mae=np.mean(abs(d))/np.sqrt(vx) if vx>0 else np.nan))
        if complete.sum()>5:
            x=xmat[complete]; y=ymat[complete]; keep=np.std(x,axis=0)>1e-12
            if keep.sum()>=5:
                sc=StandardScaler().fit(x[:,keep]); z=sc.transform(x[:,keep]); v=sc.transform(y[:,keep])
                if min(np.linalg.matrix_rank(z-z.mean(0)),np.linalg.matrix_rank(v-v.mean(0)))>=5:
                    p1=PCA(n_components=5).fit(z); p2=PCA(n_components=5).fit(v)
                    angle=np.degrees(subspace_angles(p1.components_.T,p2.components_.T)).max()
                    for k in [2,5]:
                        if min(len(np.unique(z,axis=0)),len(np.unique(v,axis=0)))<k: continue
                        l1=AgglomerativeClustering(n_clusters=k,linkage="ward").fit_predict(z)
                        l2=AgglomerativeClustering(n_clusters=k,linkage="ward").fit_predict(v)
                        reprs.append(dict(**base,k=k,n_complete=int(complete.sum()),n_features=int(keep.sum()),ari=adjusted_rand_score(l1,l2),max_principal_angle_deg=angle))
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    for name,data in [("stress_feature_agreement",summary),("stress_coverage",coverage),("stress_representation",reprs)]:
        pd.DataFrame(data).to_csv(out/(name+".csv"),index=False)
    manifest=dict(n_pitches=len(R),n_pitchers=int(R.pitcher.nunique()),n_features=len(cols),seeds=a.seeds,conditions=conditions,parameters=params,
        noise="independent Gaussian x/y coordinate noise, SD fraction of native shoulder-midpoint to ankle-midpoint proxy",
        dropout="independent landmark-frame Bernoulli masks, x/y missing and visibility zero",
        occlusion="one shared contiguous targeted mask overlapping native event window, duration rounded to frames",
        fixed="native event indices supplied; not automatic detection",
        representation="matched complete eligible pitches per condition, reference scaler, Ward k=2,5 and PCA; constant reference columns omitted",
        limitations="synthetic uncalibrated perturbations; no new pose inference, no physical truth, no additional measurement-QC filter; seeds are not independent participants")
    (out/"stress_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=="__main__": main()
