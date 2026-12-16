"""Supplementary participant-level, manual-reference and within-session analyses.

Read-only inputs; private outputs. No detector fitting or tuning.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis_utils import PRIMARY_MODEL_FEATURES, kmeans_numpy
from relative_mechanics import MECHANICAL_WEIGHTS
from validate_events import metric_summary

SEED = 20270122
KEY = "unique_pitch_id"
EVENTS = ["ffc", "release"]
MAN = ["manual_ffc_frame_idx", "manual_release_frame_idx"]
AUTO = ["ffc_frame_idx", "release_frame_idx"]
FIELDS = list(PRIMARY_MODEL_FEATURES)
WEIGHTS = pd.Series(MECHANICAL_WEIGHTS, dtype=float)
PARAMS = dict(max_interp_gap_ms=100., savgol_window_ms=200.,
              event_savgol_window_ms=100., ffc_event_savgol_window_ms=50.,
              ffc_lookback_ms=600., ffc_stability_hold_ms=50.,
              ffc_precontact_window_ms=100., ffc_ground_tolerance_foot_length=.15,
              release_search_start_frac=.45)

def table(path):
    d = pd.read_csv(path, dtype={KEY:str,"pitcher_id":str,"pitch_id":str,"video_file":str})
    if KEY not in d:
        if not {"pitcher_id","pitch_id"} <= set(d):
            raise ValueError(f"Missing pitch key: {path}")
        d[KEY] = d.pitcher_id + "_" + d.pitch_id
    if d[KEY].isna().any() or d[KEY].duplicated().any():
        raise ValueError(f"Missing/duplicate pitch IDs in {path}")
    return d

def num(d, cols):
    return d[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan)

def save(a,d,name):
    a.out.mkdir(parents=True,exist_ok=True)
    d.to_csv(a.out/name,index=False)

def load_sets(a):
    f=table(a.features)
    dev=table(a.development)
    old=table(a.holdout)
    for d in (dev,old):
        if not set(d[KEY]) <= set(f[KEY]):
            raise ValueError("Annotation IDs not found in archived features")
    if set(dev[KEY]) & set(old[KEY]):
        raise ValueError("Development and old holdout overlap")
    if f.pitcher_id.isna().any() or f.video_file.isna().any():
        raise ValueError("Missing pitcher or video identifier")
    devp=set(f.loc[f[KEY].isin(dev[KEY]),"pitcher_id"])
    oldp=set(f.loc[f[KEY].isin(old[KEY]),"pitcher_id"])
    unseen=set(f.pitcher_id)-devp-oldp
    if len(devp)!=5 or len(oldp)!=5 or devp!=oldp or len(unseen)!=3:
        raise ValueError(f"Expected 5 development/holdout and 3 unseen pitchers; got {len(devp)}, {len(oldp)}, {len(unseen)}")
    return f,dev,old,unseen

def selection(a):
    f,dev,old,unseen=load_sets(a)
    rows=[]
    for pid,g in f[f.pitcher_id.isin(unseen)].groupby("pitcher_id",sort=True):
        g=g.sort_values(KEY)
        if len(g)<a.n:
            raise ValueError(f"Fewer than {a.n} pitches for one unseen participant")
        rows.append(g.sample(n=a.n,random_state=SEED))
    sample=pd.concat(rows).sort_values(["pitcher_id",KEY])[["unique_pitch_id","pitcher_id","pitch_id","video_file"]].reset_index(drop=True)
    path=a.out/"unseen_selection.csv"
    if path.exists():
        prior=table(path)
        if not sample.equals(prior[sample.columns]):
            raise ValueError("Existing selection differs; use a fresh output directory, not reselection")
    else:
        save(a,sample,path.name)
    missing=[p for p in sample.video_file if not (a.videos/p).is_file()]
    print(f"Locked {len(sample)} pitches from {len(unseen)} unseen pitchers; missing video files: {len(missing)}")
    if missing:
        raise FileNotFoundError(f"Check --videos. First missing file: {missing[0]}")
    return sample

def annotate(a):
    from manual_event_annotator import annotate_video, load_existing, save_annotation
    import cv2
    s=selection(a)
    out=a.out/"unseen_manual.csv"
    existing=load_existing(out)
    if not set(existing[KEY].dropna().astype(str)) <= set(s[KEY]):
        raise ValueError("Unexpected manual annotation IDs")
    try:
        for i,row in s.iterrows():
            prior=existing[existing[KEY].astype(str)==row[KEY]]
            prior=prior.iloc[0] if len(prior) else None
            if prior is not None and (all(pd.notna(prior[k]) for k in MAN) or prior.get("notes")=="unobservable"):
                continue
            print("Press S if either event cannot be determined visually; pitch will be marked unobservable.",flush=True)
            result=annotate_video(a.videos/row.video_file,row,i,len(s),prior,allow_unobservable=True)
            # Never save a reversed pair as complete; preserve valid partial progress.
            f,r=result["ffc"],result["release"]
            if f is not None and r is not None and f>=r:
                raise ValueError("Invalid event order; rerun to annotate this pitch")
            if f is not None or r is not None or result["action"]=="unobservable":
                rec={k:row[k] for k in [KEY,"pitcher_id","pitch_id","video_file"]}
                rec.update(dict(zip(MAN,[f,r])),annotator="",notes="unobservable" if result["action"]=="unobservable" else "")
                existing=save_annotation(out,existing,rec)
            if result["action"]=="quit":
                break
    finally:
        cv2.destroyAllWindows()
    print(f"Completed {existing[MAN].notna().all(axis=1).sum()}/{len(s)}")

def check_events(a):
    f,dev,old,unseen=load_sets(a)
    sample=table(a.out/"unseen_selection.csv")
    manual=table(a.out/"unseen_manual.csv")
    if set(sample[KEY])!=set(manual[KEY]) or set(sample.pitcher_id)!=unseen:
        raise ValueError("Complete all selected unseen annotations before evaluation")
    sets=[("original_holdout",old),("unseen",manual)]
    allpairs=[]; sums=[]
    for label,g in sets:
        g=g.copy()
        g["unobservable"]=g.get("notes",pd.Series("",index=g.index)).eq("unobservable")
        d=g[[KEY]+MAN+["unobservable"]].merge(f,on=KEY,validate="one_to_one")
        v=num(d,MAN+AUTO+["fps","n_frames"])
        w=v.loc[~d.unobservable]
        if not np.isfinite(w[MAN+["fps","n_frames"]]).all().all() or (w.fps<=0).any() or (w[MAN]%1!=0).any().any() or (w[MAN[0]]<0).any() or (w[MAN[1]]>=w.n_frames).any() or (w[MAN[0]]>=w[MAN[1]]).any():
            raise ValueError("Invalid or incomplete manual frames")
        d["set"]=label
        v.loc[d.unobservable,MAN]=np.nan
        for event,m,b in zip(EVENTS,MAN,AUTO):
            d[event+"_error"]=v[b]-v[m]
        d["duration_error"]=d.release_error-d.ffc_error
        for pid,h in [("all",d),*d.groupby("pitcher_id")]:
            for event in EVENTS+["duration"]:
                e=h[event+"_error"]; ms=e.abs()*1000/pd.to_numeric(h.fps)
                sums.append(dict(dataset=label,pitcher_id=pid,n_expected=len(h),**metric_summary(e,e.abs(),ms,event)))
        allpairs.append(d)
    save(a,pd.DataFrame(sums),"event_summary.csv")
    print("Compare original holdout against accepted manuscript before interpreting unseen results.")
    print(pd.DataFrame(sums).query("pitcher_id == 'all'").to_string(index=False))
    return pd.concat(allpairs,ignore_index=True)

def fit_reference(x):
    if len(x)<5 or x.isna().any().any():
        return None
    sd=x.std(ddof=0)
    if (sd<=0).any() or not np.isfinite(sd).all():
        return None
    mu=x.mean()
    q=((x-mu)/sd @ WEIGHTS).quantile([1/3,2/3]).to_numpy()
    return mu,sd,q

def score(x,ref):
    if ref is None: return np.nan,"unknown"
    mu,sd,q=ref
    z=(pd.to_numeric(x,errors="coerce").astype(float)-mu)/sd
    if not np.isfinite(z).all(): return np.nan,"unknown"
    value=float(z @ WEIGHTS)
    return value, ("lower" if value<=q[0] else "moderate" if value<=q[1] else "higher")

def agreement(a):
    import extract_features as ef
    d=check_events(a)
    d=d.loc[~d.unobservable].copy()
    if d.empty: raise ValueError("No observable annotated pitches")
    md=pd.read_csv(a.metadata,dtype={"pitcher_id":str,"pitch_id":str,"video_file":str}).set_index("video_file",drop=False)
    if md.index.has_duplicates: raise ValueError("Duplicate video metadata")
    pairs=[]; audit=[]
    cols=list(dict.fromkeys(FIELDS+list(WEIGHTS.index)))
    for _,row in d.iterrows():
        path=a.pose/(Path(row.video_file).stem+"_pose.csv")
        meta=md.loc[row.video_file].to_dict()
        auto=ef.process_file(path,meta,"right",**PARAMS)
        manual=ef.process_file(path,meta,"right",manual_event_indices=tuple(int(row[k]) for k in MAN),**PARAMS)
        archived=np.array([row[k] for k in AUTO+cols],dtype=float)
        current=np.array([auto[k] for k in AUTO+cols],dtype=float)
        match=np.isclose(archived,current,rtol=1e-6,atol=1e-6,equal_nan=True).all()
        match=bool(match and np.isclose(float(row.fps),auto["fps"]) and int(row.n_frames)==auto["n_frames"])
        audit.append({KEY:row[KEY],"set":row["set"],"archived_auto_reproduced":match})
        for k in cols:
            pairs.append({KEY:row[KEY],"set":row["set"],"pitcher_id":row.pitcher_id,"feature":k,"automated":auto[k],"manual":manual[k]})
        print(f"Processed {len(audit)}/{len(d)}; archive match={match}",flush=True)
    save(a,pd.DataFrame(audit),"archive_reproduction.csv")
    if not all(r["archived_auto_reproduced"] for r in audit):
        raise RuntimeError("Archived feature mismatch. Inspect archive_reproduction.csv; do not report paired results until resolved.")
    p=pd.DataFrame(pairs); save(a,p,"manual_feature_pairs.csv")
    summaries=[]
    for (label,feat),g in p.groupby(["set","feature"]):
        x,y=g.automated.to_numpy(float),g.manual.to_numpy(float)
        ok=np.isfinite(x)&np.isfinite(y); diff=x[ok]-y[ok]
        summaries.append(dict(dataset=label,feature=feat,n_expected=len(g),n_paired=int(ok.sum()),
          mae=float(np.mean(abs(diff))) if len(diff) else np.nan,
          bias=float(np.mean(diff)) if len(diff) else np.nan,
          pearson_r=float(np.corrcoef(x[ok],y[ok])[0,1]) if len(diff)>2 and np.std(x[ok])>0 and np.std(y[ok])>0 else np.nan))
    save(a,pd.DataFrame(summaries),"manual_feature_summary.csv")
    # For event-window effects on relative scores, use one frozen reference excluding
    # every annotated target. This isolates segmentation from reference refitting.
    f=eligible_relative(a)
    refdata=f[~f[KEY].isin(d[KEY])].copy()
    refdata[list(WEIGHTS.index)]=num(refdata,list(WEIGHTS.index))
    refdata=refdata.dropna(subset=list(WEIGHTS.index))
    pooled=fit_reference(refdata[list(WEIGHTS.index)])
    refs={pid:fit_reference(g[list(WEIGHTS.index)]) for pid,g in refdata.groupby("pitcher_id")}
    wide=p[p.feature.isin(WEIGHTS.index)].pivot(index=[KEY,"set","pitcher_id"],columns="feature",values=["automated","manual"])
    rows=[]
    for (uid,label,pid),r in wide.iterrows():
        for mode,ref in [("pooled",pooled),("individual",refs.get(pid))]:
            x,b=score(r["automated"],ref); y,c=score(r["manual"],ref)
            rows.append({KEY:uid,"set":label,"pitcher_id":pid,"reference":mode,"auto_score":x,"manual_score":y,"auto_band":b,"manual_band":c})
    save(a,pd.DataFrame(rows),"manual_score_pairs.csv")

def eligible_relative(a):
    from relative_mechanics import eligible_mask
    d=table(a.relative)
    return d.loc[eligible_mask(d)].copy()

def baseline(a):
    f=eligible_relative(a)
    cols=list(WEIGHTS.index)
    f[cols]=num(f,cols); f=f.dropna(subset=cols).sort_values(KEY)
    groups=list(f.groupby("pitcher_id",sort=True))
    if len(groups)!=8 or min(len(g) for _,g in groups)<8:
        raise ValueError("Need eight participants with at least eight complete eligible observations each")
    full=fit_reference(f[cols])
    own={p:fit_reference(g[cols]) for p,g in groups}
    rows=[]
    for rep in range(100):
        rng=np.random.default_rng(SEED+rep)
        train=[]; test=[]
        for p,g in groups:
            idx=rng.permutation(len(g)); n=int(np.floor(.7*len(g)))
            train.append(g.iloc[idx[:n]]); test.append(g.iloc[idx[n:]])
        tr=pd.concat(train); te=pd.concat(test)
        pooled=fit_reference(tr[cols]); refs={p:fit_reference(g[cols]) for p,g in tr.groupby("pitcher_id")}
        for _,r in te.iterrows():
            p=r.pitcher_id
            for mode,ref,comparison in [("pooled",pooled,full),("individual",refs[p],own[p])]:
                x,b=score(r[cols],ref); y,c=score(r[cols],comparison)
                rows.append(dict(replicate=rep,unique_pitch_id=r[KEY],pitcher_id=p,reference=mode,heldout_score=x,heldout_band=b,full_reference_score=y,full_reference_band=c))
    d=pd.DataFrame(rows); save(a,d,"baseline_heldout_pairs.csv")
    d["valid"]=d.heldout_score.notna()&d.full_reference_score.notna()
    d["abs_diff"]=(d.heldout_score-d.full_reference_score).abs()
    d["agreement"]=np.where(d.valid,d.heldout_band==d.full_reference_band,np.nan)
    per=d.groupby(["replicate","reference","pitcher_id"]).agg(n=("valid","size"),n_valid=("valid","sum"),mae=("abs_diff","mean"),agreement=("agreement","mean")).reset_index()
    save(a,per,"baseline_per_pitcher.csv")
    rep=per.groupby(["replicate","reference"]).agg(n=("n","sum"),n_valid=("n_valid","sum"),pitcher_mean_mae=("mae","mean"),pitcher_mean_band_agreement=("agreement","mean")).reset_index()
    save(a,rep,"baseline_replicates.csv")
    print(rep.groupby("reference")[["pitcher_mean_mae","pitcher_mean_band_agreement"]].median().to_string())

def holdout(a):
    # Prespecified entire domain withheld, not just the tested feature.
    d=table(a.model_ready)
    x=num(d,FIELDS)
    if x.isna().any().any(): raise ValueError("Incomplete frozen model matrix")
    domains={
     "throwing_arm": [c for c in FIELDS if c.startswith(("elbow_","wrist_","upper_arm_","forearm_","max_elbow_"))],
     "trunk": [c for c in FIELDS if c.startswith(("trunk_","max_trunk_"))],
     "pelvis_trunk": [c for c in FIELDS if c.startswith(("hip_shoulder_","max_sep_"))],
    }
    outcomes={"throwing_arm":["elbow_ang_vel_max_ffc_to_release","wrist_speed_max_ffc_to_release"],
              "trunk":["trunk_tilt_vel_max_ffc_to_release","trunk_tilt_deg_at_release"],
              "pelvis_trunk":["hip_shoulder_sep_vel_max_ffc_to_release"]}
    records=[]
    for name,excluded in domains.items():
        keep=[c for c in FIELDS if c not in excluded]
        z=x[keep]; sd=z.std(ddof=0)
        z=((z-z.mean())/sd.replace(0,1)).to_numpy()
        labels,_,_,_=kmeans_numpy(z,5,13,n_init=100,max_iter=500)
        for outcome in outcomes[name]:
            assert outcome in excluded
            vals=x[outcome]
            groups=d.pitcher_id
            centered=vals-vals.groupby(groups).transform("mean")
            within_sd=vals.groupby(groups).transform(lambda s:s.std(ddof=0))
            normalized=(centered/within_sd.replace(0,np.nan)).to_numpy()
            # Within-pitcher residualization of cluster indicator and outcome:
            # partial R2 after adding cluster dummies to pitcher fixed effects.
            good=np.isfinite(normalized)
            y=normalized[good]
            if len(y)==0: raise ValueError("No within-pitcher variability")
            P=pd.get_dummies(groups[good],dtype=float).to_numpy()
            L=pd.get_dummies(labels[good],dtype=float).to_numpy()
            s0=np.sum((y-P@np.linalg.lstsq(P,y,rcond=None)[0])**2)
            A=np.column_stack([P,L])
            s1=np.sum((y-A@np.linalg.lstsq(A,y,rcond=None)[0])**2)
            records.append(dict(domain=name,outcome=outcome,n=len(y),n_pitchers=groups[good].nunique(),
                n_features=len(keep),k=5,n_clusters=len(set(labels)),
                n_pitchers_multiple_clusters=sum(len(set(labels[groups==p]))>1 for p in groups.unique()),
                partial_r2=max(0,1-s1/s0) if s0>0 else np.nan,
                incremental_rank=np.linalg.matrix_rank(A)-np.linalg.matrix_rank(P)))
    save(a,pd.DataFrame(records),"domain_holdout_summary.csv")
    print(pd.DataFrame(records).to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","annotate","events","agreement","baseline","holdout"])
    p.add_argument("--root",type=Path,required=True,help="Local study data directory")
    p.add_argument("--out",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--n",type=int,default=10)
    for key in ["features","development","holdout","videos","pose","metadata","relative","model-ready"]:
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    defaults={"features":"outputs/features/pitch_features_master.csv","development":"metadata/manual_event_annotations.csv",
              "holdout":"metadata/manual_event_annotations_holdout.csv","videos":"videos","pose":"outputs/pose",
              "metadata":"metadata/pitch_metadata.csv","relative":"outputs/features/pitch_features_with_relative_mechanics.csv",
              "model_ready":"outputs/analysis/model_ready.csv"}
    for key,val in defaults.items():
        if getattr(a,key) is None: setattr(a,key,a.root/val)
    stages={"prepare":selection,"annotate":annotate,"events":check_events,"agreement":agreement,"baseline":baseline,"holdout":holdout}
    stages[a.stage](a)

if __name__=="__main__":
    main()
