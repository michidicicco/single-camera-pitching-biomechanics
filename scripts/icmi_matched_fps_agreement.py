"""Matched absolute cutoff across FPS and participant-weighted agreement."""
import argparse,inspect,json,tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfreqz,sosfiltfilt
from scipy.optimize import brentq
import extract_features as ef

@lru_cache(None)
def design(fps,target):
    def gain(c):
        return abs(sosfreqz(butter(2,c,fs=fps,output="sos"),worN=[target],fs=fps)[1][0])**2
    cutoff=brentq(lambda c:gain(c)-2**(-.5),fps*1e-5,fps*.49999)
    return cutoff,butter(2,cutoff,fs=fps,output="sos")

def summarize(t,ref_condition,keys,cols,label):
    ref=t[t.condition==ref_condition].set_index("pitch")
    if ref.index.has_duplicates: raise ValueError("Duplicate reference pitch")
    rows=[]
    for key,g in t[t.condition!=ref_condition].groupby(keys):
        key=key if isinstance(key,tuple) else (key,)
        g=g.set_index("pitch")
        if g.index.has_duplicates: raise ValueError("Duplicate test pitch")
        ids=ref.index.intersection(g.index)
        # Common complete cases across all configurations of this dataset.
        common=set(ref.index[np.isfinite(ref[cols].to_numpy(float)).all(axis=1)])
        for _,h in t.groupby(["condition"]+([ "offset"] if "offset" in t else [])):
            common &= set(h.loc[np.isfinite(h[cols].to_numpy(float)).all(axis=1),"pitch"])
        for subset in ["pairwise","common_complete"]:
            use=ids if subset=="pairwise" else ids[ids.isin(common)]
            for f in cols:
                x=ref.loc[use,f].to_numpy(float); y=g.loc[use,f].to_numpy(float)
                pid=ref.loc[use,"pitcher"].astype(str).to_numpy()
                ok=np.isfinite(x)&np.isfinite(y)
                x,y,pid=x[ok],y[ok],pid[ok]
                if not len(x): continue
                d=y-x; groups=np.unique(pid)
                for weighting in ["pitch","equal_pitcher"]:
                    w=np.ones(len(x))/len(x) if weighting=="pitch" else np.array([1/(len(groups)*sum(pid==p)) for p in pid])
                    mx=np.sum(w*x); my=np.sum(w*y); bias=np.sum(w*d)
                    vx=np.sum(w*(x-mx)**2); vy=np.sum(w*(y-my)**2); cov=np.sum(w*(x-mx)*(y-my))
                    den=vx+vy+(mx-my)**2
                    within=sum(np.sum(w[pid==p]*(d[pid==p]-np.average(d[pid==p],weights=w[pid==p]))**2) for p in groups)
                    between=sum(w[pid==p].sum()*(np.average(d[pid==p],weights=w[pid==p])-bias)**2 for p in groups)
                    sd=np.sqrt(within+between)
                    rows.append(dict(dataset=label,**dict(zip(keys,key)),subset=subset,feature=f,weighting=weighting,n_pitches=len(x),n_pitchers=len(groups),pearson_r=cov/np.sqrt(vx*vy) if vx>0 and vy>0 else np.nan,ccc=2*cov/den if den>0 else np.nan,bias=bias,mae=np.sum(w*abs(d)),normalized_mae=np.sum(w*abs(d))/np.sqrt(vx) if vx>0 else np.nan,within_difference_variance=within,between_pitcher_mean_variance=between,descriptive_loa_lower=bias-1.96*sd,descriptive_loa_upper=bias+1.96*sd))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose-dir",type=Path,required=True)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--common-features",type=Path,default=Path("outputs/icmi/controlled_smoothing/common_features.csv"))
    p.add_argument("--ablation-pairs",type=Path,default=Path("outputs/icmi/temporal_ablation/ablation_pairs_local.csv"))
    p.add_argument("--filter-pairs",type=Path,default=Path("outputs/icmi/filter_comparison/filter_pairs_local.csv"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/icmi/matched_fps_agreement"))
    p.add_argument("--cutoff",type=float,default=5.)
    a=p.parse_args()
    cols=pd.read_csv(a.common_features).feature.tolist()
    md=ef.load_metadata(a.metadata).set_index("video_file",drop=False)
    if md.index.has_duplicates: raise ValueError("Duplicate metadata")
    params=dict(max_interp_gap_ms=100.,savgol_window_ms=200.,event_savgol_window_ms=100.,ffc_event_savgol_window_ms=50.,ffc_lookback_ms=600.,ffc_stability_hold_ms=50.,ffc_precontact_window_ms=100.,ffc_ground_tolerance_foot_length=.15,release_search_start_frac=.45)
    src=inspect.getsource(ef.process_file); anchor="    sequence_ok = bool("
    if src.count(anchor)!=1: raise RuntimeError("Unexpected extractor version")
    patch="    if _fixed_times is not None:\n        ts = pd.to_numeric(df['timestamp_ms']).to_numpy(float)\n        ffc_idx = int(np.argmin(abs(ts - _fixed_times[0])))\n        release_idx = int(np.argmin(abs(ts - _fixed_times[1])))\n"
    scope=dict(vars(ef)); exec(compile(src.replace(anchor,patch+anchor),"<matched_fps>","exec"),scope)
    rows=[]; audit=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,path in enumerate(sorted(a.pose_dir.glob("*_pose.csv"))):
            df=pd.read_csv(path); fps,valid,_=ef.resolve_fps(df)
            if not valid or abs(fps-60)>.5: continue
            if not np.array_equal(pd.to_numeric(df.frame_idx).to_numpy(),np.arange(len(df))): raise ValueError("Nonconsecutive frames")
            if "timestamp_ms" not in df: df["timestamp_ms"]=np.arange(len(df))*1000/fps
            ts=pd.to_numeric(df.timestamp_ms).to_numpy()
            if not np.isfinite(ts).all() or np.any(np.diff(ts)<=0): raise ValueError("Invalid timestamps")
            meta=md.loc[df.video_file.iloc[0]].to_dict(); dest=Path(tmp)/path.name
            scope["preprocess_xy"]=ef.preprocess_xy; scope["_fixed_times"]=None
            ref=scope["process_file"](path,meta,"right",**params)
            times=(ref["ffc_time_ms"],ref["release_time_ms"])
            if not np.isfinite(times).all() or times[0]>=times[1]: continue
            for name,offset in [("native60",-1),("even30",0),("odd30",1)]:
                sub=df.copy() if offset<0 else df.iloc[offset::2].copy()
                rate=fps if offset<0 else fps/2
                if not 0<a.cutoff<rate/2: raise ValueError("Invalid cutoff")
                sub["fps"]=rate; sub["fps_source"]="controlled_trajectory_decimation" if offset>=0 else "source_metadata"
                sub["frame_idx"]=np.arange(len(sub))
                cutoff,sos=design(rate,a.cutoff); counts=[0,0]
                def preprocess(arr,max_gap_frames,smooth_window_frames,poly=2):
                    gap=ef.longest_nan_run_2d(arr)
                    out=ef.interpolate_short_internal_gaps_2d(arr,max_gap_frames)
                    for axis in range(out.shape[1]):
                        for start,end in ef.contiguous_finite_runs(out[:,axis]):
                            n=end-start
                            if n<5: counts[1]+=1; continue
                            out[start:end,axis]=sosfiltfilt(sos,out[start:end,axis],padlen=min(9,n-1)); counts[0]+=1
                    return out,gap
                scope["preprocess_xy"]=preprocess; scope["_fixed_times"]=times
                sub.to_csv(dest,index=False)
                r=scope["process_file"](dest,meta,"right",**params)
                rows.append(dict(pitch=i,pitcher=str(ref["pitcher_id"]),condition=name,status=r["processing_status"],**{f:r[f] for f in cols}))
                audit.append(dict(condition=name,fps=rate,effective_cutoff_hz=a.cutoff,design_cutoff_hz=cutoff,filtered_runs=counts[0],short_runs=counts[1]))
            print(f"Matched cutoff: {len(rows)//3} source pitches processed",flush=True)
    if not rows: raise ValueError("No eligible native60 trajectories")
    t=pd.DataFrame(rows)
    results=summarize(t,"native60",["condition"],cols,"matched_cutoff")
    ab=pd.read_csv(a.ablation_pairs); fi=pd.read_csv(a.filter_pairs)
    results+=summarize(ab,"native60",["condition","offset"],cols,"ablation")
    results+=summarize(fi,"savgol",["condition"],cols,"alternative_filters")
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/"participant_agreement.csv",index=False)
    t.groupby(["condition","status"]).size().rename("n").reset_index().to_csv(out/"matched_fps_coverage.csv",index=False)
    q=pd.DataFrame(audit); q.groupby(["condition","fps","effective_cutoff_hz","design_cutoff_hz"],as_index=False)[["filtered_runs","short_runs"]].sum().to_csv(out/"matched_fps_design.csv",index=False)
    t.to_csv(out/"matched_fps_pairs_local.csv",index=False)
    m=dict(n_pitches=int(t.pitch.nunique()),n_pitchers=int(t.pitcher.nunique()),cutoff_hz=a.cutoff,parameters=params,
        filter="second-order Butterworth per pass; squared forward-backward magnitude matched to -3 dB at identical Hz; finite runs; no pre-decimation antialias",
        events="native SG event times mapped to nearest retained sample",agreement="equal pitcher and pitch weighted empirical moments; within and between pitcher variance decomposition; descriptive limits only, not inferential repeated measures limits",
        limitations="two pitchers in cross-FPS and ablation; eight in filter comparison; no measurement QC; same cutoff does not ensure identical frequency response, interpolation or boundary handling")
    (out/"matched_fps_manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    print(json.dumps(m,indent=2),flush=True)
if __name__=="__main__": main()
