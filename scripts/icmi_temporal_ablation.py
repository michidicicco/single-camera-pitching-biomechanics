"""Paired temporal ablation and descriptive agreement; does not edit extractor."""
import argparse, inspect, tempfile, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
import extract_features as ef

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose-dir",type=Path,required=True)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--common-features",type=Path,default=Path("outputs/icmi/controlled_smoothing/common_features.csv"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/icmi/temporal_ablation"))
    a=p.parse_args()
    cols=list(dict.fromkeys(["ffc_time_ms","release_time_ms","ffc_to_release_ms"]+pd.read_csv(a.common_features).feature.tolist()))
    md=ef.load_metadata(a.metadata).set_index("video_file",drop=False)
    if md.index.has_duplicates: raise ValueError("Duplicate metadata")
    params=dict(max_interp_gap_ms=100.,savgol_window_ms=200.,event_savgol_window_ms=100.,ffc_event_savgol_window_ms=50.,ffc_lookback_ms=600.,ffc_stability_hold_ms=50.,ffc_precontact_window_ms=100.,ffc_ground_tolerance_foot_length=.15,release_search_start_frac=.45)
    source=inspect.getsource(ef.process_file)
    anchor="    sequence_ok = bool("
    if source.count(anchor)!=1: raise RuntimeError("Unexpected extractor version")
    patch="""    if _fixed_times is not None:
        ts = pd.to_numeric(df['timestamp_ms']).to_numpy(float)
        ffc_idx = int(np.argmin(np.abs(ts - _fixed_times[0])))
        release_idx = int(np.argmin(np.abs(ts - _fixed_times[1])))
"""
    scope=dict(vars(ef))
    scope["_fixed_times"]=None
    exec(compile(source.replace(anchor,patch+anchor),"<icmi_ablation>","exec"),scope)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,path in enumerate(sorted(a.pose_dir.glob("*_pose.csv"))):
            df=pd.read_csv(path)
            fps,valid,_=ef.resolve_fps(df)
            if not valid or abs(fps-60)>.5: continue
            if not np.array_equal(pd.to_numeric(df.frame_idx).to_numpy(),np.arange(len(df))): raise ValueError("Nonconsecutive frames")
            if "timestamp_ms" not in df: df["timestamp_ms"]=np.arange(len(df))*1000/fps
            ts=pd.to_numeric(df.timestamp_ms).to_numpy()
            if not np.isfinite(ts).all() or np.any(np.diff(ts)<=0): raise ValueError("Invalid timestamps")
            meta=md.loc[df.video_file.iloc[0]].to_dict()
            dest=Path(tmp)/path.name
            def run(sub,condition,offset=-1,fixed=None,skipped=0,filtered=0):
                sub.to_csv(dest,index=False)
                scope["_fixed_times"]=fixed
                r=scope["process_file"](dest,meta,"right",**params)
                rows.append(dict(pitch=i,pitcher=str(r["pitcher_id"]),condition=condition,offset=offset,status=r["processing_status"],skipped_runs=skipped,filtered_runs=filtered,**{f:r[f] for f in cols}))
                return r
            ref=run(df,"native60")
            times=(ref["ffc_time_ms"],ref["release_time_ms"])
            aa=df.copy()
            sos=butter(4,12,fs=fps,output="sos")
            skipped=filtered=0
            for col in [c for c in df if c.endswith(("_x","_y")) and "_world_" not in c]:
                v=pd.to_numeric(df[col],errors="coerce").to_numpy(float).copy()
                for start,end in ef.contiguous_finite_runs(v):
                    try:
                        v[start:end]=sosfiltfilt(sos,v[start:end])
                        filtered+=1
                    except ValueError: skipped+=1
                aa[col]=v
            for offset in [0,1]:
                for label,src in [("raw",df),("antialias",aa)]:
                    sub=src.iloc[offset::2].copy()
                    sub["fps"]=fps/2
                    sub["fps_source"]="controlled_trajectory_decimation"
                    sub["fps_is_fallback"]=0
                    sub["frame_idx"]=np.arange(len(sub))
                    kwargs=dict(skipped=skipped if label=="antialias" else 0,filtered=filtered if label=="antialias" else 0)
                    run(sub,label+"_redetect",offset,**kwargs)
                    if np.isfinite(times).all() and times[0]<times[1]:
                        run(sub,label+"_fixed",offset,times,**kwargs)
    if not rows: raise ValueError("No eligible source trajectories")
    t=pd.DataFrame(rows)
    ref=t[t.condition=="native60"].set_index("pitch")
    results=[]; coverage=[]
    for (cond,offset),g in t[t.condition!="native60"].groupby(["condition","offset"]):
        g=g.set_index("pitch")
        ids=ref.index.intersection(g.index)
        coverage.append(dict(condition=cond,offset=offset,n_source=len(ref),n_processed=len(g),n_ok=int(g.status.eq("ok").sum()),skipped_runs=int(g.skipped_runs.sum()),filtered_runs=int(g.filtered_runs.sum())))
        for f in cols:
            x=ref.loc[ids,f].to_numpy(float); y=g.loc[ids,f].to_numpy(float)
            ok=np.isfinite(x)&np.isfinite(y)
            x,y=x[ok],y[ok]
            if not len(x): continue
            d=y-x; vx=np.var(x); vy=np.var(y)
            den=vx+vy+(x.mean()-y.mean())**2
            sd=np.std(d,ddof=1) if len(d)>1 else np.nan
            results.append(dict(condition=cond,offset=offset,feature=f,n_paired=len(x),pearson_r=np.corrcoef(x,y)[0,1] if len(x)>2 and vx>0 and vy>0 else np.nan,ccc=2*np.mean((x-x.mean())*(y-y.mean()))/den if den>0 else np.nan,bias=d.mean(),mae=np.mean(abs(d)),rmse=np.sqrt(np.mean(d*d)),normalized_mae=np.mean(abs(d))/np.sqrt(vx) if vx>0 else np.nan,descriptive_loa_lower=d.mean()-1.96*sd,descriptive_loa_upper=d.mean()+1.96*sd))
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/"ablation_agreement.csv",index=False)
    pd.DataFrame(coverage).to_csv(out/"ablation_coverage.csv",index=False)
    # Local paired values for future agreement plots; do not publish participant data.
    t.to_csv(out/"ablation_pairs_local.csv",index=False)
    manifest=dict(n_source=len(ref),n_pitchers=int(ref.pitcher.nunique()),parameters=params,antialias="fourth-order Butterworth 12 Hz, forward-backward, finite runs; short runs skipped",fixed_events="nearest retained sample to native event time; event confidence fields not used",agreement="pairwise finite values; descriptive limits of agreement ignore repeated-measures dependence; no physical ground truth",limitations="FPS-dependent processing retained; not a matched-filter-support experiment")
    (out/"ablation_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(pd.DataFrame(coverage).to_string(index=False))
    print(json.dumps(manifest,indent=2))
if __name__=="__main__": main()
