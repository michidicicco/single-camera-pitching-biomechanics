"""Compare frequency-matched kinematic filters at fixed reference events."""
import argparse, inspect, json
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs, freqz, butter, sosfreqz, sosfiltfilt
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
import extract_features as ef

@lru_cache(maxsize=None)
def design(w,fps):
    target=2**(-.5)
    b=savgol_coeffs(w,2)
    f,h=freqz(b,worN=8192,fs=fps)
    j=np.flatnonzero(abs(h)<=target)[0]
    fc=brentq(lambda z:abs(freqz(b,worN=[z],fs=fps)[1][0])-target,f[j-1],f[j])
    def gain(s):
        n=np.arange(-int(4*s+.5),int(4*s+.5)+1)
        q=np.exp(-.5*(n/s)**2); q/=q.sum()
        return np.sum(q*np.cos(2*np.pi*fc*n/fps))
    sigma=brentq(lambda s:gain(s)-target,.05,50)
    cutoff=brentq(lambda c:abs(sosfreqz(butter(2,c,fs=fps,output="sos"),worN=[fc],fs=fps)[1][0])**2-target,fps*1e-5,fps*.49999)
    return fc,sigma,cutoff

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose-dir",type=Path,required=True)
    p.add_argument("--metadata",type=Path,required=True)
    p.add_argument("--common-features",type=Path,default=Path("outputs/icmi/controlled_smoothing/common_features.csv"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/icmi/filter_comparison"))
    a=p.parse_args()
    cols=pd.read_csv(a.common_features).feature.tolist()
    md=ef.load_metadata(a.metadata).set_index("video_file",drop=False)
    if md.index.has_duplicates: raise ValueError("Duplicate metadata")
    params=dict(max_interp_gap_ms=100.,savgol_window_ms=200.,event_savgol_window_ms=100.,ffc_event_savgol_window_ms=50.,ffc_lookback_ms=600.,ffc_stability_hold_ms=50.,ffc_precontact_window_ms=100.,ffc_ground_tolerance_foot_length=.15,release_search_start_frac=.45)
    src=inspect.getsource(ef.process_file)
    anchor="    sequence_ok = bool("
    if src.count(anchor)!=1: raise RuntimeError("Unexpected extractor version")
    scope=dict(vars(ef))
    exec(compile(src.replace(anchor,"    if _fixed_indices is not None:\n        ffc_idx, release_idx = _fixed_indices\n"+anchor),"<filters>","exec"),scope)
    rows=[]; audits=[]; coverage=[]
    for i,path in enumerate(sorted(a.pose_dir.glob("*_pose.csv"))):
        df=pd.read_csv(path); fps,valid,_=ef.resolve_fps(df)
        if not valid: continue
        meta=md.loc[df.video_file.iloc[0]].to_dict()
        scope["preprocess_xy"]=ef.preprocess_xy; scope["_fixed_indices"]=None
        ref=scope["process_file"](path,meta,"right",**params)
        coverage.append(dict(condition="reference",status=ref["processing_status"]))
        if ref["processing_status"]!="ok": continue
        scope["_fixed_indices"]=(int(ref["ffc_frame_idx"]),int(ref["release_frame_idx"]))
        for name in ["savgol","gaussian","butterworth"]:
            counts={}
            def preprocess(arr,max_gap_frames,smooth_window_frames,poly=2):
                gap=ef.longest_nan_run_2d(arr)
                out=ef.interpolate_short_internal_gaps_2d(arr,max_gap_frames)
                for axis in range(out.shape[1]):
                    for start,end in ef.contiguous_finite_runs(out[:,axis]):
                        n=end-start; w=min(smooth_window_frames,n if n%2 else n-1)
                        if w<5: continue
                        fc,sigma,cutoff=design(w,fps)
                        counts[w]=counts.get(w,0)+1
                        seg=out[start:end,axis]
                        if name=="gaussian": val=gaussian_filter1d(seg,sigma,mode="reflect",truncate=4.)
                        elif name=="butterworth": val=sosfiltfilt(butter(2,cutoff,fs=fps,output="sos"),seg,padlen=min(9,n-1))
                        else: val=ef.savgol_filter(seg,w,2,mode="interp")
                        out[start:end,axis]=val
                return out,gap
            scope["preprocess_xy"]=preprocess
            r=scope["process_file"](path,meta,"right",**params)
            rows.append(dict(pitch=i,pitcher=str(ref["pitcher_id"]),fps=fps,condition=name,**{f:r[f] for f in cols}))
            coverage.append(dict(condition=name,status=r["processing_status"]))
            for w,n in counts.items():
                fc,sigma,cutoff=design(w,fps)
                audits.append(dict(condition=name,fps=fps,sg_frames=w,sg_endpoint_span_ms=1000*(w-1)/fps,target_3db_hz=fc,gaussian_sigma_samples=sigma,butterworth_cutoff_hz=cutoff,n_coordinate_runs=n))
            if name=="savgol" and not np.allclose([ref[f] for f in cols],[r[f] for f in cols],equal_nan=True): raise RuntimeError("Reference reproduction failed")
    if not rows: raise ValueError("No eligible trajectories")
    t=pd.DataFrame(rows); ref=t[t.condition=="savgol"].set_index("pitch"); results=[]
    for name in ["gaussian","butterworth"]:
        g=t[t.condition==name].set_index("pitch").loc[ref.index]
        for group in ["pooled"]+sorted(ref.fps.round().astype(int).unique().tolist()):
            mask=np.ones(len(ref),bool) if group=="pooled" else ref.fps.round().astype(int).eq(group).to_numpy()
            for f in cols:
                x=ref[f].to_numpy(float); y=g[f].to_numpy(float)
                ok=mask&np.isfinite(x)&np.isfinite(y); x,y=x[ok],y[ok]
                if not len(x): continue
                d=y-x; vx=np.var(x); vy=np.var(y); den=vx+vy+(x.mean()-y.mean())**2
                results.append(dict(condition=name,fps_group=group,feature=f,n_paired=len(x),pearson_r=np.corrcoef(x,y)[0,1] if len(x)>2 and vx>0 and vy>0 else np.nan,ccc=2*np.mean((x-x.mean())*(y-y.mean()))/den if den>0 else np.nan,bias=d.mean(),mae=np.mean(abs(d)),normalized_mae=np.mean(abs(d))/np.sqrt(vx) if vx>0 else np.nan))
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/"filter_agreement.csv",index=False)
    q=pd.DataFrame(audits)
    q.groupby([c for c in q if c!="n_coordinate_runs"],as_index=False).n_coordinate_runs.sum().to_csv(out/"filter_design_audit.csv",index=False)
    pd.DataFrame(coverage).groupby(["condition","status"]).size().rename("n").reset_index().to_csv(out/"filter_coverage.csv",index=False)
    t.to_csv(out/"filter_pairs_local.csv",index=False)
    m=dict(n_pitches=len(ref),n_pitchers=int(ref.pitcher.nunique()),n_features=len(cols),parameters=params,matching="first -3 dB SG amplitude crossing matched per finite run; Gaussian discrete truncated kernel; Butterworth squared forward-backward response",events="native SG indices fixed",limitations="interior frequency matching only; different boundary behavior; pairwise finite features; no additional QC filtering")
    (out/"filter_manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    print(json.dumps(m,indent=2))
if __name__=="__main__": main()
