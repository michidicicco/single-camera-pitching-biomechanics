"""ICHI QC reliability diagnostic: existing QC thresholds, no fitting.
Original/geometry-corrected event errors, manual-boundary decisions, and
paired raw-video frame-rate decisions. Descriptive, sparse strata reported.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ichi_video_rate_validation import KEY,read_table
from participant_validation import table,MAN,AUTO

def qc_stats(d):
    rows=[]
    for (dataset,geometry,event),g in d.groupby(["dataset","geometry","event"]):
        for qc,h in g.groupby("qc"):
            rows.append(dict(dataset=dataset,geometry=geometry,event=event,qc=qc,
                n=len(h),n_pitchers=h.pitcher_id.nunique(),
                mae_ms=h.abs_error_ms.mean(),n_over_2_frames=int(h.over_2_frames.sum()),
                fraction_over_2_frames=h.over_2_frames.mean()))
    metrics=[]
    for (dataset,geometry,event),g in d.groupby(["dataset","geometry","event"]):
        flag=g.qc.ne("pass")
        bad=g.over_2_frames
        tp=int((flag&bad).sum()); fp=int((flag&~bad).sum())
        fn=int((~flag&bad).sum()); tn=int((~flag&~bad).sum())
        metrics.append(dict(dataset=dataset,geometry=geometry,event=event,n=len(g),tp=tp,fp=fp,fn=fn,tn=tn,
            sensitivity=tp/(tp+fn) if tp+fn else np.nan,
            specificity=tn/(tn+fp) if tn+fp else np.nan,
            flag_precision=tp/(tp+fp) if tp+fp else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(metrics)

def summarize_decisions(d, fields, auto, manual, score_modes):
    rows=[]
    for key,g in d.groupby(fields,dropna=False):
        if not isinstance(key,tuple): key=(key,)
        r=dict(zip(fields,key))
        valid=g[auto].notna()&g[manual].notna()
        r.update(n=len(g),n_pitchers=g.pitcher_id.nunique(),n_cluster_paired=int(valid.sum()),
                 cluster_agreement=g.loc[valid,auto].eq(g.loc[valid,manual]).mean())
        for mode,x,y,b,c in score_modes:
            ok=np.isfinite(pd.to_numeric(g[x],errors="coerce"))&np.isfinite(pd.to_numeric(g[y],errors="coerce"))&g[b].ne("unknown")&g[c].ne("unknown")
            r[mode+"_n_score_paired"]=int(ok.sum())
            r[mode+"_score_mae"]=(g.loc[ok,x]-g.loc[ok,y]).abs().mean()
            r[mode+"_band_agreement"]=g.loc[ok,b].eq(g.loc[ok,c]).mean()
        rows.append(r)
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--validation",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--corrected",type=Path,default=Path("outputs/ichi_corrected_geometry"))
    p.add_argument("--manual-clusters",type=Path,default=Path("outputs/ichi_manual_clusters"))
    p.add_argument("--manual-diagnostic",type=Path,default=Path("outputs/ichi_manual_cluster_diagnostic"))
    p.add_argument("--rate-output",type=Path,default=Path("outputs/ichi_video_rate_validation"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_qc_reliability"))
    a=p.parse_args()
    raw=read_table(a.root/"outputs/features/pitch_features_master.csv")
    rel=read_table(a.root/"outputs/features/pitch_features_with_relative_mechanical_profiles.csv")
    corrected=read_table(a.corrected/"corrected_features.csv")
    audited=set(corrected.index)
    if len(audited)!=156 or not audited<=set(raw.index)&set(rel.index):
        raise ValueError("Incomplete original/corrected cohort")
    events=[]
    for dataset,path,n in [("original_holdout",a.root/"metadata/manual_event_annotations_holdout.csv",25),("unseen",a.validation/"unseen_manual.csv",30)]:
        ann=table(path).set_index(KEY)
        if len(ann)!=n or not set(ann.index)<=audited:
            raise ValueError("Manual cohort mismatch")
        unobservable=ann.get("notes",pd.Series("",index=ann.index)).eq("unobservable")
        for geometry,features,quality in [("original",raw,rel),("corrected",corrected,corrected)]:
            g=features.loc[ann.index]
            q=quality.loc[ann.index,"measurement_qc_status"].str.lower()
            if not q.isin(["pass","watch","exclude"]).all():
                raise ValueError("Unexpected QC labels")
            fps=pd.to_numeric(g.fps,errors="coerce")
            e1=(pd.to_numeric(g[AUTO[0]],errors="coerce")-pd.to_numeric(ann[MAN[0]],errors="coerce")).where(~unobservable)
            e2=(pd.to_numeric(g[AUTO[1]],errors="coerce")-pd.to_numeric(ann[MAN[1]],errors="coerce")).where(~unobservable)
            for event,e in [("ffc",e1),("release",e2),("duration",e2-e1)]:
                valid=e.notna()&fps.gt(0)&np.isfinite(fps)
                if int(valid.sum())!=n:
                    raise ValueError("Incomplete manual event coverage")
                events.append(pd.DataFrame({KEY:ann.index,"pitcher_id":g.pitcher_id.to_numpy(),
                    "dataset":dataset,"geometry":geometry,"qc":q.to_numpy(),"event":event,
                    "abs_error_ms":(e.abs()*1000/fps).to_numpy(),"over_2_frames":e.abs().gt(2).to_numpy()}))
    ev=pd.concat(events,ignore_index=True)
    event_summary,flags=qc_stats(ev)
    # Compare with archived aggregate MAE so strata cannot silently change cohort.
    old=pd.read_csv(a.validation/"event_summary.csv")
    for (dataset,event),g in ev.loc[ev.geometry=="original"].groupby(["dataset","event"]):
        expected=old.loc[(old.dataset==dataset)&(old.event==event)&(old.pitcher_id=="all")].iloc[0]
        if len(g)!=expected.n or not np.isclose(g.abs_error_ms.mean(),expected.mean_absolute_error_ms,atol=1e-9,rtol=1e-9):
            raise ValueError("Original manual event results mismatch")
    man=read_table(a.manual_clusters/"manual_cluster_pairs.csv")
    diag=read_table(a.manual_diagnostic/"boundary_diagnostic_pairs.csv")
    if len(man)!=55 or set(man.index)!=set(diag.index) or not set(man.index)<=audited:
        raise ValueError("Manual cluster cohort mismatch")
    man["original_qc"]=rel.loc[man.index,"measurement_qc_status"].str.lower()
    man["standardized_shift"]=diag.loc[man.index,"standardized_feature_shift_l2"]
    man_score=pd.read_csv(a.validation/"manual_score_pairs.csv",dtype={KEY:str})
    if len(man_score)!=110 or man_score.duplicated([KEY,"reference"]).any() or set(man_score[KEY])!=set(man.index):
        raise ValueError("Manual score cohort mismatch")
    for mode in ["pooled","individual"]:
        v=man_score.loc[man_score.reference==mode].set_index(KEY).loc[man.index]
        for col in ["auto_score","manual_score","auto_band","manual_band"]:
            man[f"{mode}_{col}"]=v[col]
    manual_stats=summarize_decisions(man,["set","original_qc"],"cluster_auto","cluster_manual",
        [(mode,f"{mode}_auto_score",f"{mode}_manual_score",f"{mode}_auto_band",f"{mode}_manual_band") for mode in ["pooled","individual"]])
    shifts=man.groupby(["set","original_qc"]).standardized_shift.median().rename("median_standardized_feature_shift").reset_index()
    manual_stats=manual_stats.merge(shifts,on=["set","original_qc"],validate="one_to_one")
    rate=read_table(a.rate_output/"paired_results.csv")
    audit=read_table(a.rate_output/"native_reproduction.csv")
    if len(rate)!=50 or set(rate.index)!=set(audit.index) or not set(rate.index)<=audited or not audit.native_archive_match.astype(str).str.lower().eq("true").all():
        raise ValueError("Incomplete 50-pitch rate experiment")
    rate_stats=[]
    for qc in ["qc_60","qc_30"]:
        d=summarize_decisions(rate,[qc],"cluster_60","cluster_30",
            [(mode,f"{mode}_score_60",f"{mode}_score_30",f"{mode}_band_60",f"{mode}_band_30") for mode in ["pooled","individual"]])
        d=d.rename(columns={qc:"qc"})
        d.insert(0,"qc_assessed_at",qc)
        rate_stats.append(d)
    rate_stats=pd.concat(rate_stats,ignore_index=True)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,d in [("event_qc_summary",event_summary),("event_qc_flag_performance",flags),
                   ("manual_boundary_qc_summary",manual_stats),("video_rate_qc_summary",rate_stats)]:
        d.to_csv(a.out/f"{name}.csv",index=False)
    print("Original timing results reproduced. Existing QC thresholds only.")
    print("Unseen event QC strata:")
    print(event_summary.loc[event_summary.dataset=="unseen"].round(3).to_string(index=False))
    print("Unseen QC flags versus >2-frame event discrepancy:")
    print(flags.loc[flags.dataset=="unseen"].round(3).to_string(index=False))
    print("Manual-boundary decisions by original QC:")
    print(manual_stats.round(4).to_string(index=False))
    print("Video-rate decisions by original and reduced-rate QC:")
    print(rate_stats.round(4).to_string(index=False))
    print("Descriptive diagnostic; two-frame criterion is not a clinical threshold.")
if __name__=="__main__":
    main()
