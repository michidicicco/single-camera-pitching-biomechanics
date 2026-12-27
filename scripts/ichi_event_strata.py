"""ICHI descriptive event-error strata, using existing frozen manual annotations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from participant_validation import table, KEY, MAN, AUTO, num
from validate_events import metric_summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--validation",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_event_strata"))
    a=p.parse_args()
    f=table(a.root/"outputs/features/pitch_features_master.csv")
    q=table(a.root/"outputs/features/pitch_features_with_relative_mechanical_profiles.csv")
    old=table(a.root/"metadata/manual_event_annotations_holdout.csv")
    unseen=table(a.validation/"unseen_manual.csv")
    selection=table(a.validation/"unseen_selection.csv")
    if set(unseen[KEY])!=set(selection[KEY]) or set(old[KEY])&set(unseen[KEY]):
        raise ValueError("Annotation selection mismatch")
    if len(old)!=25 or len(unseen)!=30:
        raise ValueError("Expected 25 original holdout and 30 unseen pitches")
    if not (set(old[KEY]) | set(unseen[KEY])) <= (set(f[KEY]) & set(q[KEY])):
        raise ValueError("Missing archived pitch")
    rows=[]
    for dataset,manual in [("original_holdout",old),("unseen",unseen)]:
        manual=manual.copy()
        manual["unobservable"]=manual.get("notes",pd.Series("",index=manual.index)).eq("unobservable")
        d=manual[[KEY,*MAN,"unobservable"]].merge(
            f[[KEY,"pitcher_id","camera_view","fps","n_frames",*AUTO]],on=KEY,validate="one_to_one")
        d=d.merge(q[[KEY,"measurement_qc_status"]],on=KEY,validate="one_to_one")
        v=num(d,MAN+AUTO+["fps","n_frames"])
        valid=~d.unobservable
        w=v.loc[valid]
        if not np.isfinite(w[MAN+["fps","n_frames"]]).all().all() or (w.fps<=0).any() or (w[MAN]%1!=0).any().any() or (w[MAN[0]]<0).any() or (w[MAN[1]]>=w.n_frames).any() or (w[MAN[0]]>=w[MAN[1]]).any():
            raise ValueError("Invalid manual event labels")
        d["fps_group"]=np.select([np.isclose(v.fps,30,atol=.15,rtol=0),np.isclose(v.fps,60,atol=.15,rtol=0)],["30","60"],default="other")
        d["camera_view"]=d.camera_view.fillna("unknown").astype(str).str.strip().replace("","unknown")
        d["measurement_qc_status"]=d.measurement_qc_status.fillna("unknown").astype(str).str.lower()
        d["ffc_error"]=(v[AUTO[0]]-v[MAN[0]]).where(valid)
        d["release_error"]=(v[AUTO[1]]-v[MAN[1]]).where(valid)
        d["duration_error"]=d.release_error-d.ffc_error
        d["fps"]=v.fps
        strata=[("all","all",d)]
        for field in ["pitcher_id","fps_group","camera_view","measurement_qc_status"]:
            strata.extend((field,str(level),g) for level,g in d.groupby(field,dropna=False))
        for field,level,g in strata:
            for event in ["ffc","release","duration"]:
                e=g[event+"_error"]
                ms=e*1000/g.fps
                rows.append(dict(dataset=dataset,stratum=field,level=level,n_expected=len(g),
                    n_pitchers=g.pitcher_id.nunique(),mean_signed_error_ms=ms.mean(),
                    **metric_summary(e,e.abs(),ms.abs(),event)))
    result=pd.DataFrame(rows)
    reference=pd.read_csv(a.validation/"event_summary.csv")
    for dataset in ["original_holdout","unseen"]:
        for event in ["ffc","release","duration"]:
            actual=result.loc[(result.dataset==dataset)&(result.stratum=="all")&(result.event==event)].iloc[0]
            expected=reference.loc[(reference.dataset==dataset)&(reference.pitcher_id=="all")&(reference.event==event)].iloc[0]
            for k in ["n","mean_absolute_frame_error","mean_absolute_error_ms","within_2_frames_fraction"]:
                if k in expected and not np.isclose(actual[k],expected[k],atol=1e-9,rtol=1e-9):
                    raise ValueError(f"Original event summary mismatch: {dataset}, {event}, {k}")
    a.out.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.out/"event_strata_summary.csv",index=False)
    cols=["dataset","stratum","level","n_expected","n_pitchers","event","n","mean_signed_error_ms","mean_absolute_error_ms","within_2_frames_fraction"]
    print("Original holdout and unseen aggregate event results reproduced.")
    print(result.loc[result.stratum!="pitcher_id",cols].round(3).to_string(index=False))
    print("Descriptive strata only: pitcher, camera view and native rate may be confounded.")
if __name__=="__main__":
    main()
