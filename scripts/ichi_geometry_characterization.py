"""ICHI aspect-ratio verification: corrected feature characterization and
manual-event reference comparison on the original cohort.
Secondary refits only; no detector tuning, resampling or ICMI outputs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ichi_video_rate_validation import (KEY,FIELDS,WEIGHTS,MODES,read_table,finite,close,
    canonicalize_relative_archive,eligible_mask,score_reference,project_score,
    standardize_matrix,silhouette_score_numpy,adjusted_rand_index,EXPECTED_COUNTS,EXPECTED_SILHOUETTE)
from analysis_utils import kmeans_numpy,within_pitcher_zscore
from participant_validation import table,MAN,AUTO
from validate_events import metric_summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--corrected",type=Path,default=Path("outputs/ichi_corrected_geometry"))
    p.add_argument("--validation",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--matched",type=Path,default=Path("outputs/ichi_matched_k"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_geometry_characterization"))
    a=p.parse_args()
    mf=json.loads((a.corrected/"manifest.json").read_text())
    if mf.get("status")!="complete" or mf.get("n_completed")!=156 or mf.get("smoke_test"):
        raise ValueError("Complete, non-pilot corrected geometry extraction required")
    primary=a.root/"outputs/thesis_audit/primary"
    m=read_table(primary/"model_ready.csv")
    rel=canonicalize_relative_archive(read_table(a.root/"outputs/features/pitch_features_with_relative_mechanical_profiles.csv"))
    raw=read_table(a.root/"outputs/features/pitch_features_master.csv")
    corrected=read_table(a.corrected/"corrected_features.csv")
    audit=read_table(a.corrected/"native_reproduction.csv")
    lab=read_table(primary/"cluster_assignments.csv")
    native_labels=read_table(a.matched/"matched_k_assignments.csv")
    if len(m)!=156 or m.pitcher_id.nunique()!=8 or any(set(t.index)!=set(m.index) for t in [corrected,audit,lab,native_labels]):
        raise ValueError("Cohort mismatch")
    if not set(m.index)<=set(rel.index)&set(raw.index) or not audit.native_archive_match.astype(str).str.lower().eq("true").all():
        raise ValueError("Native archive not verified")
    c=corrected.loc[m.index].copy()
    if c.measurement_qc_status.eq("exclude").any() or finite(c,FIELDS).isna().any().any() or not c.pitcher_id.eq(m.pitcher_id).all():
        raise ValueError("Unexpected corrected coverage or identity")
    if not close(finite(m,FIELDS),finite(raw.loc[m.index],FIELDS)):
        raise ValueError("Original archive mismatch")
    orig=lab.loc[m.index,"cluster"].to_numpy(int)
    if sorted(np.unique(orig))!=list(range(5)) or np.bincount(orig).tolist()!=EXPECTED_COUNTS or not np.array_equal(orig,native_labels.loc[m.index,"pooled_k5"].to_numpy(int)):
        raise ValueError("Original primary labels mismatch")
    if not np.isclose(silhouette_score_numpy(standardize_matrix(m[FIELDS])[0],orig),EXPECTED_SILHOUETTE,atol=5e-7,rtol=0):
        raise ValueError("Original primary silhouette mismatch")
    sols={}; modelresults=[]
    for geometry,cohort in [("original_normalized_xy",m),("corrected_square_pixel",c)]:
        for mode in ["pooled","within_pitcher"]:
            z=standardize_matrix(cohort[FIELDS] if mode=="pooled" else within_pitcher_zscore(cohort,FIELDS))[0]
            for k in [2,5]:
                labels=native_labels.loc[m.index,f"{mode}_k{k}"].to_numpy(int) if geometry=="original_normalized_xy" else kmeans_numpy(z,k,13,n_init=100,max_iter=500)[0]
                if len(np.unique(labels))!=k:
                    raise ValueError("Empty cluster")
                sols[geometry,mode,k]=labels
                modelresults.append(dict(geometry=geometry,reference=mode,k=k,n=len(m),
                    silhouette=silhouette_score_numpy(z,labels),cluster_sizes=";".join(map(str,np.bincount(labels)))))
    compare=[]
    for geometry in ["original_normalized_xy","corrected_square_pixel"]:
        for pk,wk in [(2,2),(5,5),(5,2)]:
            compare.append(dict(geometry=geometry,pooled_k=pk,within_k=wk,
                ari=adjusted_rand_index(sols[geometry,"pooled",pk],sols[geometry,"within_pitcher",wk])))
    if len(rel.loc[eligible_mask(rel)])!=156 or not eligible_mask(rel.loc[m.index]).all():
        raise ValueError("Original reference eligibility mismatch")
    score_rows=[]
    for mode,suffix in MODES.items():
        groups=[("all",c)] if mode=="pooled" else c.groupby("pitcher_id")
        for pid,g in groups:
            s,b=project_score(g,score_reference(g,2 if mode=="pooled" else 5))
            old=rel.loc[g.index]
            score_rows.append(pd.DataFrame({KEY:g.index,"pitcher_id":g.pitcher_id.to_numpy(),"reference":mode,
                "original_score":old[f"relative_mechanical_score_{suffix}"].to_numpy(float),
                "corrected_score":s.to_numpy(float),
                "original_band":old[f"relative_mechanical_band_{suffix}"].to_numpy(),
                "corrected_band":b.to_numpy()}))
    sp=pd.concat(score_rows,ignore_index=True)
    sp["abs_change"]=(sp.corrected_score-sp.original_score).abs()
    sp["band_agreement"]=sp.corrected_band.eq(sp.original_band)
    summary=sp.groupby("reference").agg(n=(KEY,"size"),mae=("abs_change","mean"),band_agreement=("band_agreement","mean")).reset_index()
    events=[]
    for label,path,n in [("original_holdout",a.root/"metadata/manual_event_annotations_holdout.csv",25),("unseen",a.validation/"unseen_manual.csv",30)]:
        ann=table(path).set_index(KEY)
        if len(ann)!=n or not set(ann.index)<=set(m.index):
            raise ValueError("Manual annotation cohort mismatch")
        unobservable=ann.get("notes",pd.Series("",index=ann.index)).eq("unobservable")
        for geometry,d in [("original_normalized_xy",raw),("corrected_square_pixel",c)]:
            sub=d.loc[ann.index]
            fps=pd.to_numeric(sub.fps,errors="coerce")
            e1=(pd.to_numeric(sub[AUTO[0]],errors="coerce")-pd.to_numeric(ann[MAN[0]],errors="coerce")).where(~unobservable)
            e2=(pd.to_numeric(sub[AUTO[1]],errors="coerce")-pd.to_numeric(ann[MAN[1]],errors="coerce")).where(~unobservable)
            for event,e in [("ffc",e1),("release",e2),("duration",e2-e1)]:
                events.append(dict(dataset=label,geometry=geometry,n_expected=n,**metric_summary(e,e.abs(),e.abs()*1000/fps,event)))
    ev=pd.DataFrame(events)
    prior=pd.read_csv(a.validation/"event_summary.csv")
    old=ev.loc[ev.geometry=="original_normalized_xy"].merge(prior.loc[prior.pitcher_id=="all"],on=["dataset","event"],suffixes=("_new","_arch"),validate="one_to_one")
    if len(old)!=6 or not all(np.allclose(old[k+"_new"],old[k+"_arch"],atol=1e-9,rtol=1e-9,equal_nan=True) for k in ["n","mean_absolute_error_ms","within_2_frames_fraction"]):
        raise ValueError("Original event summary mismatch")
    qc=pd.crosstab(rel.loc[m.index,"measurement_qc_status"],c.measurement_qc_status,rownames=["original_qc"],colnames=["corrected_qc"])
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(modelresults).to_csv(a.out/"geometry_reference_solutions.csv",index=False)
    pd.DataFrame(compare).to_csv(a.out/"geometry_reference_agreement.csv",index=False)
    sp.to_csv(a.out/"geometry_score_pairs.csv",index=False)
    summary.to_csv(a.out/"geometry_score_summary.csv",index=False)
    ev.to_csv(a.out/"geometry_event_summary.csv",index=False)
    qc.to_csv(a.out/"geometry_qc_transitions.csv")
    print(pd.DataFrame(modelresults).round(5).to_string(index=False))
    print(pd.DataFrame(compare).round(5).to_string(index=False))
    print(summary.round(5).to_string(index=False))
    print(ev[["dataset","geometry","event","n","mean_absolute_error_ms","within_2_frames_fraction"]].round(3).to_string(index=False))
    print(qc)
    print("Secondary coordinate-corrected characterization; not a replacement of the accepted original model.")
if __name__=="__main__":
    main()
