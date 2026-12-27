"""ICHI common-rate reference-population characterization, secondary analysis.
Uses 106 native ~30 fps clips and 50 raw-video re-inferred ~30 fps clips.
No additional perturbation sweep or ICMI outputs; primary model stays frozen.
Refitted references answer a different question from frozen-reference sensitivity.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ichi_video_rate_validation import (KEY,FIELDS,WEIGHTS,MODES,read_table,finite,
    close,sha256,canonicalize_relative_archive,eligible_mask,score_reference,project_score,
    standardize_matrix,silhouette_score_numpy,adjusted_rand_index,EXPECTED_COUNTS,EXPECTED_SILHOUETTE)
from analysis_utils import kmeans_numpy,within_pitcher_zscore

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--rate-output",type=Path,default=Path("outputs/ichi_video_rate_validation"))
    p.add_argument("--matched-output",type=Path,default=Path("outputs/ichi_matched_k"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_common_rate_reference"))
    a=p.parse_args()
    primary=a.root/"outputs/thesis_audit/primary"
    relative=a.root/"outputs/features/pitch_features_with_relative_mechanical_profiles.csv"
    rawpath=a.root/"outputs/features/pitch_features_master.csv"
    manifest=json.loads((a.rate_output/"manifest.json").read_text())
    if manifest.get("status")!="complete" or manifest.get("n_completed")!=50 or manifest.get("smoke_test"):
        raise ValueError("Completed full 50-pitch raw-video rate experiment required")
    for key,path in [("features",rawpath),("relative",relative),("model_ready",primary/"model_ready.csv"),("assignments",primary/"cluster_assignments.csv")]:
        if manifest["inputs"][key]!=sha256(path):
            raise ValueError(f"Archive changed since rate validation: {key}")
    m=read_table(primary/"model_ready.csv")
    lab=read_table(primary/"cluster_assignments.csv")
    rel=canonicalize_relative_archive(read_table(relative))
    raw=read_table(rawpath)
    r=read_table(a.rate_output/"paired_results.csv")
    audit=read_table(a.rate_output/"native_reproduction.csv")
    if len(m)!=156 or m.pitcher_id.nunique()!=8 or set(m.index)!=set(lab.index):
        raise ValueError("Accepted primary matrix mismatch")
    if not set(m.index)<=set(raw.index)&set(rel.index):
        raise ValueError("Original archive IDs missing")
    rates=pd.to_numeric(raw.loc[m.index,"fps"],errors="coerce")
    high=np.isclose(rates,60,atol=.15,rtol=0)
    low=np.isclose(rates,30,atol=.15,rtol=0)
    target=m.index[high]
    if high.sum()!=50 or low.sum()!=106 or set(target)!=set(r.index) or set(audit.index)!=set(target):
        raise ValueError("Rate cohort mismatch")
    if not audit.native_archive_match.astype(str).str.lower().eq("true").all() or r.qc_30.eq("exclude").any():
        raise ValueError("Native reproduction or downsample coverage failure")
    if not audit.reduced_fps.between(29.925,30.075).all():
        raise ValueError("Unexpected reduced acquisition rate")
    numeric=finite(m,FIELDS)
    if numeric.isna().any().any() or not close(numeric,finite(raw.loc[m.index],FIELDS)):
        raise ValueError("Primary archive features mismatch")
    orig=lab.loc[m.index,"cluster"].astype(int).to_numpy()
    if sorted(np.unique(orig))!=list(range(5)) or np.bincount(orig).tolist()!=EXPECTED_COUNTS or not np.isclose(silhouette_score_numpy(standardize_matrix(numeric)[0],orig),EXPECTED_SILHOUETTE,atol=5e-7,rtol=0):
        raise ValueError("Original model mismatch")
    if not close(r.loc[target,[f"{f}_60" for f in FIELDS]],numeric.loc[target]):
        raise ValueError("Native rate features do not match original model")
    common=m.copy()
    reduced=r.loc[target,[f"{f}_30" for f in FIELDS]].copy()
    reduced.columns=FIELDS
    if not np.isfinite(reduced.to_numpy(float)).all():
        raise ValueError("Incomplete reduced-rate model features")
    common.loc[target,FIELDS]=reduced.to_numpy(float)
    native_labels=read_table(a.matched_output/"matched_k_assignments.csv")
    if set(native_labels.index)!=set(m.index) or not np.array_equal(native_labels.loc[m.index,"pooled_k5"].to_numpy(int),orig):
        raise ValueError("Matched k archive mismatch")
    results=[]; sol={}
    for label,cohort in [("native_mixed_rate",m),("common_30fps",common)]:
        for mode in ["pooled","within_pitcher"]:
            base=cohort[FIELDS] if mode=="pooled" else within_pitcher_zscore(cohort,FIELDS)
            z=standardize_matrix(base)[0]
            for k in [2,5]:
                key=f"{mode}_k{k}"
                if label=="native_mixed_rate":
                    labels=native_labels.loc[m.index,key].to_numpy(int)
                else:
                    labels=kmeans_numpy(z,k,13,n_init=100,max_iter=500)[0]
                if len(set(labels))!=k:
                    raise ValueError("Empty cluster")
                sol[label,mode,k]=labels
                results.append(dict(cohort=label,reference=mode,k=k,n=len(cohort),
                    silhouette=silhouette_score_numpy(z,labels),cluster_sizes=";".join(map(str,np.bincount(labels)))))
    comparisons=[]
    for cohort in ["native_mixed_rate","common_30fps"]:
        for pk,wk in [(2,2),(5,5),(5,2)]:
            comparisons.append(dict(cohort=cohort,pooled_k=pk,within_k=wk,
                ari=adjusted_rand_index(sol[cohort,"pooled",pk],sol[cohort,"within_pitcher",wk])))
    # Recompute both reference distributions using the common-rate cohort.
    # Originals are archived scores, not newly fitted labels.
    d=rel.loc[m.index].copy()
    if len(rel.loc[eligible_mask(rel)])!=156 or not eligible_mask(d).all():
        raise ValueError("Original reference eligibility mismatch")
    for f in WEIGHTS:
        d[f]=common[f]
    stats=[]; scores=[]
    for name,suffix in MODES.items():
        new_groups=[("all",d)] if name=="pooled" else list(d.groupby("pitcher_id"))
        out=[]
        for pid,g in new_groups:
            ref=score_reference(g,2 if name=="pooled" else 5)
            v,b=project_score(g,ref)
            old=rel.loc[g.index]
            out.append(pd.DataFrame({KEY:g.index,"pitcher_id":g.pitcher_id.to_numpy(),"reference":name,
                "source_rate":np.where(g.index.isin(target),"reprocessed_60_to_30","native_30"),
                "original_score":old[f"relative_mechanical_score_{suffix}"].to_numpy(float),
                "common_score":v.to_numpy(float),"original_band":old[f"relative_mechanical_band_{suffix}"].to_numpy(),
                "common_band":b.to_numpy()}))
        p=pd.concat(out,ignore_index=True)
        scores.append(p)
        for group,g in [("all",p),*p.groupby("source_rate")]:
            change=g.common_score-g.original_score
            stats.append(dict(reference=name,source_rate=group,n=len(g),
                 mean_signed_change=change.mean(),mae=change.abs().mean(),
                 band_agreement=g.original_band.eq(g.common_band).mean()))
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(a.out/"common_rate_solutions.csv",index=False)
    pd.DataFrame(comparisons).to_csv(a.out/"common_rate_reference_agreement.csv",index=False)
    pd.DataFrame(stats).to_csv(a.out/"common_rate_score_summary.csv",index=False)
    pd.concat(scores,ignore_index=True).to_csv(a.out/"common_rate_score_pairs.csv",index=False)
    assignments=m[[KEY,"pitcher_id"]].copy()
    for (cohort,mode,k),labels in sol.items():
        assignments[f"{cohort}_{mode}_k{k}"]=labels
    assignments.to_csv(a.out/"common_rate_assignments.csv",index=False)
    print("Verified 106 native 30 fps + 50 independently re-inferred nominal 30 fps; no additional pose inference.")
    print(pd.DataFrame(results).round(5).to_string(index=False))
    print(pd.DataFrame(comparisons).round(5).to_string(index=False))
    print(pd.DataFrame(stats).round(5).to_string(index=False))
    print("Secondary refitted references; not the frozen-decision sensitivity experiment.")
if __name__=="__main__":
    main()
