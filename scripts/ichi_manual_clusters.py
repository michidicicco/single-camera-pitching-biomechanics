"""ICHI manual-boundary cluster agreement using frozen original k=5 centroids.
No model refitting, pose estimation, annotation changes or new QC gating.
Conditional on original eligible pitches and complete manual feature vectors.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ichi_video_rate_validation import (KEY,FIELDS,EXPECTED_COUNTS,EXPECTED_SILHOUETTE,
    read_table,finite,close,standardize_matrix,pairwise_sq_dists,
    silhouette_score_numpy,adjusted_rand_index)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--validation",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_manual_clusters"))
    a=p.parse_args()
    primary=a.root/"outputs/thesis_audit/primary"
    m=read_table(primary/"model_ready.csv")
    lab=read_table(primary/"cluster_assignments.csv")
    if len(m)!=156 or m.pitcher_id.nunique()!=8 or set(m.index)!=set(lab.index):
        raise ValueError("Original cohort mismatch")
    labels=lab.loc[m.index,"cluster"].astype(int).to_numpy()
    x=finite(m,FIELDS)
    if x.isna().any().any() or sorted(np.unique(labels))!=list(range(5)) or np.bincount(labels).tolist()!=EXPECTED_COUNTS:
        raise ValueError("Original model or cluster size mismatch")
    z,mu,sd=standardize_matrix(x)
    centers=np.vstack([z[labels==j].mean(0) for j in range(5)])
    if not np.array_equal(pairwise_sq_dists(z,centers).argmin(1),labels) or not np.isclose(silhouette_score_numpy(z,labels),EXPECTED_SILHOUETTE,atol=5e-7,rtol=0):
        raise ValueError("Frozen original cluster reproduction failed")
    label_by_id=pd.Series(labels,index=m.index)
    pairs=pd.read_csv(a.validation/"manual_feature_pairs.csv",dtype={KEY:str,"pitcher_id":str})
    audit=read_table(a.validation/"archive_reproduction.csv")
    if not audit.archived_auto_reproduced.astype(str).str.lower().eq("true").all():
        raise ValueError("Original automatic feature archive was not reproduced")
    ids=pairs[[KEY,"set","pitcher_id"]].drop_duplicates().set_index(KEY)
    if ids.index.has_duplicates or len(ids)!=55 or set(ids.index)!=set(audit.index) or not set(ids.index)<=set(m.index) or ids["set"].value_counts().to_dict()!={"unseen":30,"original_holdout":25}:
        raise ValueError("Expected 55 eligible, uniquely annotated pitches in the original model")
    if not ids.pitcher_id.eq(m.loc[ids.index,"pitcher_id"]).all():
        raise ValueError("Pitcher IDs mismatch")
    pairs=pairs[pairs.feature.isin(FIELDS)]
    if len(pairs)!=55*len(FIELDS) or pairs.duplicated([KEY,"feature"]).any():
        raise ValueError("Manual feature pair coverage mismatch")
    auto=pairs.pivot(index=KEY,columns="feature",values="automated").loc[ids.index,FIELDS]
    manual=pairs.pivot(index=KEY,columns="feature",values="manual").loc[ids.index,FIELDS]
    if not close(auto,x.loc[ids.index]):
        raise ValueError("Automatic feature pairs do not reproduce archived model matrix")
    ids["cluster_auto"]=label_by_id.loc[ids.index]
    ids["cluster_manual"]=np.nan
    valid=np.isfinite(manual.to_numpy(float)).all(axis=1)
    ids.loc[valid,"cluster_manual"]=pairwise_sq_dists((manual.loc[valid].to_numpy(float)-mu)/sd,centers).argmin(1)
    rows=[]
    strata=[("all","all",ids)]
    strata.extend((label,"all",g) for label,g in ids.groupby("set"))
    strata.extend((label,pid,g) for (label,pid),g in ids.groupby(["set","pitcher_id"]))
    for label,pid,g in strata:
        h=g.dropna(subset=["cluster_manual"])
        n=len(h)
        rows.append(dict(dataset=label,pitcher_id=pid,n_expected=len(g),n_paired=n,
            cluster_agreement=(h.cluster_auto==h.cluster_manual).mean() if n else np.nan,
            cluster_ari=adjusted_rand_index(h.cluster_auto,h.cluster_manual) if n>=2 else np.nan))
    summary=pd.DataFrame(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    summary.to_csv(a.out/"manual_cluster_summary.csv",index=False)
    ids.reset_index().to_csv(a.out/"manual_cluster_pairs.csv",index=False)
    print("Frozen original k=5 model and automatic features reproduced.")
    print(summary.round(4).to_string(index=False))
    for label,g in ids.groupby("set"):
        print(label)
        print(pd.crosstab(g.cluster_auto,g.cluster_manual))
    print("Conditional comparison: original eligible pitches, finite manual features; no re-QC or refit.")
if __name__=="__main__":
    main()
