"""ICHI matched-k comparison of pooled and within-pitcher normalization."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ichi_video_rate_validation import (KEY,FIELDS,EXPECTED_COUNTS,EXPECTED_SILHOUETTE,
    read_table,finite,standardize_matrix,pairwise_sq_dists,silhouette_score_numpy,
    adjusted_rand_index)
from analysis_utils import within_pitcher_zscore,kmeans_numpy

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_matched_k"))
    a=p.parse_args()
    primary=a.root/"outputs/thesis_audit/primary"
    m=read_table(primary/"model_ready.csv")
    lab=read_table(primary/"cluster_assignments.csv")
    if len(m)!=156 or m.pitcher_id.nunique()!=8 or set(m.index)!=set(lab.index):
        raise ValueError("Original cohort mismatch")
    x=finite(m,FIELDS)
    orig=lab.loc[m.index,"cluster"].astype(int).to_numpy()
    if x.isna().any().any() or sorted(np.unique(orig))!=list(range(5)) or np.bincount(orig).tolist()!=EXPECTED_COUNTS:
        raise ValueError("Original matrix or cluster size mismatch")
    zp,_,_=standardize_matrix(x)
    centers=np.vstack([zp[orig==j].mean(0) for j in range(5)])
    if not np.array_equal(pairwise_sq_dists(zp,centers).argmin(1),orig) or not np.isclose(silhouette_score_numpy(zp,orig),EXPECTED_SILHOUETTE,atol=5e-7,rtol=0):
        raise ValueError("Original pooled cluster reproduction failed")
    within=within_pitcher_zscore(m,FIELDS)
    if within.isna().any().any():
        raise ValueError("Incomplete within-pitcher matrix")
    zw,_,_=standardize_matrix(within)
    sols={}
    summaries=[]
    for mode,z in [("pooled",zp),("within_pitcher",zw)]:
        for k in [2,5]:
            # Retain the archived original pooled solution at k=5.
            labels=orig if mode=="pooled" and k==5 else kmeans_numpy(z,k,13,n_init=100,max_iter=500)[0]
            if len(np.unique(labels))!=k:
                raise ValueError("Unexpected empty cluster")
            sols[mode,k]=labels
            summaries.append(dict(reference=mode,k=k,n_pitches=len(m),n_pitchers=m.pitcher_id.nunique(),
                silhouette=silhouette_score_numpy(z,labels),cluster_sizes=";".join(map(str,np.bincount(labels))),
                ari_vs_original_pooled=adjusted_rand_index(orig,labels)))
    result=pd.DataFrame(summaries)
    comparison=pd.DataFrame([dict(pooled_k=p,within_k=w,n=len(m),
        ari=adjusted_rand_index(sols["pooled",p],sols["within_pitcher",w]))
        for p,w in [(2,2),(5,5),(5,2)]])
    a.out.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.out/"matched_k_solutions.csv",index=False)
    comparison.to_csv(a.out/"matched_k_agreement.csv",index=False)
    assignments=m[[KEY,"pitcher_id"]].copy()
    for (mode,k),labels in sols.items():
        assignments[f"{mode}_k{k}"]=labels
    assignments.to_csv(a.out/"matched_k_assignments.csv",index=False)
    print("Original pooled k=5 reproduced; same 156 pitches and 32 features for all comparisons.")
    print(result.round(6).to_string(index=False))
    print(comparison.round(6).to_string(index=False))
    print("Silhouettes are calculated in each representation's own standardized geometry.")
if __name__=="__main__":
    main()
