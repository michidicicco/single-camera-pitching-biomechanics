"""ICHI diagnostic of manual event-boundary cluster reassignment.
Frozen original scaler/centroids; audit all 32 features without selecting
a new model or using the results to tune the detector. Private local outputs.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ichi_video_rate_validation import (
    KEY,FIELDS,EXPECTED_COUNTS,EXPECTED_SILHOUETTE,read_table,finite,close,
    standardize_matrix,pairwise_sq_dists,silhouette_score_numpy)
from participant_validation import table, MAN, AUTO

MAXLIKE=["stride_length_norm_max_ffc_to_release",
    "elbow_angle_deg_range_ffc_to_release","elbow_ang_vel_max_ffc_to_release",
    "wrist_speed_max_ffc_to_release","trunk_tilt_deg_range_ffc_to_release",
    "trunk_tilt_vel_max_ffc_to_release","hip_shoulder_sep_deg_max_ffc_to_release",
    "hip_shoulder_sep_vel_max_ffc_to_release"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--validation",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--manual-clusters",type=Path,default=Path("outputs/ichi_manual_clusters"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_manual_cluster_diagnostic"))
    a=p.parse_args()
    primary=a.root/"outputs/thesis_audit/primary"
    m=read_table(primary/"model_ready.csv")
    labs=read_table(primary/"cluster_assignments.csv")
    if len(m)!=156 or m.pitcher_id.nunique()!=8 or set(m.index)!=set(labs.index):
        raise ValueError("Original cohort mismatch")
    labels=labs.loc[m.index,"cluster"].astype(int).to_numpy()
    x=finite(m,FIELDS)
    if x.isna().any().any() or sorted(np.unique(labels))!=list(range(5)) or np.bincount(labels).tolist()!=EXPECTED_COUNTS:
        raise ValueError("Original matrix/cluster count mismatch")
    z,mu,sd=standardize_matrix(x)
    centers=np.vstack([z[labels==j].mean(0) for j in range(5)])
    if not np.array_equal(pairwise_sq_dists(z,centers).argmin(1),labels) or not np.isclose(silhouette_score_numpy(z,labels),EXPECTED_SILHOUETTE,atol=5e-7,rtol=0):
        raise ValueError("Original frozen model did not reproduce")
    pairs=pd.read_csv(a.validation/"manual_feature_pairs.csv",dtype={KEY:str,"pitcher_id":str})
    prev=read_table(a.manual_clusters/"manual_cluster_pairs.csv")
    ids=pairs[[KEY,"set","pitcher_id"]].drop_duplicates().set_index(KEY)
    if len(ids)!=55 or ids.index.has_duplicates or set(ids.index)!=set(prev.index):
        raise ValueError("Manual cohort mismatch")
    if ids["set"].value_counts().to_dict()!={"unseen":30,"original_holdout":25} or not ids.pitcher_id.eq(m.loc[ids.index,"pitcher_id"]).all():
        raise ValueError("Expected original annotation cohorts")
    pairs=pairs[pairs.feature.isin(FIELDS)]
    if len(pairs)!=55*len(FIELDS) or pairs.duplicated([KEY,"feature"]).any():
        raise ValueError("Manual pairs coverage mismatch")
    au=pairs.pivot(index=KEY,columns="feature",values="automated").loc[ids.index,FIELDS]
    ma=pairs.pivot(index=KEY,columns="feature",values="manual").loc[ids.index,FIELDS]
    if not close(au,x.loc[ids.index]) or not np.isfinite(ma.to_numpy(float)).all():
        raise ValueError("Archived automatic or manual features mismatch/incomplete")
    za=(au.to_numpy(float)-mu)/sd
    zm=(ma.to_numpy(float)-mu)/sd
    da=pairwise_sq_dists(za,centers); dm=pairwise_sq_dists(zm,centers)
    ca,cm=da.argmin(1),dm.argmin(1)
    if not np.array_equal(ca,prev.loc[ids.index,"cluster_auto"].to_numpy(int)) or not np.array_equal(cm,prev.loc[ids.index,"cluster_manual"].to_numpy(int)):
        raise ValueError("Previous manual-cluster results not reproduced")
    print("Frozen original model and all 55 manual cluster assignments reproduced.",flush=True)
    raw=read_table(a.root/"outputs/features/pitch_features_master.csv")
    annotations=pd.concat([table(a.root/"metadata/manual_event_annotations_holdout.csv"),
                           table(a.validation/"unseen_manual.csv")]).set_index(KEY)
    if annotations.index.has_duplicates or set(annotations.index)!=set(ids.index):
        raise ValueError("Annotation IDs mismatch")
    annotations=annotations.loc[ids.index]
    old=raw.loc[ids.index,AUTO].to_numpy(int)
    new=annotations[MAN].to_numpy(int)
    fps=raw.loc[ids.index,"fps"].to_numpy(float)
    nframe=raw.loc[ids.index,"n_frames"].to_numpy(int)
    if not ((new[:,0]>=0)&(new[:,0]<new[:,1])&(new[:,1]<nframe)).all():
        raise ValueError("Invalid manual event indices")
    same=(old==new).all(1)
    same_failed=same & ~np.isclose(au,ma,atol=1e-6,rtol=1e-6).all(1)
    contains=(new[:,0]<=old[:,0])&(new[:,1]>=old[:,1])
    contained=(new[:,0]>=old[:,0])&(new[:,1]<=old[:,1])
    violations=[]
    for i,uid in enumerate(ids.index):
        for f in MAXLIKE:
            av,mv=float(au.loc[uid,f]),float(ma.loc[uid,f])
            if np.isclose(av,mv,atol=1e-6,rtol=1e-6):
                continue
            if (contains[i] and mv<av) or (contained[i] and mv>av):
                violations.append({"unique_pitch_id":uid,"feature":f,"automatic":av,"manual":mv})
    dur_residual=(ma["ffc_to_release_ms"].to_numpy()-au["ffc_to_release_ms"].to_numpy())-(
        (new[:,1]-new[:,0])-(old[:,1]-old[:,0]))*1000/fps
    changed=ca!=cm
    ids["cluster_auto"]=ca; ids["cluster_manual"]=cm; ids["changed"]=changed
    ids["ffc_change_frames"]=new[:,0]-old[:,0]
    ids["release_change_frames"]=new[:,1]-old[:,1]
    ids["duration_consistency_residual_ms"]=dur_residual
    aa=np.sort(da,axis=1); mm=np.sort(dm,axis=1)
    ids["auto_nearest_squared_distance"]=aa[:,0]
    ids["manual_nearest_squared_distance"]=mm[:,0]
    ids["auto_squared_margin"]=aa[:,1]-aa[:,0]
    ids["manual_squared_margin"]=mm[:,1]-mm[:,0]
    ids["standardized_feature_shift_l2"]=np.linalg.norm(zm-za,axis=1)
    # Exact additive distance-advantage change for the actual old/new centroids.
    gain=((zm-centers[ca])**2-(zm-centers[cm])**2)-((za-centers[ca])**2-(za-centers[cm])**2)
    if not np.allclose(gain.sum(1),(dm[np.arange(len(ids)),ca]-dm[np.arange(len(ids)),cm])-(da[np.arange(len(ids)),ca]-da[np.arange(len(ids)),cm])):
        raise RuntimeError("Distance contribution calculation failed")
    rows=[]
    for group,mask in [("all",np.ones(len(ids),bool)),("original_holdout",ids["set"].eq("original_holdout").to_numpy()),("unseen",ids["set"].eq("unseen").to_numpy())]:
        for status,which in [("all",mask),("reassigned",mask&changed),("unchanged",mask&~changed)]:
            if not which.any(): continue
            for j,f in enumerate(FIELDS):
                h=zm.copy()
                h[:,j]=za[:,j]
                restored=pairwise_sq_dists(h,centers).argmin(1)==ca
                rows.append(dict(dataset=group,status=status,feature=f,n=int(which.sum()),
                    median_abs_z_change=np.median(abs(zm[which,j]-za[which,j])),
                    mean_signed_z_change=np.mean(zm[which,j]-za[which,j]),
                    mean_advantage_shift=gain[which,j].mean(),
                    n_original_label_restored=int((restored&which&changed).sum()),
                    n_reassigned=int((which&changed).sum())))
    summary=pd.DataFrame(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    ids.reset_index().to_csv(a.out/"boundary_diagnostic_pairs.csv",index=False)
    summary.to_csv(a.out/"feature_distance_diagnostic.csv",index=False)
    pd.DataFrame(violations,columns=[KEY,"feature","automatic","manual"]).to_csv(a.out/"nested_window_violations.csv",index=False)
    print("Identical event windows:",int(same.sum()),"; feature reproduction failures:",int(same_failed.sum()))
    print("Nested windows:",int((contains|contained).sum()),"; monotonic peak/range violations:",len(violations))
    print("Maximum absolute duration consistency residual (ms):",round(float(abs(dur_residual).max()),6))
    print(ids.groupby(["set","changed"])[["auto_squared_margin","manual_squared_margin","standardized_feature_shift_l2"]].median().round(3).to_string())
    print("Unseen reassigned pitches: largest positive contributions toward new cluster")
    print(summary.loc[(summary.dataset=="unseen")&(summary.status=="reassigned")].sort_values("mean_advantage_shift",ascending=False).head(10).round(4).to_string(index=False))
    if same_failed.any() or violations or abs(dur_residual).max()>2.1:
        raise RuntimeError("Boundary integrity audit needs review; do not interpret attribution until investigated.")
    print("Single-feature restoration is descriptive, not a recommendation to remove features.")
if __name__=="__main__":
    main()
