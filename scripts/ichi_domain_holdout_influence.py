"""ICHI sensitivity of domain-holdout partial R2 to excluding one participant.
Each deletion re-standardizes and refits k=5 on the remaining participants.
Descriptive influence analysis, not independent out-of-sample validation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from participant_validation import FIELDS, kmeans_numpy, num, table

DOMAINS={
    "throwing_arm":[c for c in FIELDS if c.startswith(("elbow_","wrist_","upper_arm_","forearm_","max_elbow_"))],
    "trunk":[c for c in FIELDS if c.startswith(("trunk_","max_trunk_"))],
    "pelvis_trunk":[c for c in FIELDS if c.startswith(("hip_shoulder_","max_sep_"))],
}
OUTCOMES={
    "throwing_arm":["elbow_ang_vel_max_ffc_to_release","wrist_speed_max_ffc_to_release"],
    "trunk":["trunk_tilt_vel_max_ffc_to_release","trunk_tilt_deg_at_release"],
    "pelvis_trunk":["hip_shoulder_sep_vel_max_ffc_to_release"],
}

def evaluate(d,omitted):
    d=d.reset_index(drop=True)
    x=num(d,FIELDS)
    if x.isna().any().any():
        raise ValueError("Incomplete original feature matrix")
    rows=[]
    for name,excluded in DOMAINS.items():
        keep=[c for c in FIELDS if c not in excluded]
        z=x[keep]; sd=z.std(ddof=0)
        z=((z-z.mean())/sd.replace(0,1)).to_numpy()
        labels=kmeans_numpy(z,5,13,n_init=100,max_iter=500)[0]
        for outcome in OUTCOMES[name]:
            assert outcome in excluded
            vals=x[outcome]; groups=d.pitcher_id
            centered=vals-vals.groupby(groups).transform("mean")
            within_sd=vals.groupby(groups).transform(lambda s:s.std(ddof=0))
            normalized=(centered/within_sd.replace(0,np.nan)).to_numpy()
            good=np.isfinite(normalized)
            y=normalized[good]
            if len(y)==0:
                raise ValueError("No within-pitcher variability")
            P=pd.get_dummies(groups[good],dtype=float).to_numpy()
            L=pd.get_dummies(labels[good],dtype=float).to_numpy()
            s0=np.sum((y-P@np.linalg.lstsq(P,y,rcond=None)[0])**2)
            A=np.column_stack([P,L])
            s1=np.sum((y-A@np.linalg.lstsq(A,y,rcond=None)[0])**2)
            rows.append(dict(omitted_pitcher=omitted,domain=name,outcome=outcome,n=len(y),
                n_pitchers=groups[good].nunique(),n_features=len(keep),k=5,n_clusters=len(set(labels)),
                n_pitchers_multiple_clusters=sum(len(set(labels[groups==p]))>1 for p in groups.unique()),
                partial_r2=max(0,1-s1/s0) if s0>0 else np.nan,
                incremental_rank=np.linalg.matrix_rank(A)-np.linalg.matrix_rank(P)))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--validation",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_domain_holdout_influence"))
    a=p.parse_args()
    d=table(a.root/"outputs/thesis_audit/primary/model_ready.csv")
    if len(d)!=156 or d.pitcher_id.nunique()!=8:
        raise ValueError("Expected approved 156-pitch matrix")
    full=pd.DataFrame(evaluate(d,"none"))
    prior=pd.read_csv(a.validation/"domain_holdout_summary.csv")
    check=full.merge(prior,on=["domain","outcome"],suffixes=("_new","_arch"),validate="one_to_one")
    fields=["n","n_pitchers","n_features","k","n_clusters","n_pitchers_multiple_clusters","partial_r2","incremental_rank"]
    if len(check)!=5 or not all(np.allclose(check[k+"_new"],check[k+"_arch"],atol=1e-10,rtol=1e-10,equal_nan=True) for k in fields):
        raise ValueError("Original domain-holdout results not reproduced")
    print("Original domain-holdout results reproduced.",flush=True)
    records=[]
    for i,pid in enumerate(sorted(d.pitcher_id.unique()),1):
        records.extend(evaluate(d.loc[d.pitcher_id!=pid],pid))
        print(f"Completed participant deletion {i}/8",flush=True)
    deletion=pd.DataFrame(records)
    summary=[]
    for (domain,outcome),g in deletion.groupby(["domain","outcome"],sort=False):
        b=full.loc[(full.domain==domain)&(full.outcome==outcome),"partial_r2"].iloc[0]
        v=g.partial_r2
        summary.append(dict(domain=domain,outcome=outcome,full_partial_r2=b,n_deletions=len(g),
            min_partial_r2=v.min(),median_partial_r2=v.median(),max_partial_r2=v.max(),
            min_pitcher_omitted=g.loc[v.idxmin(),"omitted_pitcher"],
            max_pitcher_omitted=g.loc[v.idxmax(),"omitted_pitcher"],
            max_abs_change=(v-b).abs().max()))
    summary=pd.DataFrame(summary)
    a.out.mkdir(parents=True,exist_ok=True)
    pd.concat([full,deletion],ignore_index=True).to_csv(a.out/"domain_holdout_influence.csv",index=False)
    summary.to_csv(a.out/"domain_holdout_influence_summary.csv",index=False)
    pd.DataFrame([{"domain":name,"withheld_feature":f} for name,fs in DOMAINS.items() for f in fs]).to_csv(a.out/"domain_holdout_excluded_features.csv",index=False)
    for name,fs in DOMAINS.items():
        print(f"{name}: withheld {len(fs)} features: "+", ".join(fs))
    print(summary.round(4).to_string(index=False))
    print("Deletion ranges describe influence, not confidence intervals or predictive validity.")
if __name__=="__main__":
    main()
