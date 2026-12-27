"""ICHI reference size sensitivity; nested training subsets, fixed holdouts.
The full-session comparator includes evaluation pitches: internal consistency only.
Pooled-size-matched is a small random multi-participant reference, not a
representative population reference; equal total n, not equal scope.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from participant_validation import SEED, KEY, WEIGHTS, fit_reference, score, num
from ichi_video_rate_validation import read_table,canonicalize_relative_archive,eligible_mask

def metrics(test,ref,full):
    if ref is None or full is None:
        return len(test),0,np.nan,np.nan
    def predict(r):
        vals=[score(row,r) for _,row in test[WEIGHTS.index].iterrows()]
        return np.array([v for v,b in vals],dtype=float),np.array([b for v,b in vals])
    x,b=predict(ref); y,c=predict(full)
    ok=np.isfinite(x)&np.isfinite(y)
    return len(x),int(ok.sum()), float(abs(x[ok]-y[ok]).mean()) if ok.any() else np.nan, float((b[ok]==c[ok]).mean()) if ok.any() else np.nan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--validation",type=Path,default=Path("outputs/participant_validation"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_reference_size"))
    a=p.parse_args()
    f=canonicalize_relative_archive(read_table(a.root/"outputs/features/pitch_features_with_relative_mechanical_profiles.csv")).reset_index(drop=True)
    cols=list(WEIGHTS.index)
    f=f.loc[eligible_mask(f)].copy()
    f[cols]=num(f,cols)
    f=f.dropna(subset=cols).sort_values(KEY)
    groups=list(f.groupby("pitcher_id",sort=True))
    if len(f)!=156 or len(groups)!=8:
        raise ValueError("Expected original complete 156-pitch reference")
    cap=min(int(np.floor(.7*len(g))) for _,g in groups)
    if cap<5:
        raise ValueError("Not enough common reference observations")
    sizes=list(range(5,cap+1))
    full=fit_reference(f[cols])
    own={pid:fit_reference(g[cols]) for pid,g in groups}
    rows=[]
    for rep in range(100):
        rng=np.random.default_rng(SEED+rep)
        # Exactly the archived baseline experiment's 70/30 permutation.
        tr={}; te={}
        for pid,g in groups:
            idx=rng.permutation(len(g)); n=int(np.floor(.7*len(g)))
            tr[pid]=g.iloc[idx[:n]]
            te[pid]=g.iloc[idx[n:]]
        all_train=pd.concat(list(tr.values()))
        # Verify the original 70% result before interpreting new sizes.
        settings=[("70_percent",tr,all_train,None)]
        pool_order=np.random.default_rng(SEED+100000+rep).permutation(len(all_train))
        for n in sizes:
            nested={pid:g.iloc[:n] for pid,g in tr.items()}
            settings.append((str(n),nested,pd.concat(list(nested.values())),all_train.iloc[pool_order[:n]]))
        for size,individual,pool,small_pool in settings:
            pr=fit_reference(pool[cols])
            sr=fit_reference(small_pool[cols]) if small_pool is not None else None
            for pid,g in individual.items():
                modes=[("individual",fit_reference(g[cols]),own[pid],len(g)),
                       ("pooled",pr,full,len(pool))]
                if small_pool is not None:
                    modes.append(("pooled_equal_total_n",sr,full,len(small_pool)))
                for mode,ref,base,n_train in modes:
                    n_test,n_valid,mae,agree=metrics(te[pid],ref,base)
                    rows.append(dict(replicate=rep,baseline_size=size,reference=mode,pitcher_id=pid,
                        n_train=n_train,n_test=n_test,n_valid=n_valid,mae=mae,agreement=agree))
    per=pd.DataFrame(rows)
    rep=per.groupby(["replicate","baseline_size","reference"],sort=False).agg(
        n_test=("n_test","sum"),n_valid=("n_valid","sum"),
        min_reference_n=("n_train","min"),max_reference_n=("n_train","max"),
        pitcher_mean_mae=("mae","mean"),pitcher_mean_band_agreement=("agreement","mean")).reset_index()
    archive=pd.read_csv(a.validation/"baseline_replicates.csv")
    check=rep.loc[rep.baseline_size=="70_percent"].merge(archive,on=["replicate","reference"],suffixes=("_new","_arch"),validate="one_to_one")
    if len(check)!=200 or not all(np.allclose(check[k+"_new"],check[k+"_arch"],atol=1e-10,rtol=1e-10,equal_nan=True) for k in ["pitcher_mean_mae","pitcher_mean_band_agreement"]):
        raise ValueError("Original 70% baseline result not reproduced")
    summary=[]
    for (size,ref),g in rep.groupby(["baseline_size","reference"],sort=False):
        row=dict(baseline_size=size,reference=ref,replicates=len(g),
                 min_reference_n=g.min_reference_n.min(),max_reference_n=g.max_reference_n.max(),
                 min_n_valid=g.n_valid.min(),max_n_test=g.n_test.max())
        for name,col in [("mae","pitcher_mean_mae"),("agreement","pitcher_mean_band_agreement")]:
            for label,q in [("min",0),("p025",.025),("median",.5),("p975",.975),("max",1)]:
                row[name+"_"+label]=g[col].quantile(q)
        summary.append(row)
    summary=pd.DataFrame(summary)
    a.out.mkdir(parents=True,exist_ok=True)
    per.to_csv(a.out/"reference_size_per_pitcher.csv",index=False)
    rep.to_csv(a.out/"reference_size_replicates.csv",index=False)
    summary.to_csv(a.out/"reference_size_summary.csv",index=False)
    print("All 100 original 70% split results reproduced for both references.")
    print("Common nested baseline sizes:",sizes)
    print(summary[["baseline_size","reference","min_reference_n","max_reference_n",
        "min_n_valid","max_n_test","mae_median","agreement_p025","agreement_median","agreement_p975"]].round(4).to_string(index=False))
    print("Empirical split percentiles, not independent-participant confidence intervals.")
if __name__=="__main__":
    main()
