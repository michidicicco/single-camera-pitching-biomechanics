"""Full-refit pitcher-block bootstrap on fixed common features."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from scipy.linalg import subspace_angles
from threadpoolctl import threadpool_limits
from prepare_analysis_data import kmeans

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,default=Path("outputs/icmi/distinct_smoothing"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/icmi/full_refit_bootstrap"))
    p.add_argument("--bootstrap",type=int,default=1000)
    p.add_argument("--k-values",type=int,nargs="+",default=[2,5])
    a=p.parse_args()
    if a.bootstrap<1 or any(k<2 for k in a.k_values): p.error("Invalid replicate count or k")
    windows=[150,200,300]; tables={}; features={}
    for w in windows:
        d=a.input_dir/f"{w}ms"/"analysis"
        t=pd.read_csv(d/"model_ready.csv",dtype={"unique_pitch_id":str,"pitcher_id":str})
        if t.unique_pitch_id.isna().any() or t.unique_pitch_id.duplicated().any(): raise ValueError("Invalid pitch IDs")
        tables[w]=t.set_index("unique_pitch_id")
        features[w]=pd.read_csv(d/"retained_features.csv").feature.tolist()
    cols=[c for c in features[200] if all(c in features[w] for w in windows)]
    ids=tables[200].index
    for w in windows: ids=ids.intersection(tables[w].index,sort=False)
    X={w:tables[w].loc[ids,cols].to_numpy(float) for w in windows}
    good=np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in X.values()])
    ids=ids[good]; X={w:x[good] for w,x in X.items()}
    for w in windows:
        if tables[w].loc[ids,"pitcher_id"].isna().any() or not tables[w].loc[ids,"pitcher_id"].equals(tables[200].loc[ids,"pitcher_id"]): raise ValueError("Pitcher ID mismatch")
    pitcher=tables[200].loc[ids,"pitcher_id"].to_numpy()
    groups=np.unique(pitcher)
    if len(groups)<3 or len(cols)<5 or len(ids)<=max(a.k_values): raise ValueError("Insufficient matched data")
    blocks={g:np.flatnonzero(pitcher==g) for g in groups}
    rng=np.random.default_rng(2027)
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    rows=[]; geometry=[]; coverage=[]
    def ari(x,y):
        return adjusted_rand_score(x,y) if min(len(np.unique(x)),len(np.unique(y)))>=2 else np.nan
    print(f"Matched {len(ids)} pitches, {len(groups)} pitchers, {len(cols)} features. Starting {a.bootstrap} replicates.",flush=True)
    with threadpool_limits(limits=1):
        for b in range(-1,a.bootstrap):
            chosen=groups if b==-1 else rng.choice(groups,len(groups),replace=True)
            ix=np.arange(len(ids)) if b==-1 else np.concatenate([blocks[g] for g in chosen])
            # Collapse duplicate bootstrap draws for evaluation only; fitting retains multiplicity.
            u=np.unique(ix)
            if len(u)<=max(max(a.k_values),5):
                coverage.append(dict(replicate=b,n_draws=len(ix),n_unique_pitches=len(u),n_unique_pitchers=len(np.unique(chosen)),status="insufficient_unique_pitches"))
                continue
            scaler=StandardScaler().fit(X[200][ix])
            if np.any(scaler.var_==0):
                coverage.append(dict(replicate=b,n_draws=len(ix),n_unique_pitches=len(u),n_unique_pitchers=len(np.unique(chosen)),status="constant_reference_feature"))
                continue
            Z={w:scaler.transform(X[w][ix]) for w in windows}
            if any(np.linalg.matrix_rank(z-z.mean(axis=0))<5 for z in Z.values()):
                coverage.append(dict(replicate=b,n_draws=len(ix),n_unique_pitches=len(u),n_unique_pitchers=len(np.unique(chosen)),status="rank_below_five"))
                continue
            pcs={w:PCA(n_components=5,svd_solver="full").fit(Z[w]) for w in windows}
            for w in [150,300]:
                angles=np.degrees(subspace_angles(pcs[200].components_.T,pcs[w].components_.T))
                geometry.append(dict(replicate=b,window_ms=w,max_angle_deg=angles.max(),mean_angle_deg=angles.mean(),reference_variance=pcs[200].explained_variance_ratio_.sum(),test_variance=pcs[w].explained_variance_ratio_.sum()))
            # For duplicate draws use the first occurrence to evaluate the same distinct pitches.
            _,first=np.unique(ix,return_index=True)
            for k in a.k_values:
                for alg in ["kmeans","ward"]:
                    labs={}
                    for w in windows:
                        if len(np.unique(Z[w],axis=0))<k: continue
                        labs[w]=kmeans(Z[w],k,13,50,300)[0] if alg=="kmeans" else AgglomerativeClustering(n_clusters=k,linkage="ward").fit_predict(Z[w])
                    for w in [150,300]:
                        if w not in labs or 200 not in labs: continue
                        x,y=labs[200],labs[w]
                        rows.append(dict(replicate=b,window_ms=w,k=k,algorithm=alg,
                            ari_unique=ari(x[first],y[first]),ari_weighted=ari(x,y),
                            n_reference_clusters=len(np.unique(x[first])),n_test_clusters=len(np.unique(y[first])),
                            duplicate_label_conflict=bool(any(len(np.unique(l[ix==j]))>1 for l in [x,y] for j in u))))
            coverage.append(dict(replicate=b,n_draws=len(ix),n_unique_pitches=len(u),n_unique_pitchers=len(np.unique(chosen)),status="ok"))
            if b==-1 or (b+1)%10==0 or b==a.bootstrap-1:
                print(f"Completed {'full cohort reference' if b==-1 else str(b+1)+' / '+str(a.bootstrap)}",flush=True)
    R=pd.DataFrame(rows); G=pd.DataFrame(geometry); C=pd.DataFrame(coverage)
    def summarize(t,keys,metrics):
        result=[]
        for key,g in t.groupby(keys):
            key=key if isinstance(key,tuple) else (key,)
            for m in metrics:
                v=g.loc[g.replicate>=0,m].dropna().to_numpy()
                ref=g.loc[g.replicate==-1,m]
                result.append(dict(zip(keys,key),metric=m,full_cohort=ref.iloc[0] if len(ref) else np.nan,
                    n_valid=len(v),n_requested=a.bootstrap,median=np.median(v) if len(v) else np.nan,
                    lower=np.percentile(v,2.5) if len(v) else np.nan,upper=np.percentile(v,97.5) if len(v) else np.nan))
        return pd.DataFrame(result)
    R.to_csv(out/"refit_ari_replicates.csv",index=False)
    G.to_csv(out/"refit_pca_replicates.csv",index=False)
    C.to_csv(out/"refit_coverage.csv",index=False)
    summarize(R,["window_ms","k","algorithm"],["ari_unique","ari_weighted"]).to_csv(out/"refit_ari_summary.csv",index=False)
    summarize(G,["window_ms"],["max_angle_deg","mean_angle_deg","reference_variance","test_variance"]).to_csv(out/"refit_pca_summary.csv",index=False)
    manifest=dict(n_pitches=len(ids),n_pitchers=len(groups),n_features=len(cols),bootstrap=a.bootstrap,seed=2027,kmeans_seed=13,kmeans_n_init=50,k_values=a.k_values,
      design="whole pitcher blocks sampled with replacement; reference scaler, PCA and partitions refitted on each replicate; fixed common features",
      evaluation="ARI on distinct sampled pitch IDs (primary) and multiplicity-weighted rows (sensitivity); duplicate label conflicts flagged; no out-of-bag validation",
      intervals="descriptive 2.5th and 97.5th percentiles of valid refits; eight independent participants; not population guarantees",
      pca="principal angles within each replicate in its reference-standardized coordinates")
    (out/"refit_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)
if __name__=="__main__": main()
