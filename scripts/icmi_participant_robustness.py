"""Participant-aware robustness of matched smoothing representations.

Bootstrap intervals condition on full-cohort fitted partitions; LOPO refits
the scaler and partitions on remaining pitchers, not on held-out pitchers.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from prepare_analysis_data import kmeans

def safe_ari(x, y):
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(adjusted_rand_score(x, y))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=Path("outputs/icmi/distinct_smoothing"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/icmi/participant_robustness"))
    p.add_argument("--bootstrap", type=int, default=2000)
    a = p.parse_args()
    if a.bootstrap < 1:
        p.error("--bootstrap must be positive")
    windows = [150, 200, 300]
    tables, features = {}, {}
    for w in windows:
        d = a.input_dir / f"{w}ms" / "analysis"
        t = pd.read_csv(d / "model_ready.csv", dtype={"unique_pitch_id":str,"pitcher_id":str})
        if t.unique_pitch_id.isna().any() or t.unique_pitch_id.duplicated().any():
            raise ValueError(f"Invalid pitch IDs at {w} ms")
        tables[w] = t.set_index("unique_pitch_id")
        features[w] = pd.read_csv(d / "retained_features.csv").feature.tolist()
    cols = [c for c in features[200] if all(c in features[w] for w in windows)]
    ids = tables[200].index
    for w in windows:
        ids = ids.intersection(tables[w].index, sort=False)
    X = {w:tables[w].loc[ids,cols].apply(pd.to_numeric,errors="raise").to_numpy(float) for w in windows}
    good = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in X.values()])
    ids = ids[good]
    X = {w:x[good] for w,x in X.items()}
    if len(ids) < 7 or not cols:
        raise ValueError("Insufficient matched data")
    for w in windows:
        if tables[w].loc[ids,"pitcher_id"].isna().any():
            raise ValueError("Missing pitcher ID")
        if not tables[w].loc[ids,"pitcher_id"].equals(tables[200].loc[ids,"pitcher_id"]):
            raise ValueError("Pitcher identity mismatch")
    pitchers = tables[200].loc[ids,"pitcher_id"].to_numpy()
    groups = np.unique(pitchers)
    if len(groups) < 3:
        raise ValueError("At least three pitchers required")
    qc = pd.read_csv(a.input_dir/"200ms"/"features"/"pitch_features_qc_annotated.csv",dtype={"unique_pitch_id":str})
    if qc.unique_pitch_id.isna().any() or qc.unique_pitch_id.duplicated().any():
        raise ValueError("Invalid QC pitch IDs")
    fps = pd.to_numeric(qc.set_index("unique_pitch_id").loc[ids,"fps"],errors="raise").to_numpy()
    if not np.isfinite(fps).all() or np.any(fps <= 0):
        raise ValueError("Invalid FPS")
    fps_group = np.rint(fps).astype(int)
    counts = pd.crosstab(pitchers,fps_group)
    counts.index = [f"P{i+1:02d}" for i in range(len(groups))]
    counts.index.name = "coded_pitcher"
    def fit(ix):
        scaler = StandardScaler().fit(X[200][ix])
        z = {w:scaler.transform(X[w][ix]) for w in windows}
        labels = {}
        for w in windows:
            for k in [2,3,4,5,6]:
                if len(ix) <= k or len(np.unique(z[w],axis=0)) < k:
                    continue
                labels[w,k,"kmeans"] = kmeans(z[w],k,13,50,300)[0]
                labels[w,k,"ward"] = AgglomerativeClustering(n_clusters=k,linkage="ward").fit_predict(z[w])
        return labels
    all_ix = np.arange(len(ids))
    full = fit(all_ix)
    keys = [(w,k,alg) for w,k,alg in full if w != 200 and (200,k,alg) in full]
    def agreement(labels,key,ix=None):
        w,k,alg = key
        x,y = labels[200,k,alg],labels[key]
        if ix is not None:
            x,y=x[ix],y[ix]
        return safe_ari(x,y)
    strat, feat, boot, lopo = [],[],[],[]
    for rate in np.unique(fps_group):
        ix=np.flatnonzero(fps_group==rate)
        for key in keys:
            w,k,alg=key
            strat.append(dict(fps_group=rate,n_pitches=len(ix),n_pitchers=len(np.unique(pitchers[ix])),
                window_ms=w,k=k,algorithm=alg,ari=agreement(full,key,ix),
                reference_clusters=len(np.unique(full[200,k,alg][ix])),
                test_clusters=len(np.unique(full[key][ix]))))
        for w in [150,300]:
            for j,c in enumerate(cols):
                x,y=X[200][ix,j],X[w][ix,j]
                sd=np.std(x)
                r=np.corrcoef(x,y)[0,1] if len(x)>=3 and sd>0 and np.std(y)>0 else np.nan
                feat.append(dict(fps_group=rate,window_ms=w,feature=c,n_pitches=len(ix),
                    n_pitchers=len(np.unique(pitchers[ix])),pearson_r=r,
                    mae=np.mean(np.abs(x-y)),normalized_mae=np.mean(np.abs(x-y))/sd if sd>0 else np.nan))
    rng=np.random.default_rng(2027)
    blocks={g:np.flatnonzero(pitchers==g) for g in groups}
    samples=[np.concatenate([blocks[g] for g in rng.choice(groups,size=len(groups),replace=True)]) for _ in range(a.bootstrap)]
    for key in keys:
        w,k,alg=key
        vals=np.array([agreement(full,key,ix) for ix in samples])
        valid=vals[np.isfinite(vals)]
        lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
        boot.append(dict(window_ms=w,k=k,algorithm=alg,full_cohort_ari=agreement(full,key),
            bootstrap_median=np.median(valid) if len(valid) else np.nan,
            ci_lower=lo,ci_upper=hi,n_valid=len(valid),n_requested=a.bootstrap))
    for i,g in enumerate(groups):
        ix=np.flatnonzero(pitchers!=g)
        lab=fit(ix)
        for key in keys:
            w,k,alg=key
            if key not in lab or (200,k,alg) not in lab:
                continue
            lopo.append(dict(omitted_pitcher=f"P{i+1:02d}",n_remaining=len(ix),window_ms=w,k=k,algorithm=alg,
                refit_ari=agreement(lab,key),full_fit_restricted_ari=agreement(full,key,ix),
                reference_partition_stability=safe_ari(full[200,k,alg][ix],lab[200,k,alg]),
                test_partition_stability=safe_ari(full[key][ix],lab[key])))
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    counts.to_csv(out/"pitcher_fps_counts.csv")
    for name,rows in [("fps_partition_agreement",strat),("fps_feature_agreement",feat),
                      ("pitcher_bootstrap_ari",boot),("lopo_robustness",lopo)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    manifest=dict(n_pitches=len(ids),n_pitchers=len(groups),n_features=len(cols),
        fps_groups=sorted(map(int,np.unique(fps_group))),fps_grouping="nearest integer FPS",
        pitchers_with_multiple_fps=int((counts.gt(0).sum(axis=1)>1).sum()),
        bootstrap_replicates=a.bootstrap,bootstrap_seed=2027,kmeans_seed=13,
        bootstrap="resample whole pitcher blocks with replacement; fixed full-cohort labels, percentile interval conditional on fitted partitions",
        lopo="refit reference scaler and both partitions on remaining pitchers; not held-out prediction",
        fps_stratification="restrict pooled fitted labels to FPS strata; observational, not causal",
        scaling="200-ms reference fitted on each analysis sample",degenerate_ari="missing if either partition has fewer than two represented clusters")
    (out/"participant_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    print(counts.to_string())
    print(pd.DataFrame(boot).query("k == 5").to_string(index=False))
    print(f"Results: {out}")

if __name__ == "__main__":
    main()
