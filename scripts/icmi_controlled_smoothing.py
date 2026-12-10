"""Matched-pitch, matched-feature smoothing sensitivity at fixed cluster counts."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from scipy.linalg import subspace_angles
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from prepare_analysis_data import kmeans, silhouette

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, default=Path("outputs/icmi/distinct_smoothing"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/icmi/controlled_smoothing"))
    a = p.parse_args()
    windows = [150, 200, 300]
    tables, features = {}, {}
    for w in windows:
        d = a.input_dir / f"{w}ms" / "analysis"
        t = pd.read_csv(d / "model_ready.csv", dtype={"unique_pitch_id": str})
        if t.unique_pitch_id.isna().any() or t.unique_pitch_id.duplicated().any():
            raise ValueError(f"Invalid pitch IDs at {w} ms")
        tables[w] = t.set_index("unique_pitch_id")
        features[w] = pd.read_csv(d / "retained_features.csv").feature.tolist()
    cols = [c for c in features[200] if all(c in features[w] for w in windows)]
    ids = tables[200].index
    for w in windows:
        ids = ids.intersection(tables[w].index, sort=False)
    if not cols or not len(ids):
        raise ValueError("No shared features or pitches")
    X = {w: tables[w].loc[ids, cols].apply(pd.to_numeric, errors="raise").to_numpy(float) for w in windows}
    good = np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in X.values()])
    X = {w:x[good] for w,x in X.items()}
    ids = ids[good]
    if len(ids) <= 6 or len(cols) < 5:
        raise ValueError("Insufficient matched observations or features")
    if any(np.any(np.std(x, axis=0) == 0) for x in X.values()):
        raise ValueError("Constant feature in matched matrix; inspect before proceeding")
    ref_scaler = StandardScaler().fit(X[200])
    rows, geometry, cross = [], [], []
    for scaling in ["reference_fitted", "condition_fitted"]:
        Z = {w: (ref_scaler if scaling == "reference_fitted" else StandardScaler().fit(X[w])).transform(X[w]) for w in windows}
        models = {w:PCA(n_components=5).fit(Z[w]) for w in windows}
        scores = {w:models[w].transform(Z[w]) for w in windows}
        for w in windows:
            angles = np.degrees(subspace_angles(models[200].components_.T, models[w].components_.T))
            geometry.append(dict(scaling=scaling, window_ms=w, n_pitches=len(ids), n_features=len(cols),
                variance_first5=models[w].explained_variance_ratio_.sum(),
                procrustes_disparity=procrustes(scores[200],scores[w])[2],
                max_principal_angle_deg=angles.max(), mean_principal_angle_deg=angles.mean()))
        for k in range(2,7):
            labels = {}
            for w in windows:
                labels[w] = {"kmeans":kmeans(Z[w],k,13,50,300)[0],
                             "ward":AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z[w])}
                cross.append(dict(scaling=scaling,window_ms=w,k=k,
                    ari_kmeans_vs_ward=adjusted_rand_score(labels[w]["kmeans"],labels[w]["ward"])))
            for w in windows:
                for alg in ["kmeans","ward"]:
                    lab=labels[w][alg]
                    rows.append(dict(scaling=scaling,window_ms=w,k=k,algorithm=alg,
                        n_pitches=len(ids),n_features=len(cols),n_clusters_realized=len(np.unique(lab)),
                        silhouette=silhouette(Z[w],lab),
                        ari_vs_200ms=adjusted_rand_score(labels[200][alg],lab)))
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"fixed_k_agreement.csv",index=False)
    pd.DataFrame(geometry).to_csv(out/"pca_geometry.csv",index=False)
    pd.DataFrame(cross).to_csv(out/"cross_algorithm_agreement.csv",index=False)
    pd.DataFrame({"feature":cols}).to_csv(out/"common_features.csv",index=False)
    manifest=dict(windows_ms=windows,reference_ms=200,n_matched_pitches=len(ids),
        n_common_features=len(cols),input_rows={w:len(tables[w]) for w in windows},
        excluded_nonfinite=int((~good).sum()),random_state=13,kmeans_n_init=50,kmeans_max_iter=300,
        scaling=["reference_fitted","condition_fitted"], k_values=list(range(2,7)),
        feature_selection="intersection of existing retained features; no re-selection")
    (out/"controlled_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    print(pd.DataFrame(rows).query("scaling == 'reference_fitted' and algorithm == 'kmeans'").to_string(index=False))
    print(f"Results: {out}")

if __name__ == "__main__":
    main()
