"""Audit ICMI experiment outputs without modifying source data."""
import argparse, hashlib, json, platform, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("outputs/icmi"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/icmi/master_audit"))
    a=p.parse_args()
    checks=[]; inventory=[]; summaries=[]; tables={}
    def check(name,ok,detail="",warning=False):
        checks.append(dict(check=name,status="PASS" if ok else "WARN" if warning else "FAIL",detail=str(detail)))
    def load(folder,name):
        path=a.root/folder/name
        if not path.is_file():
            check(str(path),False,"Missing expected output")
            return None
        try:
            t=pd.read_csv(path) if path.suffix==".csv" else json.loads(path.read_text(encoding="utf-8"))
            inventory.append(dict(file=str(path.relative_to(a.root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(t) if isinstance(t,pd.DataFrame) else None))
            check(str(path.relative_to(a.root)),True,"Readable")
            if isinstance(t,pd.DataFrame):
                check(name+" exact duplicate rows",not t.duplicated().any(),int(t.duplicated().sum()),True)
                for col in t.select_dtypes(include="number"):
                    v=t[col].dropna()
                    check(name+" "+col+" finite",not np.isinf(v).any(),int(np.isinf(v).sum()))
                    if col in ["pearson_r","ccc"] or col.startswith("ari_") or col in ["ari","refit_ari"]:
                        check(name+" "+col+" bounds",bool(v.between(-1-1e-9,1+1e-9).all()))
                    if "principal_angle" in col or col in ["max_angle_deg","mean_angle_deg"]:
                        check(name+" "+col+" bounds",bool(v.between(-1e-8,90+1e-8).all()))
                tables[name]=t
            return t
        except Exception as e:
            check(str(path),False,repr(e)); return None
    folders={
      "distinct_smoothing":["condition_summary.csv","feature_agreement_vs_reference.csv","representation_agreement_vs_reference.csv","analysis_manifest.json"],
      "controlled_smoothing":["common_features.csv","fixed_k_agreement.csv","pca_geometry.csv","cross_algorithm_agreement.csv","controlled_manifest.json"],
      "participant_robustness":["fps_feature_agreement.csv","fps_partition_agreement.csv","lopo_robustness.csv","pitcher_bootstrap_ari.csv","pitcher_fps_counts.csv","participant_manifest.json"],
      "downsampling":["downsample_feature_agreement.csv","event_timing_agreement.csv","downsample_coverage.csv","downsample_manifest.json"],
      "temporal_ablation":["ablation_agreement.csv","ablation_coverage.csv","ablation_manifest.json","ablation_pairs_local.csv"],
      "filter_comparison":["filter_agreement.csv","filter_coverage.csv","filter_design_audit.csv","filter_manifest.json","filter_pairs_local.csv"],
      "full_refit_bootstrap":["refit_ari_replicates.csv","refit_ari_summary.csv","refit_coverage.csv","refit_pca_replicates.csv","refit_pca_summary.csv","refit_manifest.json"],
      "landmark_stress":["stress_coverage.csv","stress_feature_agreement.csv","stress_representation.csv","stress_manifest.json"],
      "matched_fps_agreement":["matched_fps_coverage.csv","matched_fps_design.csv","participant_agreement.csv","matched_fps_manifest.json","matched_fps_pairs_local.csv"]}
    manifests={}
    for folder,names in folders.items():
        print("Auditing",folder,flush=True)
        for name in names:
            t=load(folder,name)
            if isinstance(t,dict): manifests[folder]=t
    for folder,key,expected in [
        ("controlled_smoothing","n_matched_pitches",156),("controlled_smoothing","n_common_features",31),
        ("participant_robustness","n_pitches",156),("participant_robustness","n_pitchers",8),
        ("downsampling","n_source_pitches",50),("temporal_ablation","n_source",50),
        ("filter_comparison","n_pitches",156),("full_refit_bootstrap","bootstrap",1000),
        ("landmark_stress","n_pitches",156),("landmark_stress","n_pitchers",8),
        ("matched_fps_agreement","n_pitches",50)]:
        actual=manifests.get(folder,{}).get(key)
        check(folder+" "+key,actual==expected,f"actual={actual}; expected={expected}")
    common=tables.get("common_features.csv")
    cols=common.feature.tolist() if common is not None else []
    check("Common feature count and uniqueness",len(cols)==31 and len(set(cols))==31,len(cols))
    def aggregate(name,groups,metrics,filters=None):
        t=tables.get(name)
        if t is None: return
        t=t.copy()
        if name=="refit_ari_replicates.csv": t=t[t.replicate>=0]
        if filters:
            for col,val in filters.items(): t=t[t[col].astype(str)==str(val)]
        if "feature" in t and cols: t=t[t.feature.isin(cols)]
        for key,g in t.groupby(groups,dropna=False):
            key=key if isinstance(key,tuple) else (key,)
            for metric in metrics:
                if metric not in g: continue
                v=pd.to_numeric(g[metric],errors="coerce").dropna()
                summaries.append(dict(source=name,configuration=json.dumps(dict(zip(groups,key)),default=str),metric=metric,n_values=len(v),median=v.median(),minimum=v.min(),maximum=v.max()))
    aggregate("ablation_agreement.csv",["condition","offset"],["pearson_r","ccc","normalized_mae"])
    aggregate("filter_agreement.csv",["condition","fps_group"],["pearson_r","ccc","normalized_mae"])
    aggregate("stress_feature_agreement.csv",["kind","level","target","mode"],["pearson_r","ccc","normalized_mae"])
    aggregate("stress_representation.csv",["kind","level","target","mode","k"],["ari","max_principal_angle_deg","n_complete"])
    aggregate("participant_agreement.csv",["dataset","condition","offset","subset","weighting"],["pearson_r","ccc","normalized_mae"])
    aggregate("refit_ari_replicates.csv",["window_ms","k","algorithm"],["ari_unique","ari_weighted"])
    # Recompute paired pitch agreement independently from saved feature values.
    pairrows=[]
    for name,reference,keys in [("ablation_pairs_local.csv","native60",["condition","offset"]),("filter_pairs_local.csv","savgol",["condition"]),("matched_fps_pairs_local.csv","native60",["condition"])]:
        t=tables.get(name)
        if t is None: continue
        ref=t[t.condition==reference].set_index("pitch")
        check(name+" reference unique",not ref.index.has_duplicates,len(ref))
        if ref.index.has_duplicates: continue
        for key,g in t[t.condition!=reference].groupby(keys):
            key=key if isinstance(key,tuple) else (key,)
            g=g.set_index("pitch")
            if g.index.has_duplicates:
                check(name+" duplicate test IDs",False,key); continue
            ids=ref.index.intersection(g.index)
            check(name+" paired identity coverage "+str(key),len(ids)==len(ref)==len(g),len(ids))
            for f in cols:
                x=ref.loc[ids,f].to_numpy(float); y=g.loc[ids,f].to_numpy(float)
                good=np.isfinite(x)&np.isfinite(y); x,y=x[good],y[good]
                if not len(x): continue
                vx=np.var(x); vy=np.var(y); d=y-x
                den=vx+vy+(x.mean()-y.mean())**2
                pairrows.append(dict(source=name,**dict(zip(keys,key)),feature=f,n_paired=len(x),pearson_r=np.corrcoef(x,y)[0,1] if len(x)>2 and vx>0 and vy>0 else np.nan,ccc=2*np.mean((x-x.mean())*(y-y.mean()))/den if den>0 else np.nan,mae=np.mean(abs(d)),normalized_mae=np.mean(abs(d))/np.sqrt(vx) if vx>0 else np.nan))
    pairs=pd.DataFrame(pairrows)
    for source,summary,keys,filters in [
        ("ablation_pairs_local.csv","ablation_agreement.csv",["condition","offset","feature"],{}),
        ("filter_pairs_local.csv","filter_agreement.csv",["condition","feature"],{"fps_group":"pooled"}),
        ("matched_fps_pairs_local.csv","participant_agreement.csv",["condition","feature"],{"dataset":"matched_cutoff","subset":"pairwise","weighting":"pitch"})]:
        t=tables.get(summary)
        if t is None or pairs.empty: continue
        for col,val in filters.items(): t=t[t[col].astype(str)==val]
        g=pairs[pairs.source==source]
        j=g.merge(t,on=keys,suffixes=("_audit","_reported"),validate="one_to_one")
        check(summary+" matched summary rows",len(j)==len(g),f"{len(j)}/{len(g)}")
        for m in ["pearson_r","ccc","mae","normalized_mae"]:
            check(summary+" recomputed "+m,np.allclose(j[m+"_audit"],j[m+"_reported"],equal_nan=True,rtol=1e-7,atol=1e-9),len(j))
    s=tables.get("stress_coverage.csv")
    if s is not None:
        check("Stress configuration count",len(s)==96,len(s))
        check("Stress coverage ordering",bool(((s.n_complete<=s.n_ok)&(s.n_ok<=s.n_reference)).all()))
        check("Stress output count",s.n_reference.sum()==14976,int(s.n_reference.sum()))
    r=tables.get("refit_coverage.csv")
    if r is not None:
        check("Bootstrap replicate IDs",set(r.replicate)==set(range(-1,1000)) and not r.replicate.duplicated().any(),len(r))
    r=tables.get("refit_ari_replicates.csv")
    if r is not None:
        check("Bootstrap duplicate-label conflicts",not r.duplicate_label_conflict.astype(str).str.lower().eq("true").any(),warning=True)
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(checks).to_csv(out/"audit_checks.csv",index=False)
    pd.DataFrame(inventory).to_csv(out/"audit_inventory.csv",index=False)
    pd.DataFrame(summaries).to_csv(out/"audit_summary_metrics.csv",index=False)
    pairs.to_csv(out/"audit_recomputed_agreement.csv",index=False)
    try: git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except Exception: git=None
    status=pd.DataFrame(checks).status.value_counts().to_dict()
    m=dict(check_counts=status,git_head=git,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,limitations="Output consistency audit, not independent rerun or validation; private paired inputs not exported; hashes capture current files only. Window audit not included because its local output location is not fixed.")
    (out/"audit_manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    print(json.dumps(m,indent=2),flush=True)
    print(pd.DataFrame(checks).query("status != 'PASS'").to_string(index=False),flush=True)
if __name__=="__main__": main()
