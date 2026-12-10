"""Generate aggregate publication figures; local paired plots require explicit opt-in."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("outputs/icmi"))
    p.add_argument("--output-dir",type=Path,default=Path("outputs/icmi/publication_figures"))
    p.add_argument("--paired-plots",action="store_true",help="Generate private local Bland-Altman plots")
    a=p.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42})
    common=pd.read_csv(a.root/"controlled_smoothing/common_features.csv").feature.tolist()
    made=[]
    def read(path): return pd.read_csv(a.root/path)
    def save(fig,name):
        fig.tight_layout()
        for ext in ["pdf","png"]: fig.savefig(out/f"{name}.{ext}",dpi=400,bbox_inches="tight")
        plt.close(fig); made.append(name); print("Saved",name,flush=True)
    t=read("temporal_ablation/ablation_agreement.csv")
    t=t[t.feature.isin(common)]
    order=["raw_redetect","raw_fixed","antialias_redetect","antialias_fixed"]
    labels=["Raw / automatic","Raw / fixed","AA / automatic","AA / fixed"]
    fig,ax=plt.subplots(figsize=(6.8,3.2))
    for offset,marker in [(0,"o"),(1,"s")]:
        g=t[t.offset==offset].groupby("condition").pearson_r.median().reindex(order)
        ax.plot(range(4),g,marker=marker,label=["Even","Odd"][offset])
    ax.set_xticks(range(4),labels,rotation=15,ha="right"); ax.set_ylabel("Median feature Pearson r"); ax.set_ylim(-.05,1.05); ax.legend(frameon=False)
    save(fig,"fig01_temporal_ablation")
    t=read("landmark_stress/stress_feature_agreement.csv"); t=t[t.feature.isin(common)]
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.9))
    for ax,metric,ylabel in zip(axes,["pearson_r","normalized_mae"],["Median feature Pearson r","Median normalized MAE"]):
        for mode,marker in [("redetect","o"),("fixed","s")]:
            g=t[(t.kind=="noise")&(t["mode"]==mode)].groupby(["level","seed"])[metric].median().unstack()
            x=g.index.to_numpy()*100
            ax.plot(x,g.median(axis=1),marker=marker,label=mode); ax.fill_between(x,g.min(axis=1).to_numpy(),g.max(axis=1).to_numpy(),alpha=.15)
        ax.set_xlabel("Noise SD (% body proxy)"); ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False); save(fig,"fig02_spatial_noise")
    t=read("landmark_stress/stress_coverage.csv"); t=t[(t.kind=="occlusion")&(t["mode"]=="redetect")]
    fig,ax=plt.subplots(figsize=(4.5,3.1))
    for target,g in t.groupby("target"):
        v=g.assign(fraction=g.n_complete/g.n_reference).pivot(index="level",columns="seed",values="fraction")
        ax.plot(v.index,v.median(axis=1),marker="o",label=target); ax.fill_between(v.index.to_numpy(),v.min(axis=1).to_numpy(),v.max(axis=1).to_numpy(),alpha=.15)
    ax.set(xlabel="Occlusion duration (ms)",ylabel="Complete fraction",ylim=(0,1.05)); ax.legend(frameon=False)
    save(fig,"fig03_occlusion_coverage")
    t=read("full_refit_bootstrap/refit_ari_summary.csv"); t=t[t.metric=="ari_unique"].sort_values(["k","algorithm","window_ms"])
    fig,ax=plt.subplots(figsize=(5.4,3.6))
    y=np.arange(len(t)); ax.hlines(y,t.lower,t.upper,lw=2); ax.scatter(t["median"],y,label="Bootstrap median"); ax.scatter(t.full_cohort,y,marker="D",facecolors="none",edgecolors="black",label="Full cohort")
    ax.set_yticks(y,[f"{r.algorithm}, {r.window_ms} ms, k={r.k}" for r in t.itertuples()]); ax.set(xlabel="Adjusted Rand index",xlim=(-.15,1.05)); ax.legend(frameon=False,fontsize=8); ax.invert_yaxis()
    save(fig,"fig04_bootstrap_partition")
    t=read("full_refit_bootstrap/refit_pca_replicates.csv"); t=t[t.replicate>=0]
    fig,ax=plt.subplots(figsize=(4.3,3.0)); ax.boxplot([t[t.window_ms==w].max_angle_deg.dropna() for w in [150,300]],**({"tick_labels":["150 ms","300 ms"]} if tuple(map(int,matplotlib.__version__.split(".")[:2])) >= (3,9) else {"labels":["150 ms","300 ms"]}),showfliers=False,whis=(2.5,97.5)); ax.set_ylabel("Maximum principal angle (degrees)"); ax.set_ylim(0,90)
    save(fig,"fig05_bootstrap_pca")
    t=read("matched_fps_agreement/participant_agreement.csv"); t=t[(t.subset=="pairwise")&(t.dataset=="alternative_filters")&t.feature.isin(common)]
    fig,ax=plt.subplots(figsize=(4.5,3.0))
    g=t.groupby(["condition","weighting"]).normalized_mae.median().unstack()
    g.plot.bar(ax=ax,rot=0); ax.set_ylabel("Median normalized MAE"); ax.set_xlabel("Alternative filter"); ax.legend(frameon=False,fontsize=8)
    save(fig,"fig06_filter_weighting")
    if a.paired_plots:
        t=read("matched_fps_agreement/matched_fps_pairs_local.csv")
        ref=t[t.condition=="native60"].set_index("pitch")
        # Select by exact column patterns; do not assume undocumented feature names.
        candidates=[f for f in common if "elbow" in f.lower() and ("vel" in f.lower() or "speed" in f.lower())]
        candidates += [f for f in common if "wrist" in f.lower() and "speed" in f.lower()]
        for f in list(dict.fromkeys(candidates))[:4]:
            fig,axes=plt.subplots(1,2,figsize=(6.8,2.9))
            for ax,cond in zip(axes,["even30","odd30"]):
                g=t[t.condition==cond].set_index("pitch"); ids=ref.index.intersection(g.index)
                x=ref.loc[ids,f].to_numpy(float); y=g.loc[ids,f].to_numpy(float); ok=np.isfinite(x)&np.isfinite(y); x,y=x[ok],y[ok]
                d=y-x; ax.scatter((x+y)/2,d,s=10,alpha=.6); bias=d.mean(); sd=d.std(ddof=1)
                for z,style in [(bias,"-"),(bias-1.96*sd,"--"),(bias+1.96*sd,"--")]: ax.axhline(z,ls=style,color="black",lw=.8)
                ax.set(title=cond,xlabel="Pair mean",ylabel="Difference (30 - 60 FPS)")
            fig.suptitle(f+" | descriptive limits, clustered observations",fontsize=9)
            save(fig,"private_ba_"+f)
    (out/"figure_manifest.json").write_text(json.dumps({"figures":made,"formats":["pdf","png"],"dpi":400,"seed_shading":"range of seed-level medians, not confidence intervals","paired_plots":a.paired_plots,"limitations":"Descriptive results; private paired plots require publication approval; no new estimation or validation."},indent=2),encoding="utf-8")
if __name__=="__main__": main()
