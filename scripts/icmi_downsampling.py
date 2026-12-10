"""Paired trajectory-level 60-to-30 FPS decimation, both sampling phases."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from extract_features import process_file, resolve_fps, load_metadata

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose-dir", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--common-features", type=Path, default=Path("outputs/icmi/controlled_smoothing/common_features.csv"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/icmi/downsampling"))
    a = p.parse_args()
    cols = pd.read_csv(a.common_features).feature.tolist()
    md = load_metadata(a.metadata).set_index("video_file", drop=False)
    if md.index.has_duplicates:
        raise ValueError("Duplicate video metadata")
    params = dict(max_interp_gap_ms=100., savgol_window_ms=200.,
        event_savgol_window_ms=100., ffc_event_savgol_window_ms=50.,
        ffc_lookback_ms=600., ffc_stability_hold_ms=50.,
        ffc_precontact_window_ms=100., ffc_ground_tolerance_foot_length=.15,
        release_search_start_frac=.45)
    conditions = ["native60", "even30", "odd30"]
    rows = {c: [] for c in conditions}
    with tempfile.TemporaryDirectory() as tmp:
        for path in sorted(a.pose_dir.glob("*_pose.csv")):
            df = pd.read_csv(path)
            fps, valid, _ = resolve_fps(df)
            if not valid or abs(fps-60)>0.5:
                continue
            if not np.array_equal(pd.to_numeric(df.frame_idx).to_numpy(), np.arange(len(df))):
                raise ValueError(f"Nonconsecutive frames: {path.name}")
            if "timestamp_ms" not in df:
                df["timestamp_ms"] = np.arange(len(df))*1000/fps
            ts = pd.to_numeric(df.timestamp_ms).to_numpy()
            if not np.isfinite(ts).all() or np.any(np.diff(ts)<=0):
                raise ValueError(f"Invalid timestamps: {path.name}")
            meta = md.loc[df.video_file.iloc[0]].to_dict()
            for c in conditions:
                sub = df.copy() if c=="native60" else df.iloc[int(c=="odd30")::2].copy()
                if c!="native60":
                    sub["fps"] = fps/2
                    sub["fps_source"] = "controlled_trajectory_decimation"
                    sub["fps_is_fallback"] = 0
                    sub["frame_idx"] = np.arange(len(sub))
                dest = Path(tmp)/path.name
                sub.to_csv(dest,index=False)
                r = process_file(dest,meta,"right",**params)
                r["source_key"] = path.name
                rows[c].append(r)
    if not rows["native60"]:
        raise ValueError("No eligible 60 FPS trajectories")
    T = {c:pd.DataFrame(rows[c]).set_index("source_key") for c in conditions}
    ref = T["native60"]
    groups = {"pooled":np.ones(len(ref),dtype=bool)}
    for i,g in enumerate(sorted(ref.pitcher_id.astype(str).unique())):
        groups[f"P{i+1:02d}"] = ref.pitcher_id.astype(str).eq(g).to_numpy()
    events, features, coverage = [], [], []
    for c in conditions:
        coverage.append(dict(condition=c,n_source=len(ref),n_processing_ok=int(T[c].processing_status.eq("ok").sum()),n_complete_features=int(np.isfinite(T[c][cols].to_numpy(float)).all(axis=1).sum())))
    for c in conditions[1:]:
        for scope,mask in groups.items():
            for f in ["ffc_time_ms","release_time_ms","ffc_to_release_ms"]+cols:
                x,y=ref[f].to_numpy(float),T[c][f].to_numpy(float)
                ok=mask & np.isfinite(x)&np.isfinite(y)
                x,y=x[ok],y[ok]
                d=y-x
                sd=np.std(x) if len(x) else np.nan
                row=dict(condition=c,scope=scope,n_total=int(mask.sum()),n_paired=len(x),
                    mean_signed_difference=np.mean(d) if len(d) else np.nan,
                    mae=np.mean(abs(d)) if len(d) else np.nan,
                    median_absolute_difference=np.median(abs(d)) if len(d) else np.nan,
                    max_absolute_difference=np.max(abs(d)) if len(d) else np.nan)
                if f in ["ffc_time_ms","release_time_ms","ffc_to_release_ms"]:
                    events.append(dict(event=f,**row))
                else:
                    features.append(dict(feature=f,pearson_r=np.corrcoef(x,y)[0,1] if len(x)>=3 and sd>0 and np.std(y)>0 else np.nan,
                        normalized_mae=row["mae"]/sd if sd>0 else np.nan,**row))
    out=a.output_dir
    out.mkdir(parents=True,exist_ok=True)
    for name,data in [("event_timing_agreement",events),("downsample_feature_agreement",features),("downsample_coverage",coverage)]:
        pd.DataFrame(data).drop_duplicates().to_csv(out/(name+".csv"),index=False)
    manifest=dict(n_source_pitches=len(ref),n_pitchers=int(ref.pitcher_id.nunique()),n_features=len(cols),parameters=params,
        method="every second pose row, both offsets, preserve original timestamps, halve FPS, no anti-alias filter, no new pose inference",
        reference="native60 computational estimate, not ground truth",comparison="pairwise finite values, no additional QC filtering")
    (out/"downsample_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))
    print(pd.DataFrame(coverage).to_string(index=False))
    print(f"Results: {out}")

if __name__=="__main__":
    main()
