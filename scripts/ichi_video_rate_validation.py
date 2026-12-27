"""ICHI camera-ready: paired raw-video frame-rate validation.

No pose-landmark decimation, refitting on perturbed data, or ICMI inputs.
Source videos and archives are read-only; output is private and separate.
For a 60 fps source, the 30 fps detector sees frames 0,2,4,... and a
new timebase of source_fps/2, without re-encoding or spatial changes.
A separate fresh detector processes the native frame sequence as a control.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from analysis_utils import (PRIMARY_MODEL_FEATURES as FIELDS, standardize_matrix,
                            pairwise_sq_dists, silhouette_score_numpy,
                            adjusted_rand_index)
from relative_mechanics import MECHANICAL_WEIGHTS, eligible_mask, normalized_weights
from extract_features import process_file
from quality_control import add_qc_flags

KEY = "unique_pitch_id"
WEIGHTS = normalized_weights(MECHANICAL_WEIGHTS)
PARAMS = dict(max_interp_gap_ms=100., savgol_window_ms=200.,
              event_savgol_window_ms=100., ffc_event_savgol_window_ms=50.,
              ffc_lookback_ms=600., ffc_stability_hold_ms=50.,
              ffc_precontact_window_ms=100., ffc_ground_tolerance_foot_length=.15,
              release_search_start_frac=.45)
QC = SimpleNamespace(min_pose_rate=.90, min_critical_visibility=.50,
                     min_event_confidence=.55, max_critical_gap_ms=100.,
                     min_event_window_ms=50., max_event_window_ms=500.)
MODES = {"pooled": "pooled", "individual": "within_pitcher"}
MEASURES = list(dict.fromkeys(FIELDS + list(WEIGHTS) + ["ffc_frame_idx",
    "release_frame_idx", "ffc_time_ms", "release_time_ms"]))
EXPECTED_COUNTS = [21, 50, 32, 15, 38]
EXPECTED_SILHOUETTE = .2540620404


def read_table(path):
    d = pd.read_csv(path, dtype={KEY:str, "pitcher_id":str, "pitch_id":str,
                                 "video_file":str})
    if KEY not in d:
        d[KEY] = d.pitcher_id + "_" + d.pitch_id
    if d[KEY].isna().any() or d[KEY].duplicated().any():
        raise ValueError(f"Invalid or duplicate pitch identifiers: {path}")
    return d.set_index(KEY, drop=False)


def finite(d, cols):
    return d[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan)


def close(a, b, rtol=1e-6, atol=1e-6):
    return np.isclose(np.asarray(a,dtype=float), np.asarray(b,dtype=float),
                      rtol=rtol, atol=atol, equal_nan=True).all()


def sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def score_reference(g, min_n):
    x = finite(g, list(WEIGHTS))
    n = x.notna().sum()
    if (n < min_n).any():
        raise ValueError("Insufficient original reference observations")
    # Match the archived per-feature standardization, including incomplete rows.
    mu, sd = x.mean(), x.std(ddof=0)
    z = (x-mu)/sd.replace(0.,1.)
    for k in sd.index[sd == 0]:
        z[k] = z[k].where(z[k].isna(), 0.)
    s = composite(z)
    q = s.quantile([1/3, 2/3]).to_numpy()
    if s.notna().sum() < max(3,min_n) or not np.isfinite(q).all():
        raise ValueError("Insufficient complete original reference scores")
    return mu,sd,q


def composite(z):
    s = pd.Series(0., index=z.index)
    for k,w in WEIGHTS.items():
        s = s + w*z[k]
    return s


def project_score(g, reference):
    mu,sd,q = reference
    z = (finite(g,list(WEIGHTS))-mu)/sd.replace(0.,1.)
    for k in sd.index[sd == 0]:
        z[k] = z[k].where(z[k].isna(),0.)
    s = composite(z)
    bands = pd.Series(np.select([s<=q[0],s<=q[1]],["lower","moderate"],
                                default="higher"),index=g.index)
    bands.loc[s.isna()] = "unknown"
    return s,bands


def normalize_archive_band(series):
    """Translate only the known historical names of the same three bands."""
    return series.astype(str).str.strip().str.lower().replace({
        "lower_relative_load": "lower",
        "moderate_relative_load": "moderate",
        "higher_relative_load": "higher",
    })


def canonicalize_relative_archive(d):
    """Resolve historical names without changing scores or band membership."""
    d = d.copy()
    for suffix in MODES.values():
        for canonical, legacy in [
            (f"relative_mechanical_score_{suffix}", f"relative_load_proxy_{suffix}"),
            (f"relative_mechanical_band_{suffix}", f"relative_load_band_{suffix}"),
        ]:
            if canonical not in d and legacy not in d:
                raise ValueError(f"Missing archive column: expected {canonical} or {legacy}")
            if canonical in d and legacy in d:
                if "_score_" in canonical:
                    same = close(pd.to_numeric(d[canonical], errors="coerce"),
                                 pd.to_numeric(d[legacy], errors="coerce"))
                else:
                    same = normalize_archive_band(d[canonical]).eq(
                        normalize_archive_band(d[legacy])).all()
                if not same:
                    raise ValueError(f"Conflicting archival columns: {canonical} and {legacy}")
            elif canonical not in d:
                d[canonical] = d[legacy]
                print(f"Archive column: {legacy} -> {canonical}", flush=True)
            if "_band_" in canonical:
                d[canonical] = normalize_archive_band(d[canonical])
    # The legacy pipeline recorded its score-reference eligibility as
    # screening_eligible. Use that exact archived mask when present.
    if "screening_eligible" in d:
        old = pd.to_numeric(d["screening_eligible"], errors="coerce")
        if not old.isin([0, 1]).all():
            raise ValueError("Invalid archived screening_eligible values")
        if "mechanical_analysis_eligible" in d:
            new = pd.to_numeric(d["mechanical_analysis_eligible"], errors="coerce")
            if not old.eq(new).all():
                raise ValueError("Conflicting archival score eligibility masks")
        d["mechanical_analysis_eligible"] = old
    return d


def frozen_inputs(a):
    m = read_table(a.model_ready)
    rel = canonicalize_relative_archive(read_table(a.relative))
    raw = read_table(a.features)
    lab = read_table(a.assignments)
    if len(m)!=156 or m.pitcher_id.nunique()!=8:
        raise ValueError("Expected the accepted 156-pitch, eight-pitcher primary matrix")
    if set(lab.index)!=set(m.index) or not set(m.index)<=set(raw.index)&set(rel.index):
        raise ValueError("Archived ID sets do not align")
    lab = lab.loc[m.index,"cluster"].astype(int).to_numpy()
    if sorted(np.unique(lab))!=list(range(5)) or list(np.bincount(lab))!=EXPECTED_COUNTS:
        raise ValueError("Archived cluster sizes do not match the accepted primary solution")
    x = finite(m,FIELDS)
    if x.isna().any().any() or not close(x,finite(raw.loc[m.index],FIELDS)):
        raise ValueError("Original primary matrix does not match archived native features")
    z,mu,sd = standardize_matrix(x)
    centers = np.vstack([z[lab==j].mean(axis=0) for j in range(5)])
    sil = silhouette_score_numpy(z,lab)
    if not np.array_equal(pairwise_sq_dists(z,centers).argmin(1),lab):
        raise ValueError("Original labels are not reproduced by reconstructed frozen centroids")
    if not np.isclose(sil,EXPECTED_SILHOUETTE,atol=5e-7,rtol=0):
        raise ValueError(f"Unexpected original silhouette: {sil:.10f}")
    eligible = rel.loc[eligible_mask(rel)].copy()
    refs = {"pooled":score_reference(eligible,2)}
    refs.update({str(pid):score_reference(g,5) for pid,g in eligible.groupby("pitcher_id")})
    # Confirm that both original score definitions and band thresholds are reproduced.
    for mode,suffix in MODES.items():
        groups = [("pooled",eligible)] if mode=="pooled" else eligible.groupby("pitcher_id")
        for pid,g in groups:
            s,b = project_score(g,refs[str(pid)])
            archived_s = pd.to_numeric(g[f"relative_mechanical_score_{suffix}"],errors="coerce")
            archived_b = g[f"relative_mechanical_band_{suffix}"].astype(str).str.lower()
            # Use thresholds calculated from archived scores themselves, so a
            # CSV floating-point round trip cannot flip an original boundary tie.
            q = archived_s.quantile([1/3,2/3]).to_numpy()
            expected_b = pd.Series(np.select([archived_s<=q[0],archived_s<=q[1]],
                                   ["lower","moderate"],default="higher"),index=g.index)
            expected_b.loc[archived_s.isna()] = "unknown"
            if not close(s,archived_s) or not expected_b.eq(archived_b).all():
                raise ValueError(
                    f"Archived {mode} scores/bands not reproduced for reference {pid}; "
                    f"max score difference={(s-archived_s).abs().max():.12g}, "
                    f"band mismatches={int((~expected_b.eq(archived_b)).sum())}"
                )
            ref_mu,ref_sd,_ = refs[str(pid)]
            refs[str(pid)] = (ref_mu,ref_sd,q)
    cohort = raw.loc[m.index].copy()
    rates = pd.to_numeric(cohort.fps,errors="coerce")
    high = np.isclose(rates,60.,atol=.15,rtol=0)
    low = np.isclose(rates,30.,atol=.15,rtol=0)
    if high.sum()!=50 or low.sum()!=106 or cohort.loc[high,"pitcher_id"].nunique()!=2:
        raise ValueError("Expected 50 native ~60 fps and 106 native ~30 fps pitches")
    target = cohort.loc[high].sort_values(["pitcher_id","video_file"])
    md = pd.read_csv(a.metadata,dtype={"video_file":str,"pitcher_id":str,"pitch_id":str}).set_index("video_file",drop=False)
    if md.index.has_duplicates or not set(target.video_file)<=set(md.index):
        raise ValueError("Missing or duplicate video metadata")
    for video in target.video_file:
        if not (a.videos/video).is_file():
            raise FileNotFoundError(a.videos/video)
    if not a.model.is_file():
        raise FileNotFoundError(a.model)
    print(f"Verified original model: n={len(m)}, k=5, silhouette={sil:.10f}")
    print("Verified original pooled and individual scores and bands")
    print("Selected raw videos by archived original frame rate:")
    print(target.groupby("pitcher_id").size().to_string())
    return target,md,rel,refs,mu,sd,centers,pd.Series(lab,index=m.index),sil


def pose_from_video(video, model, stride, output):
    # Identical MediaPipe options and field schema to the original extract_pose.py.
    import cv2
    import mediapipe as mp
    from extract_pose import (LANDMARK_NAMES, parse_filename, PoseLandmarker,
                             PoseLandmarkerOptions, BaseOptions, VisionRunningMode)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isclose(fps,60.,atol=.15,rtol=0):
        cap.release()
        raise ValueError(f"Expected ~60 fps source; decoded {fps}")
    target_fps = fps/stride
    pid,trial = parse_filename(video)
    options = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=VisionRunningMode.VIDEO,num_poses=1,
        min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,
        min_tracking_confidence=.5,output_segmentation_masks=False)
    rows = []
    source_idx = 0
    frame_hash = hashlib.sha256()
    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ok,bgr = cap.read()
                if not ok:
                    break
                if source_idx%stride==0:
                    i = len(rows)
                    if source_idx%2==0:
                        frame_hash.update(bgr.tobytes())
                    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                    img = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                    ms = int(round(i/target_fps*1000.))
                    result = landmarker.detect_for_video(img,ms)
                    row = dict(video_file=video.name,pitcher_id=pid,pitch_id=trial,
                               frame_idx=i,timestamp_ms=ms,fps=target_fps,
                               fps_source="opencv_video_metadata" if stride==1 else "video_frame_selection",
                               fps_is_fallback=0,pose_detected=int(bool(result.pose_landmarks)))
                    for name,landmarks in [("",result.pose_landmarks),
                                            ("_world",result.pose_world_landmarks)]:
                        if landmarks:
                            for lm_name,lm in zip(LANDMARK_NAMES,landmarks[0]):
                                for field in ("x","y","z","visibility"):
                                    row[f"{lm_name}{name}_{field}"]=getattr(lm,field,None)
                    rows.append(row)
                source_idx += 1
    finally:
        cap.release()
    if not rows:
        raise RuntimeError(f"No decoded frames: {video}")
    d = pd.DataFrame(rows)
    if not d.pose_detected.any():
        # A failed detector should remain measurable as lost coverage.
        for name in LANDMARK_NAMES:
            for field in ("x","y","z","visibility"):
                d[f"{name}_{field}"]=np.nan
    output.parent.mkdir(parents=True,exist_ok=True)
    d.to_csv(output,index=False)
    return source_idx,len(d),fps,frame_hash.hexdigest()


def summarize(p, out):
    rows, features, scores = [], [], []
    for name,g in [("all",p), *p.groupby("pitcher_id")]:
        ok = g.cluster_30.notna() & g.cluster_60.notna()
        r = dict(pitcher_id=name,n_expected=len(g),n_qc_eligible_30=int(g.qc_30.ne("exclude").sum()),
                 n_cluster_paired=int(ok.sum()),
                 cluster_agreement=float((g.loc[ok,"cluster_30"]==g.loc[ok,"cluster_60"]).mean()) if ok.any() else np.nan,
                 cluster_ari=adjusted_rand_index(g.loc[ok,"cluster_60"],g.loc[ok,"cluster_30"]) if ok.sum()>=2 else np.nan)
        rows.append(r)
        for f in FIELDS+["ffc_time_ms","release_time_ms"]:
            d = g[f"{f}_30"]-g[f"{f}_60"]
            ok = np.isfinite(d) & g.qc_30.ne("exclude")
            features.append(dict(pitcher_id=name,feature=f,n_expected=len(g),n_paired=int(ok.sum()),
                                 bias_30_minus_60=d[ok].mean(),mae=d[ok].abs().mean()))
        for mode in MODES:
            x,y = g[f"{mode}_score_60"],g[f"{mode}_score_30"]
            ok = np.isfinite(x)&np.isfinite(y)&g[f"{mode}_band_60"].ne("unknown")&g[f"{mode}_band_30"].ne("unknown")
            scores.append(dict(pitcher_id=name,reference=mode,n_expected=len(g),n_paired=int(ok.sum()),
                               mean_signed_change=(y[ok]-x[ok]).mean(),mae=(y[ok]-x[ok]).abs().mean(),
                               band_agreement=(g.loc[ok,f"{mode}_band_60"]==g.loc[ok,f"{mode}_band_30"]).mean()))
    for name,data in [("cluster_summary",rows),("feature_summary",features),("score_summary",scores)]:
        pd.DataFrame(data).to_csv(out/f"{name}.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(scores).to_string(index=False))


def run(a, frozen):
    target,md,rel,refs,mu,sd,centers,lab,sil = frozen
    if a.limit is not None:
        target = target.head(a.limit)
    # A fresh output folder avoids mixing pilot and full results.
    a.out.mkdir(parents=True,exist_ok=True)
    manifest_path = a.out/"manifest.json"
    if manifest_path.exists() or (a.out/"paired_results.csv").exists():
        raise FileExistsError("Use a fresh --out folder; do not mix runs")
    import cv2
    import mediapipe as mp
    manifest = dict(n_planned=len(target),model_sha256=sha256(a.model),
                    opencv=cv2.__version__,mediapipe=mp.__version__,
                    inputs={k:sha256(getattr(a,k)) for k in ["features","relative","model_ready","assignments","metadata"]},
                    params=PARAMS,qc=vars(QC),source_sampling="every second decoded video frame, phase=0",
                    original_silhouette=sil,original_cluster_sizes=EXPECTED_COUNTS,
                    smoke_test=a.limit is not None,status="running")
    manifest_path.write_text(json.dumps(manifest,indent=2))
    pairs,audit = [],[]
    for i,(uid,row) in enumerate(target.iterrows(),1):
        video = a.videos/row.video_file
        meta = md.loc[row.video_file].to_dict()
        results = {}
        timing = {}
        for stride,rate in [(1,60),(2,30)]:
            path = a.out/"pose"/str(rate)/(video.stem+"_pose.csv")
            timing[rate] = pose_from_video(video,a.model,stride,path)
            f = process_file(path,meta,"right",**PARAMS)
            f[KEY] = uid
            q = add_qc_flags(pd.DataFrame([f]),QC).iloc[0]
            results[rate] = q
        n60,m60,fps60,h60=timing[60]
        n30,m30,fps30,h30=timing[30]
        if n60!=n30 or m60!=n60 or m30!=(n60+1)//2 or h60!=h30 or fps60!=fps30:
            raise RuntimeError("Native and reduced-rate decoded frame streams do not match")
        native,reduced=results[60],results[30]
        orig_qc=str(rel.loc[uid,"measurement_qc_status"]).lower()
        mismatch=[k for k in MEASURES if k in row and not close([native[k]],[row[k]])]
        match=not mismatch and int(row.n_frames)==m60 and np.isclose(row.fps,fps60) and native.measurement_qc_status==orig_qc
        audit.append({KEY:uid,"pitcher_id":row.pitcher_id,"native_archive_match":match,
                      "mismatched_features":";".join(mismatch),"original_qc":orig_qc,
                      "rerun_qc":native.measurement_qc_status,"archive_frames":row.n_frames,
                      "native_frames":m60,"reduced_frames":m30,"native_fps":fps60,
                      "reduced_fps":fps60/2,"even_frame_sha256":h60})
        pd.DataFrame(audit).to_csv(a.out/"native_reproduction.csv",index=False)
        if not match:
            manifest["status"]="native_archive_mismatch"
            manifest_path.write_text(json.dumps(manifest,indent=2))
            raise RuntimeError("Native control does not reproduce original archive; inspect native_reproduction.csv. Do not interpret paired results.")
        r={KEY:uid,"pitcher_id":row.pitcher_id,"qc_60":orig_qc,"qc_30":reduced.measurement_qc_status,
           "cluster_60":int(lab.loc[uid]),"cluster_30":np.nan}
        for rate,f in [(60,native),(30,reduced)]:
            for k in MEASURES:
                r[f"{k}_{rate}"]=f[k]
            d=pd.DataFrame([f],index=[uid])
            eligible=f.measurement_qc_status!="exclude"
            x=finite(d,FIELDS).to_numpy(float)
            if eligible and np.isfinite(x).all():
                pred=int(pairwise_sq_dists((x-mu)/sd,centers).argmin(1)[0])
                if rate==60 and pred!=r["cluster_60"]:
                    raise RuntimeError("Native cluster not reproduced")
                if rate==30:
                    r["cluster_30"]=pred
            for mode,suffix in MODES.items():
                ref=refs["pooled" if mode=="pooled" else row.pitcher_id]
                s,b=project_score(d,ref)
                r[f"{mode}_score_{rate}"]=float(s.iloc[0]) if eligible else np.nan
                r[f"{mode}_band_{rate}"]=b.iloc[0] if eligible else "unknown"
                if rate==60:
                    arch=rel.loc[uid]
                    if not close([s.iloc[0]],[arch[f"relative_mechanical_score_{suffix}"]]):
                        raise RuntimeError("Native score not reproduced")
                    # Use the actual archived native score and band, including
                    # exact threshold ties, rather than a rounded rerun value.
                    r[f"{mode}_score_60"]=float(arch[f"relative_mechanical_score_{suffix}"])
                    r[f"{mode}_band_60"]=str(arch[f"relative_mechanical_band_{suffix}"]).lower()
        pairs.append(r)
        pd.DataFrame(pairs).to_csv(a.out/"paired_results.csv",index=False)
        print(f"Processed {i}/{len(target)}: native archive reproduced; 30 fps QC={r['qc_30']}",flush=True)
    summarize(pd.DataFrame(pairs),a.out)
    manifest["status"]="complete"
    manifest["n_completed"]=len(pairs)
    manifest_path.write_text(json.dumps(manifest,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","run"])
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_video_rate_validation"))
    p.add_argument("--limit",type=int,help="Smoke test only; use separate output directory")
    for k in ["features","relative","model-ready","assignments","videos","metadata","model"]:
        p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    defaults=dict(features="outputs/features/pitch_features_master.csv",
        relative="outputs/features/pitch_features_with_relative_mechanical_profiles.csv",
        model_ready="outputs/thesis_audit/primary/model_ready.csv",
        videos="videos",metadata="metadata/pitch_metadata.csv",model="models/pose_landmarker_full.task")
    for k,v in defaults.items():
        if getattr(a,k) is None:
            setattr(a,k,a.root/v)
    if a.assignments is None:
        a.assignments=a.model_ready.parent/"cluster_assignments.csv"
    if a.limit is not None and not 1<=a.limit<=50:
        p.error("--limit must be between 1 and 50")
    f=frozen_inputs(a)
    if a.stage=="run":
        run(a,f)
    else:
        print("Preflight complete. No source files modified, no pose inference run.")


if __name__=="__main__":
    main()
