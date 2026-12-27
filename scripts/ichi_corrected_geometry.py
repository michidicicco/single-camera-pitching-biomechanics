"""ICHI coordinate-geometry verification using archived native pose CSVs.
Correct normalized x to image-height units: x * decoded_width/height
(square pixels); y unchanged. No pose inference, no primary archive changes,
no parameter tuning. Full end-to-end feature/event/QC recomputation.
"""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from ichi_video_rate_validation import (KEY,FIELDS,MEASURES,PARAMS,QC,read_table,
    finite,close,sha256,process_file,add_qc_flags)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--geometry",type=Path,default=Path("outputs/ichi_geometry_audit/decoded_video_geometry.csv"))
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_corrected_geometry"))
    p.add_argument("--limit",type=int,help="Separate smoke test only")
    a=p.parse_args()
    if a.limit is not None and not 1<=a.limit<=156:
        p.error("Invalid limit")
    m=read_table(a.root/"outputs/thesis_audit/primary/model_ready.csv")
    raw=read_table(a.root/"outputs/features/pitch_features_master.csv")
    rel=read_table(a.root/"outputs/features/pitch_features_with_relative_mechanical_profiles.csv")
    geo=read_table(a.geometry)
    if len(m)!=156 or m.pitcher_id.nunique()!=8 or set(m.index)!=set(geo.index) or not set(m.index)<=set(raw.index)&set(rel.index):
        raise ValueError("Original cohort mismatch")
    if not (geo.decoded_width.eq(1920)&geo.decoded_height.eq(1080)&geo.sample_aspect_ratio.eq(1)).all():
        raise ValueError("Expected audited square-pixel 1920x1080 geometry")
    if not geo.loc[m.index,"video_file"].eq(raw.loc[m.index,"video_file"]).all():
        raise ValueError("Geometry/video ID mismatch")
    if not close(finite(m,FIELDS),finite(raw.loc[m.index],FIELDS)):
        raise ValueError("Original model features do not match native archive")
    md=pd.read_csv(a.root/"metadata/pitch_metadata.csv",dtype={"video_file":str,"pitcher_id":str,"pitch_id":str}).set_index("video_file",drop=False)
    if md.index.has_duplicates or not set(raw.loc[m.index,"video_file"])<=set(md.index):
        raise ValueError("Metadata mismatch")
    targets=raw.loc[m.index]
    if a.limit is not None:
        targets=targets.head(a.limit)
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=a.out/"manifest.json"
    if manifest.exists():
        raise FileExistsError("Use a fresh output folder")
    mf=dict(status="running",n_expected=len(targets),smoke_test=a.limit is not None,
            coordinate_transform="x times 1920/1080; y unchanged",geometry_sha256=sha256(a.geometry),
            params=PARAMS,qc=vars(QC))
    manifest.write_text(json.dumps(mf,indent=2))
    rows=[]; scans=[]
    for i,(uid,r) in enumerate(targets.iterrows(),1):
        video=r.video_file
        pose=a.root/"outputs/pose"/(Path(video).stem+"_pose.csv")
        meta=md.loc[video].to_dict()
        native=process_file(pose,meta,"right",**PARAMS)
        native[KEY]=uid
        native_q=add_qc_flags(pd.DataFrame([native]),QC).iloc[0]
        bad=[k for k in MEASURES if k in r and not close([native[k]],[r[k]])]
        success=not bad and int(native["n_frames"])==int(r.n_frames) and np.isclose(native["fps"],r.fps) and native_q.measurement_qc_status==str(rel.loc[uid,"measurement_qc_status"]).lower()
        scans.append({KEY:uid,"native_archive_match":success,"mismatched_features":";".join(bad),
                      "original_qc":rel.loc[uid,"measurement_qc_status"],"rerun_qc":native_q.measurement_qc_status})
        pd.DataFrame(scans).to_csv(a.out/"native_reproduction.csv",index=False)
        if not success:
            mf["status"]="native_archive_mismatch"
            manifest.write_text(json.dumps(mf,indent=2))
            raise RuntimeError("Native archive mismatch; inspect native_reproduction.csv")
        d=pd.read_csv(pose)
        cols=[c for c in d.columns if c.endswith("_x") and not c.endswith("_world_x")]
        if len(cols)!=33:
            raise ValueError("Expected 33 normalized landmark x columns")
        d[cols]=d[cols].apply(pd.to_numeric,errors="coerce")*float(geo.loc[uid,"width_over_height"])
        # A temporary CSV never overwrites the original landmarks.
        with tempfile.TemporaryDirectory() as tmp:
            corrected_path=Path(tmp)/pose.name
            d.to_csv(corrected_path,index=False)
            f=process_file(corrected_path,meta,"right",**PARAMS)
        f[KEY]=uid
        q=add_qc_flags(pd.DataFrame([f]),QC).iloc[0].to_dict()
        rows.append(q)
        pd.DataFrame(rows).to_csv(a.out/"corrected_features.csv",index=False)
        print(f"Processed {i}/{len(targets)}: original reproduced; corrected QC={q['measurement_qc_status']}",flush=True)
    d=pd.DataFrame(rows)
    print("Corrected QC:")
    print(d.measurement_qc_status.value_counts(dropna=False).to_string())
    eligible=d.measurement_qc_status.ne("exclude")
    complete=np.isfinite(finite(d,FIELDS).to_numpy(float)).all(1)
    print(f"Eligible complete corrected model rows: {int((eligible&complete).sum())}/{len(d)}")
    mf["status"]="complete"
    mf["n_completed"]=len(rows)
    manifest.write_text(json.dumps(mf,indent=2))
if __name__=="__main__":
    main()
