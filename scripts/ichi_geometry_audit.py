"""Read-only audit of original decoded video geometry for ICHI.
First-frame decoded width and height, not inferred from resolution labels.
No pose inference, coordinate modifications, or ICMI input/output.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ichi_video_rate_validation import KEY,read_table

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("outputs/ichi_geometry_audit"))
    a=p.parse_args()
    model=read_table(a.root/"outputs/thesis_audit/primary/model_ready.csv")
    raw=read_table(a.root/"outputs/features/pitch_features_master.csv")
    if len(model)!=156 or model.pitcher_id.nunique()!=8 or not set(model.index)<=set(raw.index):
        raise ValueError("Accepted cohort mismatch")
    rows=[]
    for i,(uid,r) in enumerate(raw.loc[model.index].iterrows(),1):
        path=a.root/"videos"/r.video_file
        cap=cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open {path}")
            fps=float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isclose(fps,float(r.fps),atol=.15,rtol=0):
                raise ValueError(f"Native FPS differs from archive: {path.name}")
            ok,frame=cap.read()
            if not ok or frame is None:
                raise ValueError(f"Cannot decode first frame: {path.name}")
            h,w=frame.shape[:2]
            sar_num=cap.get(cv2.CAP_PROP_SAR_NUM) if hasattr(cv2,"CAP_PROP_SAR_NUM") else 0.
            sar_den=cap.get(cv2.CAP_PROP_SAR_DEN) if hasattr(cv2,"CAP_PROP_SAR_DEN") else 0.
            sar=sar_num/sar_den if sar_num>0 and sar_den>0 else np.nan
        finally:
            cap.release()
        rows.append({KEY:uid,"pitcher_id":r.pitcher_id,"video_file":r.video_file,
                     "fps":fps,"decoded_width":w,"decoded_height":h,
                     "width_over_height":w/h,"sample_aspect_ratio":sar})
        if i%25==0 or i==len(model):
            print(f"Audited {i}/{len(model)} videos",flush=True)
    d=pd.DataFrame(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    d.to_csv(a.out/"decoded_video_geometry.csv",index=False)
    print(d.groupby(["decoded_width","decoded_height","width_over_height"],dropna=False).agg(
        n_pitches=(KEY,"size"),n_pitchers=("pitcher_id","nunique")).reset_index().round(6).to_string(index=False))
    print(d.groupby(["pitcher_id","decoded_width","decoded_height","width_over_height"],dropna=False).size().rename("n_pitches").reset_index().round(6).to_string(index=False))
    print("Sample aspect ratio counts (NaN = unavailable):")
    print(d.sample_aspect_ratio.value_counts(dropna=False).to_string())
    print("Original feature code uses normalized x/y directly; inventory does not correct coordinates.")
if __name__=="__main__":
    main()
