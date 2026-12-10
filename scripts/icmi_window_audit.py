"""Audit nominal kinematic smoothing windows without modifying study outputs."""
from pathlib import Path
import argparse
import itertools
import pandas as pd
from extract_features import odd_window_from_ms, resolve_fps

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose-dir", type=Path, default=Path("outputs/pose"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/icmi/window_audit"))
    p.add_argument("--windows-ms", nargs="+", type=float, default=[50, 100, 200])
    a = p.parse_args()
    windows = sorted(set(a.windows_ms))
    if len(windows) < 2 or any(w <= 0 for w in windows):
        p.error("Provide at least two distinct positive windows.")
    paths = sorted(a.pose_dir.glob("*_pose.csv"))
    if not paths:
        raise FileNotFoundError(f"No pose CSVs in {a.pose_dir}")
    rows = []
    for path in paths:
        df = pd.read_csv(path)
        fps, valid, provenance = resolve_fps(df)
        for ms in windows:
            n = odd_window_from_ms(ms, fps) if valid else None
            rows.append(dict(pose_file=path.name, fps=fps, fps_valid=valid,
                             fps_provenance=provenance, requested_ms=ms,
                             configured_frames=n,
                             sample_count_ms=n*1000/fps if valid else None,
                             endpoint_span_ms=(n-1)*1000/fps if valid else None))
    detail = pd.DataFrame(rows)
    eligible = detail[detail.fps_valid].copy()
    if eligible.empty:
        raise ValueError("No valid FPS values; audit cannot compare windows.")
    wide = eligible.pivot(index="pose_file", columns="requested_ms", values="configured_frames")
    pairs = []
    for x, y in itertools.combinations(windows, 2):
        both = wide[[x,y]].dropna()
        same = int((both[x] == both[y]).sum())
        pairs.append(dict(window_a_ms=x, window_b_ms=y, n_valid=len(both),
                          n_equal=same, n_different=len(both)-same,
                          equal_fraction=same/len(both) if len(both) else float("nan")))
    summary = pd.DataFrame(pairs)
    counts = eligible.groupby(["requested_ms","configured_frames"], as_index=False).size()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(a.output_dir/"pitch_window_audit.csv", index=False)
    summary.to_csv(a.output_dir/"pairwise_window_overlap.csv", index=False)
    counts.to_csv(a.output_dir/"window_frame_counts.csv", index=False)
    print(f"Pose files: {len(paths)}; valid FPS: {len(wide)}")
    print(summary.to_string(index=False))
    print(counts.to_string(index=False))
    print("Configured lengths only: finite-run clipping is not audited.")
    print(f"Local outputs: {a.output_dir}")

if __name__ == "__main__":
    main()
