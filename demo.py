"""Live demo: Config 1 vs. Config 4 on 20 frames for both platforms."""
import glob
import os

import pandas as pd

from pipelines import config1_seq_cpu, config4_async_opt
from pipelines.common import PLATFORMS, ROOT

DEMO_DIR = "benchmarks/results/demo"
os.environ["METRICS_DIR"] = DEMO_DIR  # keep experiment results intact

sample_names = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(ROOT, "data", "sample_images", "*.jpg")))]

for platform in PLATFORMS:
    base = config1_seq_cpu.run(platform, 20)
    best = config4_async_opt.run(platform, 20)

    df1 = pd.read_csv(os.path.join(ROOT, DEMO_DIR, f"{platform}_config1_frames.csv"))
    df4 = pd.read_csv(os.path.join(ROOT, DEMO_DIR, f"{platform}_config4_frames.csv"))
    ok_cnt = int((df4["decision"] == "CAP_OK").sum())
    def_cnt = int((df4["decision"] == "NO_CAP_DEFECT").sum())

    print(f"\n=== {platform} (20 frames) ===")
    print(
        f"Config 1 (CPU-only FP32):  {base['fps']:6.1f} FPS | "
        f"E2E {base['avg_e2e_ms']:6.1f} ms | Infer {base['avg_infer_ms']:5.1f} ms | "
        f"CPU {base['cpu_util_pct']:4.1f}% | Accel {base['accel_util_pct']:4.1f}%"
    )
    print(
        f"Config 4 (Async INT8 Opt): {best['fps']:6.1f} FPS | "
        f"E2E {best['avg_e2e_ms']:6.1f} ms | Infer {best['avg_infer_ms']:5.1f} ms | "
        f"CPU {best['cpu_util_pct']:4.1f}% | Accel {best['accel_util_pct']:4.1f}% | "
        f"Speedup: {best['fps'] / base['fps']:.1f}x"
    )
    print(f"Config 4 Verdicts: {ok_cnt} CAP_OK, {def_cnt} NO_CAP_DEFECT")

    ok_ids = df4.index[(df1["decision"] == "CAP_OK") | (df4["decision"] == "CAP_OK")].tolist()
    sample_ids = sorted(set(list(range(min(4, len(df4)))) + ok_ids[:2]))
    print("Sample frame decisions:")
    for idx in sample_ids:
        fid = int(df4.loc[idx, "frame_id"])
        fname = sample_names[fid % len(sample_names)]
        print(f"  Frame {fid:2d} ({fname}): Config1={df1.loc[idx, 'decision']:13s} | Config4={df4.loc[idx, 'decision']}")
