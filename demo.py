"""Live demo: Config 1 vs. Config 4 on 20 frames for both platforms."""
import os

from pipelines import config1_seq_cpu, config4_async_opt
from pipelines.common import PLATFORMS

os.environ["METRICS_DIR"] = "benchmarks/results/demo"  # keep experiment results intact

for platform in PLATFORMS:
    base = config1_seq_cpu.run(platform, 20)
    best = config4_async_opt.run(platform, 20)
    print(f"{platform}: CPU-only {base['fps']:.1f} FPS -> optimized {best['fps']:.1f} FPS "
          f"({best['fps'] / base['fps']:.1f}x)")
