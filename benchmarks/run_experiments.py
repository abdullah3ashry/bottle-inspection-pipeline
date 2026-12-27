"""Run Configs 1-4 (3 trials each) and SimPy on both platforms."""
import os
import sys

import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipelines import (config1_seq_cpu, config2_seq_accel, config3_pipelined,
                       config4_async_opt)
from pipelines.common import PLATFORMS, ROOT
from simulator.architecture_sim import run_simulation, sweep

CONFIGS = (config1_seq_cpu, config2_seq_accel, config3_pipelined, config4_async_opt)


def main(trials: int = 3, frames: int = 100) -> None:
    out = os.path.join(ROOT, "benchmarks", "results")
    os.makedirs(out, exist_ok=True)
    rows = []
    for platform in PLATFORMS:
        for n, module in enumerate(CONFIGS, 1):
            runs = pd.DataFrame([module.run(platform, frames) for _ in range(trials)])
            row = runs.mean(numeric_only=True).to_dict()
            sim = run_simulation(platform, n, frames)
            row.update(platform=platform, config=f"config{n}", sim_fps=sim["fps"],
                       sim_e2e_ms=sim["avg_e2e_ms"],
                       sim_cpu_util_pct=sim["cpu_util_pct"],
                       sim_error_pct=100 * abs(sim["fps"] - row["fps"]) / row["fps"],
                       energy_mj_per_frame=sim["energy_mj_per_frame"])
            rows.append(row)
            print(f"done {platform} config{n}: {row['fps']:.1f} FPS")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "master_summary.csv"), index=False)
    sweep().to_csv(os.path.join(out, "simpy_results.csv"), index=False)
    cols = ["platform", "config", "fps", "sim_fps", "sim_error_pct", "avg_e2e_ms",
            "avg_infer_ms", "cpu_util_pct", "accel_util_pct", "energy_mj_per_frame"]
    print(df[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
