"""Generate the five report figures from benchmarks/results/."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pipelines.common import PLATFORMS, ROOT

RES = os.path.join(ROOT, "benchmarks", "results")
FIG = os.path.join(ROOT, "docs", "figures")


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), dpi=300)
    plt.close()


def bars(df, column, ylabel, name):
    df.pivot(index="config", columns="platform", values=column).plot.bar(rot=0)
    plt.ylabel(ylabel)
    save(name)


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, "master_summary.csv"))
    bars(df, "avg_e2e_ms", "End-to-end latency (ms)", "fig1_latency_comparison.png")
    bars(df, "fps", "Throughput (FPS)", "fig2_fps_scaling.png")

    colors = ["C0", "C1", "C2"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    for ax, cfg in zip(axes, ("config2", "config4")):
        f = pd.read_csv(os.path.join(RES, f"kv260_dpu_{cfg}_frames.csv")).iloc[10:15]
        t0 = f["t_start"].min()
        for y, (_, r) in enumerate(f.iterrows()):
            start = (r.t_start - t0) * 1000
            end = (r.t_end - t0) * 1000
            pre_end = start + r.acq_ms + r.pre_ms
            post_start = end - r.post_ms
            for (a, b), col in zip(((start, pre_end), (post_start - r.infer_ms, post_start),
                                    (post_start, end)), colors):
                ax.barh(y, b - a, left=a, color=col)
        ax.set_title(f"KV260 {cfg}: blue=acquire+pre, orange=accelerator (incl. wait), green=post")
        ax.set_xlabel("ms")
        ax.set_ylabel("frame")
    save("fig3_gantt_overlap.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, title in zip(axes, ("accel_util_pct", "energy_mj_per_frame"),
                              ("Accelerator utilization (%)", "Modeled energy (mJ/frame)")):
        df.pivot(index="config", columns="platform", values=col).plot.bar(ax=ax, rot=0, title=title)
    save("fig4_util_energy.png")

    sim = pd.read_csv(os.path.join(RES, "simpy_results.csv")).iloc[:20]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df.pivot(index="config", columns="platform", values="sim_error_pct").plot.bar(
        ax=axes[0], rot=0, title="SimPy vs. live FPS error (%)")
    for (p, cfg), g in sim.groupby(["platform", "config"]):
        axes[1].plot(g["queue_depth"], g["fps"], marker="o", label=f"{p} {cfg}")
    axes[1].set(title="Queue depth sweep", xlabel="queue depth", ylabel="FPS")
    axes[1].legend()
    save("fig5_simpy_validation_sweep.png")
    print("Figures written to docs/figures/")


if __name__ == "__main__":
    main()
