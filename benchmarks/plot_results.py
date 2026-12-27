"""Generate the five report figures from benchmarks/results/."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipelines.common import PLATFORMS, ROOT

RES = os.path.join(ROOT, "benchmarks", "results")
FIG = os.path.join(ROOT, "docs", "figures")


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name), dpi=300)
    plt.close()


def _annotate_bars(ax, fmt="{:.1f}"):
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, fontsize=8, padding=2)


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, "master_summary.csv"))

    # Fig 1: End-to-End Latency vs. Inference Latency side-by-side per platform
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
    titles = {"kv260_dpu": "AMD Kria KV260 (DPU B4096)", "rpi5_hailo8": "Raspberry Pi 5 + Hailo-8"}
    for ax, platform in zip(axes, PLATFORMS):
        sub = df[df["platform"] == platform].set_index("config")[["avg_e2e_ms", "avg_infer_ms"]]
        sub.columns = ["End-to-End Latency", "Inference Latency"]
        sub.plot.bar(ax=ax, rot=0, color=["#1f77b4", "#ff7f0e"])
        ax.set_title(titles[platform])
        ax.set_xlabel("")
        ax.set_ylabel("Latency (ms)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, sub.max().max() * 1.18)
        _annotate_bars(ax, fmt="{:.1f}")
    save("fig1_latency_comparison.png")

    # Fig 2: Throughput (FPS) scaling across Configs 1-4
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    df.pivot(index="config", columns="platform", values="fps").plot.bar(ax=ax, rot=0)
    ax.set_title("Throughput Scaling Across Configurations")
    ax.set_xlabel("")
    ax.set_ylabel("Throughput (FPS)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, df["fps"].max() * 1.16)
    _annotate_bars(ax, fmt="{:.1f}")
    save("fig2_fps_scaling.png")

    # Fig 3: Execution Gantt Chart (5 consecutive frames in Config 2 vs Config 4)
    colors = ["C0", "C1", "C2"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2))
    for ax, cfg in zip(axes, ("config2", "config4")):
        f = pd.read_csv(os.path.join(RES, f"kv260_dpu_{cfg}_frames.csv")).iloc[10:15]
        t0 = f["t_start"].min()
        for y, (_, r) in enumerate(f.iterrows()):
            start = (r.t_start - t0) * 1000
            end = (r.t_end - t0) * 1000
            pre_end = start + r.acq_ms + r.pre_ms
            inf_start = (r.t_infer_start - t0) * 1000
            inf_end = (r.t_infer_end - t0) * 1000
            post_start = end - r.post_ms
            for (a, b), col in zip(((start, pre_end), (inf_start, inf_end), (post_start, end)), colors):
                ax.barh(y, max(0.2, b - a), left=a, color=col, height=0.6)
        ax.set_title(f"KV260 {cfg}: Stage Overlap Across 5 Consecutive Frames")
        ax.set_xlabel("Relative Time (ms)")
        ax.set_ylabel("Frame Index")
        ax.set_yticks(range(len(f)))
        ax.set_yticklabels([f"F{int(fid)}" for fid in f["frame_id"]])
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    legend_handles = [
        Patch(facecolor="C0", label="Acquire + Preprocess (CPU)"),
        Patch(facecolor="C1", label="Accelerator Compute (DPU)"),
        Patch(facecolor="C2", label="Postprocess + Decision (CPU)"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper left", fontsize=8.5)
    save("fig3_gantt_overlap.png")

    # Fig 4: CPU Utilization (%), Accelerator Utilization (%), and Energy per Frame (mJ)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = (
        ("cpu_util_pct", "CPU Utilization (%)"),
        ("accel_util_pct", "Accelerator Utilization (%)"),
        ("energy_mj_per_frame", "Modeled Energy (mJ/frame)"),
    )
    for ax, (col, title) in zip(axes, panels):
        piv = df.pivot(index="config", columns="platform", values=col)
        piv.plot.bar(ax=ax, rot=0, title=title)
        ax.set_xlabel("")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, piv.max().max() * 1.18)
        _annotate_bars(ax, fmt="{:.1f}")
    save("fig4_util_energy.png")

    # Fig 5: SimPy Validation Error (%) and Queue Depth Sweep
    sim = pd.read_csv(os.path.join(RES, "simpy_results.csv")).iloc[:20]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    err_piv = df.pivot(index="config", columns="platform", values="sim_error_pct")
    err_piv.plot.bar(ax=axes[0], rot=0, title="SimPy vs. Live FPS Error (%)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Absolute Error (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylim(0, max(1.0, err_piv.max().max() * 1.25))
    _annotate_bars(axes[0], fmt="{:.2f}")

    for (p, cfg), g in sim.groupby(["platform", "config"]):
        axes[1].plot(g["queue_depth"], g["fps"], marker="o", label=f"{p} {cfg}")
    axes[1].set(title="Queue Depth Sweep (SimPy)", xlabel="Queue Depth", ylabel="Throughput (FPS)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8, loc="center right")
    save("fig5_simpy_validation_sweep.png")
    print("Figures written to docs/figures/")


if __name__ == "__main__":
    main()
