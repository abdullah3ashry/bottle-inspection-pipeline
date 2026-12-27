"""Per-frame metrics logging and summary aggregation utility."""
import json
import os
import threading

import numpy as np
import pandas as pd
import psutil

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class MetricsLogger:
    """Logs per-frame stage timestamps, memory RSS, utilization, and summary JSON/CSV."""

    def __init__(self, platform: str, config_name: str, output_dir: str = "benchmarks/results") -> None:
        self.platform, self.config_name = platform, config_name
        self.output_dir = output_dir if os.path.isabs(output_dir) else os.path.join(_ROOT, output_dir)
        self.records: list[dict] = []
        self.accel_busy_ms_per_frame = 0.0
        self.cpu_cores: int = 4
        self.cpu_includes_infer: bool = False
        self.peak_mem_mb = 0.0
        self._process = psutil.Process()
        self._lock = threading.Lock()

    def log_frame(self, frame_id: int, t_acq_start: float, t_pre_start: float, t_pre_end: float,
                  t_xfer_ms: float, t_infer_start: float, t_infer_end: float,
                  t_post_start: float, t_post_end: float, decision: str) -> None:
        """Times are perf_counter() seconds, except t_xfer_ms."""
        mem = self._process.memory_info().rss / (1024 * 1024)
        with self._lock:
            self.peak_mem_mb = max(self.peak_mem_mb, mem)
            self.records.append({
                "frame_id": frame_id, "t_start": t_acq_start, "t_end": t_post_end,
                "t_infer_start": t_infer_start, "t_infer_end": t_infer_end,
                "acq_ms": (t_pre_start - t_acq_start) * 1000,
                "pre_ms": (t_pre_end - t_pre_start) * 1000,
                "xfer_ms": t_xfer_ms,
                "infer_ms": (t_infer_end - t_infer_start) * 1000,
                "post_ms": (t_post_end - t_post_start) * 1000,
                "e2e_ms": (t_post_end - t_acq_start) * 1000,
                "decision": decision})

    def save(self) -> dict:
        """Write per-frame CSV and summary JSON; return the summary."""
        if not self.records:
            raise ValueError("No frames logged.")
        os.makedirs(self.output_dir, exist_ok=True)
        df = pd.DataFrame(self.records).sort_values("frame_id")
        total_s = df["t_end"].max() - df["t_start"].min()
        cpu_busy_ms = float(df["acq_ms"].sum() + df["pre_ms"].sum() + df["post_ms"].sum()) + (
            float(df["infer_ms"].sum()) if self.cpu_includes_infer else 0.0
        )
        summary = {
            "platform": self.platform, "config": self.config_name, "frames": len(df),
            "fps": len(df) / total_s,
            "avg_e2e_ms": df["e2e_ms"].mean(),
            "p95_e2e_ms": float(np.percentile(df["e2e_ms"], 95)),
            "avg_infer_ms": df["infer_ms"].mean(),
            "avg_xfer_ms": df["xfer_ms"].mean(),
            "cpu_util_pct": 100.0 * cpu_busy_ms / (self.cpu_cores * total_s * 1000.0),
            "accel_util_pct": 100 * self.accel_busy_ms_per_frame * len(df) / (total_s * 1000),
            "peak_mem_mb": self.peak_mem_mb}
        stem = os.path.join(self.output_dir, f"{self.platform}_{self.config_name}")
        df.to_csv(stem + "_frames.csv", index=False)
        with open(stem + "_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary
