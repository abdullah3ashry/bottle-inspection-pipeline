"""Shared code for Configs 1-4.

Timing method: real image decode, preprocessing and ONNX inference run once per
image BEFORE the timed loop. Inside the loop each stage waits for its calibrated
target latency, so host (laptop) speed does not leak into the results.
Postprocess and decision run for real inside their time budget.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import onnxruntime

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.metrics_logger import MetricsLogger
from pipelines.simulated_accelerator import _precise_wait
from vision import decide, postprocess, preprocess

ROOT = _REPO_ROOT
PLATFORMS = ("kv260_dpu", "rpi5_hailo8")


def load_profile(name: str) -> dict:
    with open(os.path.join(ROOT, "config", "hardware_profiles.json"), encoding="utf-8") as f:
        return json.load(f)["profiles"][name]


def load_frames() -> list:
    """Decode and preprocess every sample image once: [(tensor, ratio, pad), ...]."""
    paths = sorted(glob.glob(os.path.join(ROOT, "data", "sample_images", "*.jpg")))
    if not paths:
        raise FileNotFoundError("No images in data/sample_images/")
    return [preprocess(cv2.imread(p)) for p in paths]


def cpu_outputs(frames: list) -> list:
    """Real FP32 outputs for the CPU-only baseline."""
    session = onnxruntime.InferenceSession(
        os.path.join(ROOT, "models", "cap_fp32.onnx"), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return [session.run(None, {name: t})[0] for t, _, _ in frames]


def acquire_and_preprocess(frames, i, lat) -> dict:
    """Stage 1: returns a work item for frame i carrying its timestamps."""
    t_acq = time.perf_counter()
    _precise_wait(lat["acquisition"] / 1000)
    t_pre = time.perf_counter()
    tensor, ratio, pad = frames[i % len(frames)]
    _precise_wait(lat["preprocess_1_core"] / 1000)
    return {"id": i, "tensor": tensor, "ratio": ratio, "pad": pad,
            "t_acq": t_acq, "t_pre": t_pre, "t_pre_end": time.perf_counter()}


def finish(item, raw, t_inf, t_inf_end, xfer_ms, lat, logger) -> None:
    """Stage 3: postprocess, decide, log."""
    t_post = time.perf_counter()
    decision = decide(postprocess(raw, item["ratio"], item["pad"]))
    budget = (lat["postprocess_1_core"] + lat["decision"]) / 1000
    _precise_wait(budget - (time.perf_counter() - t_post))
    logger.log_frame(item["id"], item["t_acq"], item["t_pre"], item["t_pre_end"], xfer_ms,
                     t_inf, t_inf_end, t_post, time.perf_counter(), decision)


def make_logger(platform, config, lat, accel_key="accel_inference_int8") -> MetricsLogger:
    logger = MetricsLogger(platform, config, os.environ.get("METRICS_DIR", "benchmarks/results"))
    logger.accel_busy_ms_per_frame = lat[accel_key] if accel_key else 0.0
    logger.cpu_cores = load_profile(platform)["cpu"]["cores"]
    logger.cpu_includes_infer = accel_key is None
    return logger


def cli(run) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PLATFORMS, default="kv260_dpu")
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(run(args.profile, args.frames), indent=2))
