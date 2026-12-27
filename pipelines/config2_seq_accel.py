"""Config 2: sequential CPU + accelerator (one frame at a time)."""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipelines import common as c
from pipelines.simulated_accelerator import SimulatedAccelerator


def run(profile: str = "kv260_dpu", num_frames: int = 100) -> dict:
    lat = c.load_profile(profile)["stage_latencies_ms"]
    frames = c.load_frames()
    accel = SimulatedAccelerator(profile)
    accel.warmup_cache(t for t, _, _ in frames)
    logger = c.make_logger(profile, "config2", lat)
    for i in range(num_frames):
        item = c.acquire_and_preprocess(frames, i, lat)
        raw, tm = accel.infer(item["tensor"])
        c.finish(item, raw, tm["t_infer_start"], tm["t_infer_end"], tm["h2d_ms"] + tm["d2h_ms"], lat, logger)
    return logger.save()


if __name__ == "__main__":
    c.cli(run)
