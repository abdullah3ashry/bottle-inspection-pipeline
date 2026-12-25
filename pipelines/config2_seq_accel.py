"""Config 2: sequential CPU + accelerator (one frame at a time)."""
import time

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
        t0 = time.perf_counter()
        raw, tm = accel.infer(item["tensor"])
        c.finish(item, raw, t0, time.perf_counter(), tm["h2d_ms"] + tm["d2h_ms"], lat, logger)
    return logger.save()


if __name__ == "__main__":
    c.cli(run)
