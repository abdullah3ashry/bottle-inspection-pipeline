"""Config 1: sequential CPU-only baseline (FP32)."""
import time

from pipelines import common as c


def run(profile: str = "kv260_dpu", num_frames: int = 100) -> dict:
    lat = c.load_profile(profile)["stage_latencies_ms"]
    frames = c.load_frames()
    outputs = c.cpu_outputs(frames)
    logger = c.make_logger(profile, "config1", lat, accel_key=None)
    for i in range(num_frames):
        item = c.acquire_and_preprocess(frames, i, lat)
        t0 = time.perf_counter()
        c._precise_wait(lat["cpu_only_inference_fp32"] / 1000)
        c.finish(item, outputs[i % len(frames)], t0, time.perf_counter(), 0.0, lat, logger)
    return logger.save()


if __name__ == "__main__":
    c.cli(run)
