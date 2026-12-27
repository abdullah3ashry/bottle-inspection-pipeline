"""Config 3: three threads connected by bounded queues."""
import os
import queue
import sys
import threading

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipelines import common as c
from pipelines.simulated_accelerator import SimulatedAccelerator


def run(profile: str = "kv260_dpu", num_frames: int = 100, queue_depth: int = 4) -> dict:
    lat = c.load_profile(profile)["stage_latencies_ms"]
    frames = c.load_frames()
    accel = SimulatedAccelerator(profile)
    accel.warmup_cache(t for t, _, _ in frames)
    logger = c.make_logger(profile, "config3", lat)
    q_pre, q_post = queue.Queue(queue_depth), queue.Queue(queue_depth)

    def pre_worker():
        for i in range(num_frames):
            q_pre.put(c.acquire_and_preprocess(frames, i, lat))  # blocks when full
        q_pre.put(None)  # end-of-stream marker

    def accel_worker():
        while (item := q_pre.get()) is not None:
            raw, tm = accel.infer(item["tensor"])
            q_post.put((item, raw, tm["t_infer_start"], tm["t_infer_end"], tm["h2d_ms"] + tm["d2h_ms"]))
        q_post.put(None)

    def post_worker():
        while (msg := q_post.get()) is not None:
            c.finish(*msg, lat, logger)

    threads = [threading.Thread(target=f, daemon=True)
               for f in (pre_worker, accel_worker, post_worker)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return logger.save()


if __name__ == "__main__":
    c.cli(run)
