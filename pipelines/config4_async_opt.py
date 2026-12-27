"""Config 4: parallel preprocessing + async, double-buffered accelerator.

Assumption: the board can overlap bus transfer for frame N+1 with accelerator
compute for frame N (half-duplex bus: one transfer at a time). This hardware
concurrency assumption still needs to be verified on physical KV260 and
Raspberry Pi 5 + Hailo-8 boards.
"""
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipelines import common as c
from pipelines.simulated_accelerator import SimulatedAccelerator, _precise_wait


class DoubleBufferedAccelerator(SimulatedAccelerator):
    """Separate locks for the bus and the compute unit, two frames in flight."""

    def __init__(
        self,
        profile_name: str,
        model_path: str = "models/cap_int8.onnx",
        use_cache: bool = True,
    ) -> None:
        super().__init__(profile_name, model_path=model_path, use_cache=use_cache)
        self._bus, self._compute = threading.Lock(), threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2)

    def infer(self, input_tensor):
        if self.use_cache:
            raw = self._cached_output(input_tensor)
            with self._bus:
                t_start = time.perf_counter()
                _precise_wait(self.h2d_ms / 1000.0)
            with self._compute:
                t_infer_start = time.perf_counter()
                _precise_wait(self.infer_ms / 1000.0)
                t_infer_end = time.perf_counter()
            with self._bus:
                _precise_wait(self.d2h_ms / 1000.0)
                t_end = time.perf_counter()
        else:
            with self._bus:
                t_start = time.perf_counter()
                _precise_wait(self.h2d_ms / 1000.0)
            with self._compute:
                t_infer_start = time.perf_counter()
                raw = self._run_session(input_tensor)
                remaining_infer = (self.infer_ms / 1000.0) - (time.perf_counter() - t_infer_start)
                _precise_wait(remaining_infer)
                t_infer_end = time.perf_counter()
            with self._bus:
                _precise_wait(self.d2h_ms / 1000.0)
                t_end = time.perf_counter()

        return raw, {
            "h2d_ms": self.h2d_ms,
            "infer_ms": (t_infer_end - t_infer_start) * 1000.0,
            "d2h_ms": self.d2h_ms,
            "total_accel_ms": (t_end - t_start) * 1000.0,
            "t_infer_start": t_infer_start,
            "t_infer_end": t_infer_end,
        }

    def infer_async(self, input_tensor):
        return self._pool.submit(self.infer, input_tensor)

    def close(self):
        self._pool.shutdown(wait=True)


def run(profile: str = "kv260_dpu", num_frames: int = 100, workers: int = 2, use_cache: bool = True) -> dict:
    lat = c.load_profile(profile)["stage_latencies_ms"]
    frames = c.load_frames()
    accel = DoubleBufferedAccelerator(profile, use_cache=use_cache)
    if use_cache:
        accel.warmup_cache(t for t, _, _ in frames)
    logger = c.make_logger(profile, "config4", lat)
    pre_q, inflight = queue.Queue(4), queue.Queue(2)  # futures, kept in frame order
    pool = ThreadPoolExecutor(max_workers=workers)

    def producer():
        for i in range(num_frames):
            pre_q.put(pool.submit(c.acquire_and_preprocess, frames, i, lat))
        pre_q.put(None)

    def submitter():
        while (fut := pre_q.get()) is not None:
            item = fut.result()
            inflight.put((item, accel.infer_async(item["tensor"])))
        inflight.put(None)

    threads = [threading.Thread(target=f, daemon=True) for f in (producer, submitter)]
    for t in threads:
        t.start()
    while (msg := inflight.get()) is not None:
        item, fut = msg
        raw, tm = fut.result()
        c.finish(item, raw, tm["t_infer_start"], tm["t_infer_end"], tm["h2d_ms"] + tm["d2h_ms"], lat, logger)
    for t in threads:
        t.join()
    pool.shutdown()
    accel.close()
    return logger.save()


if __name__ == "__main__":
    c.cli(run)
