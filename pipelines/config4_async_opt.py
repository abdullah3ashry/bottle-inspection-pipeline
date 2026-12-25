"""Config 4: parallel preprocessing + async, double-buffered accelerator.

Assumption: the board can transfer frame N+1 while it computes frame N.
The bus is modeled as half-duplex (one transfer at a time).
"""
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from pipelines import common as c
from pipelines.simulated_accelerator import SimulatedAccelerator, _precise_wait


class DoubleBufferedAccelerator(SimulatedAccelerator):
    """Separate locks for the bus and the compute unit, two frames in flight."""

    def __init__(self, profile_name: str) -> None:
        super().__init__(profile_name)
        self._bus, self._compute = threading.Lock(), threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2)

    def infer(self, input_tensor):
        t0 = time.perf_counter()
        raw = self._cached_output(input_tensor)
        for lock, ms in ((self._bus, self.h2d_ms), (self._compute, self.infer_ms),
                         (self._bus, self.d2h_ms)):
            with lock:
                _precise_wait(ms / 1000)
        return raw, {"h2d_ms": self.h2d_ms, "infer_ms": self.infer_ms, "d2h_ms": self.d2h_ms,
                     "total_accel_ms": (time.perf_counter() - t0) * 1000}

    def infer_async(self, input_tensor):
        return self._pool.submit(self.infer, input_tensor)

    def close(self):
        self._pool.shutdown(wait=True)


def run(profile: str = "kv260_dpu", num_frames: int = 100, workers: int = 2) -> dict:
    lat = c.load_profile(profile)["stage_latencies_ms"]
    frames = c.load_frames()
    accel = DoubleBufferedAccelerator(profile)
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
            inflight.put((item, time.perf_counter(), accel.infer_async(item["tensor"])))
        inflight.put(None)

    threads = [threading.Thread(target=f, daemon=True) for f in (producer, submitter)]
    for t in threads:
        t.start()
    while (msg := inflight.get()) is not None:
        item, t0, fut = msg
        raw, tm = fut.result()
        c.finish(item, raw, t0, time.perf_counter(), tm["h2d_ms"] + tm["d2h_ms"], lat, logger)
    for t in threads:
        t.join()
    pool.shutdown()
    accel.close()
    return logger.save()


if __name__ == "__main__":
    c.cli(run)
