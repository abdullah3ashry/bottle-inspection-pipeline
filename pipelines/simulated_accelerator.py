"""Timing-calibrated simulated hardware accelerator (Member 3 — Week 1).

Why caching is needed
---------------------
Running the real YOLO26n ONNX model on a laptop CPU takes tens of milliseconds,
which is far longer than the calibrated accelerator budgets
(``kv260_dpu`` = 1.5 + 12.0 + 0.8 = 14.3 ms, ``rpi5_hailo8`` = 1.2 + 3.8 + 0.6 = 5.6 ms).
If the real inference ran inside the timed region, every Config 2-4 measurement
would reflect laptop CPU speed instead of the modeled hardware.

In cached mode (``use_cache=True``, the default for benchmarking) the real ONNX
output for each distinct input tensor is computed once, *outside* the timed
accelerator lock, and replayed afterwards. The timed region then holds the
single-accelerator lock for exactly the calibrated H2D + inference + D2H time.
Functional outputs are still 100% real model outputs.

In live mode (``use_cache=False``) every call runs real inference inside the
lock and pads up to the calibrated time; use it for parity tests and demos
where real per-frame inference matters more than calibrated timing.
"""

import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Iterable

import numpy as np
import onnxruntime

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vision.base_accelerator import BaseAccelerator

_CONFIG_PATH = os.path.join(_REPO_ROOT, "config", "hardware_profiles.json")

# Windows' default timer resolution is ~15.6 ms, so time.sleep() alone can
# overshoot a 5.6 ms target by a full tick. Sleep coarsely, then spin.
_SPIN_WINDOW_S = 0.002


def _precise_wait(duration_s: float) -> None:
    """Block for ``duration_s`` seconds with sub-millisecond accuracy.

    Sleeps for ``duration_s - 2 ms`` (when longer than 2 ms) and busy-waits on
    ``time.perf_counter()`` for the remainder.
    """
    if duration_s <= 0:
        return
    deadline = time.perf_counter() + duration_s
    if duration_s > _SPIN_WINDOW_S:
        time.sleep(duration_s - _SPIN_WINDOW_S)
    while time.perf_counter() < deadline:
        time.sleep(0)  # yield the GIL so other pipeline threads can run


def _resolve_path(path: str) -> str:
    """Resolve ``path`` relative to the CWD first, then to the repository root."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(_REPO_ROOT, path)


class SimulatedAccelerator(BaseAccelerator):
    """Simulates single-chip DPU/Hailo-8 execution over ONNX Runtime.

    Loads calibrated H2D / inference / D2H latencies from
    ``config/hardware_profiles.json`` and enforces a single-accelerator
    hardware lock (``threading.Lock``) so only one frame occupies the
    accelerator at a time.
    """

    def __init__(
        self,
        profile_name: str,
        model_path: str = "models/cap_int8.onnx",
        use_cache: bool = True,
    ) -> None:
        """Initialize the simulated accelerator for a hardware profile.

        Args:
            profile_name: One of ``"kv260_dpu"`` or ``"rpi5_hailo8"``.
            model_path: Path to the ONNX model (default: YOLO26n INT8 model).
            use_cache: ``True`` (default) replays cached real outputs with exact
                calibrated timing (benchmarking). ``False`` runs live ONNX
                inference on every call (parity tests / demos).

        Raises:
            ValueError: If ``profile_name`` is not in ``config/hardware_profiles.json``.
            FileNotFoundError: If the config JSON or ONNX model is missing.
        """
        if not os.path.exists(_CONFIG_PATH):
            raise FileNotFoundError(f"Hardware profile config not found: {_CONFIG_PATH}")

        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)

        profiles = config.get("profiles", {})
        if profile_name not in profiles:
            available = ", ".join(sorted(profiles.keys()))
            raise ValueError(f"Unknown profile '{profile_name}'. Available profiles: {available}")

        latencies = profiles[profile_name]["stage_latencies_ms"]

        self.profile_name = profile_name
        self.use_cache = use_cache
        self.h2d_ms = float(latencies["host_to_accel_transfer"])
        self.infer_ms = float(latencies["accel_inference_int8"])
        self.d2h_ms = float(latencies["accel_to_host_transfer"])
        self.target_s = (self.h2d_ms + self.infer_ms + self.d2h_ms) / 1000.0

        # Single physical accelerator lock (1 DPU or 1 Hailo-8 runner).
        self._lock = threading.Lock()
        # Output cache: tensor digest -> real (1, 300, 6) raw output.
        self._cache: dict[bytes, np.ndarray] = {}
        self._cache_lock = threading.Lock()
        # Pre-warmed tensors looked up by identity, so no 4.9 MB hash per timed frame.
        self._warm: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        self.model_path = _resolve_path(model_path)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.session = onnxruntime.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    # ------------------------------------------------------------------ cache
    @staticmethod
    def _tensor_key(input_tensor: np.ndarray) -> bytes:
        """Content hash of a tensor (shape + dtype + bytes)."""
        h = hashlib.blake2b(digest_size=16)
        h.update(str(input_tensor.shape).encode())
        h.update(str(input_tensor.dtype).encode())
        h.update(np.ascontiguousarray(input_tensor).data)
        return h.digest()

    def _run_session(self, input_tensor: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: input_tensor})[0]

    def _cached_output(self, input_tensor: np.ndarray) -> np.ndarray:
        """Return the real model output for ``input_tensor``, computing it once.

        Runs outside the accelerator lock so cache misses never inflate the
        calibrated accelerator timing.
        """
        warm = self._warm.get(id(input_tensor))
        if warm is not None and warm[0] is input_tensor:
            return warm[1]
        key = self._tensor_key(input_tensor)
        with self._cache_lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        output = self._run_session(input_tensor)
        with self._cache_lock:
            self._cache.setdefault(key, output)
            return self._cache[key]

    def warmup_cache(self, tensors: Iterable[np.ndarray]) -> int:
        """Pre-compute real outputs for ``tensors`` before a timed benchmark run.

        Returns:
            Number of entries in the cache afterwards.
        """
        for tensor in tensors:
            self._warm[id(tensor)] = (tensor, self._cached_output(tensor))
        return len(self._cache)

    def clear_cache(self) -> None:
        """Drop all cached outputs."""
        with self._cache_lock:
            self._cache.clear()
            self._warm.clear()

    # ------------------------------------------------------------------ infer
    def infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Run locked inference with calibrated H2D/infer/D2H timing.

        Args:
            input_tensor: Preprocessed float32 tensor of shape ``(1, 3, 640, 640)``.

        Returns:
            ``(raw_output, timing_dict)`` where ``raw_output`` is the real YOLO26n
            output of shape ``(1, 300, 6)`` and ``timing_dict`` holds
            ``h2d_ms``, ``infer_ms``, ``d2h_ms`` (calibrated) and
            ``total_accel_ms`` (measured time the accelerator lock was held).
            Each frame's timings are bound to its own output (thread-safe).
        """
        if self.use_cache:
            raw_output = self._cached_output(input_tensor)  # outside the timed lock
            with self._lock:
                t_start = time.perf_counter()
                _precise_wait(self.h2d_ms / 1000.0)
                t_infer_start = time.perf_counter()
                _precise_wait(self.infer_ms / 1000.0)
                t_infer_end = time.perf_counter()
                _precise_wait(self.d2h_ms / 1000.0)
                total_accel_ms = (time.perf_counter() - t_start) * 1000.0
        else:
            with self._lock:
                t_start = time.perf_counter()
                _precise_wait(self.h2d_ms / 1000.0)
                t_infer_start = time.perf_counter()
                raw_output = self._run_session(input_tensor)
                remaining_infer = (self.infer_ms / 1000.0) - (time.perf_counter() - t_infer_start)
                _precise_wait(remaining_infer)
                t_infer_end = time.perf_counter()
                _precise_wait(self.d2h_ms / 1000.0)
                total_accel_ms = (time.perf_counter() - t_start) * 1000.0

        timing_dict = {
            "h2d_ms": self.h2d_ms,
            "infer_ms": (t_infer_end - t_infer_start) * 1000.0,
            "d2h_ms": self.d2h_ms,
            "total_accel_ms": total_accel_ms,
            "t_infer_start": t_infer_start,
            "t_infer_end": t_infer_end,
        }
        return raw_output, timing_dict
