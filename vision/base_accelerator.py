"""Abstract accelerator adapter interface for simulated and hardware backends."""

import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

_EXECUTOR_CREATE_LOCK = threading.Lock()


class BaseAccelerator(ABC):
    """Common interface for SimulatedAccelerator, VartDPUAccelerator, and HailoAccelerator."""

    @abstractmethod
    def infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Run inference on a preprocessed input tensor.

        Args:
            input_tensor: Preprocessed float32 tensor of shape (1, 3, 640, 640).

        Returns:
            A tuple ``(raw_output, timing_dict)`` where:
                - ``raw_output`` is the raw YOLO26n prediction tensor as a NumPy array
                  of shape ``(1, 300, 6)`` with rows ``[x1, y1, x2, y2, conf, class_id]``
                  (NMS-free, coordinates in the 640x640 letterboxed input space).
                - ``timing_dict`` contains timing metrics in milliseconds:
                  ``h2d_ms``, ``infer_ms``, ``d2h_ms``, and ``total_accel_ms``.
        """

    def infer_async(self, input_tensor: np.ndarray) -> "Future[tuple[np.ndarray, dict[str, float]]]":
        """Submit inference without blocking the caller (used by Config 4).

        The default implementation runs :meth:`infer` on a single background
        worker thread owned by this accelerator, so submissions are executed in
        FIFO order (one physical accelerator). Hardware backends with native
        async APIs (VART ``execute_async``, HailoRT async streams) should
        override this method.

        Args:
            input_tensor: Preprocessed float32 tensor of shape (1, 3, 640, 640).

        Returns:
            A ``concurrent.futures.Future`` whose ``result()`` is the same
            ``(raw_output, timing_dict)`` tuple returned by :meth:`infer`.
        """
        with _EXECUTOR_CREATE_LOCK:
            executor = self.__dict__.get("_async_executor")
            if executor is None:
                executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="accel-async")
                self.__dict__["_async_executor"] = executor
        return executor.submit(self.infer, input_tensor)

    def close(self) -> None:
        """Release the background worker used by :meth:`infer_async` (if any)."""
        executor = self.__dict__.pop("_async_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
