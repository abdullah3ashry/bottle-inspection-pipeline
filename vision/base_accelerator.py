"""Abstract accelerator adapter interface for simulated and hardware backends."""

from abc import ABC, abstractmethod
import numpy as np


class BaseAccelerator(ABC):
    """Common interface for SimulatedAccelerator, VartDPUAccelerator, and HailoAccelerator."""

    @abstractmethod
    def infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Run inference on a preprocessed input tensor.

        Args:
            input_tensor: Preprocessed float32 tensor of shape (1, 3, 640, 640).

        Returns:
            A tuple ``(raw_output, timing_dict)`` where:
                - ``raw_output`` is the raw YOLOv8 prediction tensor as a NumPy array
                  (e.g., shape ``(1, 4 + num_classes, 8400)``).
                - ``timing_dict`` contains timing metrics in milliseconds, including
                  ``h2d_transfer_ms``, ``inference_ms``, ``d2h_transfer_ms``, and
                  ``total_accel_ms``.
        """
        pass
