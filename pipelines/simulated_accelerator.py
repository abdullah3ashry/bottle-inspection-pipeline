"""Timing-calibrated simulated hardware accelerator (Member 3 — Week 1)."""

import numpy as np

from vision.base_accelerator import BaseAccelerator


class SimulatedAccelerator(BaseAccelerator):
    """Simulates single-chip DPU/Hailo-8 execution over ONNX Runtime."""

    def __init__(self, profile_name: str, model_path: str = "models/cap_int8.onnx") -> None:
        """Initialize the simulated accelerator for a hardware profile."""
        raise NotImplementedError("TODO (Member 3): Load profile, lock, and ONNX session.")

    def infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        """Run locked ONNX inference with calibrated H2D/infer/D2H timing delays."""
        raise NotImplementedError("TODO (Member 3): Implement timing-calibrated infer().")
