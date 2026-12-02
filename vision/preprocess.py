"""Vision preprocessing stage (Member 2 — Week 1)."""

import numpy as np


def preprocess(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Letterbox-resize a BGR image to 640x640 and format as a float32 NCHW tensor.

    Args:
        frame_bgr: Input image in BGR uint8 format with shape (H, W, 3).

    Returns:
        Tuple of (input_tensor, ratio, (pad_w, pad_h)) where input_tensor has
        shape (1, 3, 640, 640) and dtype float32 normalized to [0.0, 1.0].
    """
    raise NotImplementedError("TODO (Member 2): Implement YOLOv8 letterbox preprocessing.")
