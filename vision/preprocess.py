"""Vision preprocessing stage (Member 2 — Week 1).

Contract for the 2-class grayscale V Cola YOLO26n model (see
``docs/reference_preprocess.py`` for the reference implementation used to
produce ``data/golden/expected_outputs.json``).
"""

import numpy as np

INPUT_SIZE = 640
PAD_VALUE = 114


def preprocess(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Convert a BGR camera frame into the YOLO26n input tensor.

    Steps (must match the training pipeline exactly):
        1. BGR -> grayscale using ``gray = 0.299 R + 0.587 G + 0.114 B``
           (``cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)``).
        2. Letterbox to ``640x640``: ``ratio = min(640 / h, 640 / w)``, resize to
           ``(round(w * ratio), round(h * ratio))`` with ``cv2.INTER_LINEAR``,
           then pad symmetrically with gray value ``114``.
        3. Normalize: ``float32`` and divide by ``255.0``.
        4. Replicate the single gray plane into 3 channels -> shape ``(1, 3, 640, 640)``.

    Args:
        frame_bgr: Input image in BGR uint8 format with shape (H, W, 3).

    Returns:
        Tuple of ``(input_tensor, ratio, (pad_w, pad_h))`` where ``input_tensor``
        has shape ``(1, 3, 640, 640)`` and dtype ``float32`` in ``[0.0, 1.0]``,
        ``ratio`` is the resize scale, and ``(pad_w, pad_h)`` is the left/top
        padding in pixels.
    """
    raise NotImplementedError("TODO (Member 2): Implement grayscale letterbox preprocessing.")
