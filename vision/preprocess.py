"""Vision preprocessing stage (Member 2 — Week 1).

Implements the 4-step grayscale contract for the 2-class V Cola YOLO26n model,
matching ``docs/reference_preprocess.py`` and the training pipeline used to
produce ``data/golden/expected_outputs.json``.
"""

import cv2
import numpy as np

INPUT_SIZE = 640
PAD_VALUE = 114


def preprocess(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Convert a BGR camera frame into the YOLO26n ``(1, 3, 640, 640)`` input tensor.

    Steps:
        1. BGR -> single-channel luminance grayscale
           (``0.299 R + 0.587 G + 0.114 B`` via ``cv2.COLOR_BGR2GRAY``).
        2. Aspect-ratio-preserving letterbox resize to ``640x640`` using
           ``cv2.INTER_LINEAR`` and Ultralytics' exact ``round(d +/- 0.1)``
           border rounding with gray pad value ``114``.
        3. Normalize uint8 ``[0, 255]`` -> ``float32`` ``[0.0, 1.0]``.
        4. Replicate the single gray plane across all 3 channels into a
           C-contiguous tensor of shape ``(1, 3, 640, 640)``.

    Args:
        frame_bgr: Input image in BGR uint8 format with shape ``(H, W, 3)``.

    Returns:
        Tuple ``(input_tensor, ratio, (pad_w, pad_h))`` where:
            - ``input_tensor`` has shape ``(1, 3, 640, 640)`` and dtype ``np.float32``.
            - ``ratio`` is the isotropic scale factor ``min(640 / H, 640 / W)``.
            - ``(pad_w, pad_h)`` is the ``(left, top)`` integer pixel padding.

    Raises:
        ValueError: If ``frame_bgr`` is ``None``, empty, or not a 3-channel BGR image.
    """
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        raise ValueError("frame_bgr must be a non-empty numpy.ndarray.")
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel BGR image of shape (H, W, 3), got {frame_bgr.shape}."
        )

    # Step 1: BGR -> single-channel grayscale (0.299 R + 0.587 G + 0.114 B)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # Step 2: Letterbox to 640x640 with Ultralytics' +/- 0.1 rounding
    h, w = gray.shape
    ratio = min(INPUT_SIZE / h, INPUT_SIZE / w)
    new_w, new_h = round(w * ratio), round(h * ratio)
    if (new_w, new_h) != (w, h):
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = (INPUT_SIZE - new_w) / 2.0
    dh = (INPUT_SIZE - new_h) / 2.0
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    gray_640 = cv2.copyMakeBorder(
        gray, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_VALUE
    )

    # Step 3 & 4: Normalize to float32 [0, 1] and replicate across 3 channels
    norm = gray_640.astype(np.float32) / 255.0
    input_tensor = np.ascontiguousarray(
        np.broadcast_to(norm, (1, 3, INPUT_SIZE, INPUT_SIZE))
    )
    return input_tensor, float(ratio), (int(left), int(top))
