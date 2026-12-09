"""Vision postprocessing stage (Member 2 — Week 1).

YOLO26n is end-to-end (NMS-free): the one-to-one head already emits at most
300 final detections, so no ``cv2.dnn.NMSBoxes`` step is needed.
"""

import numpy as np


def postprocess(
    raw_output: np.ndarray,
    ratio: float,
    pad: tuple[int, int],
    conf_thresh: float = 0.5,
) -> list[dict]:
    """Filter NMS-free YOLO26n detections and map boxes back to the original image.

    Steps:
        1. Take ``raw_output[0]`` -> shape ``(300, 6)``; each row is
           ``[x1, y1, x2, y2, conf, class_id]`` in 640x640 letterboxed pixels.
        2. Keep rows with ``conf >= conf_thresh`` (vectorized NumPy mask; no NMS).
        3. Undo the letterbox: ``x = (x - pad_w) / ratio``, ``y = (y - pad_h) / ratio``.
        4. Return one dict per kept row.

    Args:
        raw_output: Raw model output tensor of shape ``(1, 300, 6)``.
        ratio: Scale ratio returned by ``preprocess()``.
        pad: Tuple ``(pad_w, pad_h)`` returned by ``preprocess()``.
        conf_thresh: Confidence threshold (default ``0.5``, matching the model handoff).

    Returns:
        List of detections, each formatted as
        ``{"bbox": [x1, y1, x2, y2], "conf": float, "class_id": int}``
        where ``class_id`` is ``0`` (cap_missing) or ``1`` (cap_ok).
    """
    raise NotImplementedError("TODO (Member 2): Implement NMS-free YOLO26n decoding.")
