"""Vision postprocessing stage (Member 2 — Week 1)."""

import numpy as np


def postprocess(
    raw_output: np.ndarray,
    ratio: float,
    pad: tuple[int, int],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
) -> list[dict]:
    """Decode raw YOLOv8 ONNX predictions, apply NMS, and rescale boxes.

    Args:
        raw_output: Raw model output tensor of shape (1, 4 + num_classes, 8400).
        ratio: Scale ratio returned by preprocess().
        pad: Tuple (pad_w, pad_h) returned by preprocess().
        conf_thresh: Confidence score threshold for filtering detections.
        iou_thresh: IoU threshold for Non-Max Suppression.

    Returns:
        List of detections, each formatted as:
        {"bbox": [x1, y1, x2, y2], "conf": float, "class_id": int}.
    """
    raise NotImplementedError("TODO (Member 2): Implement YOLOv8 decoding and NMS.")
