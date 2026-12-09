"""Vision postprocessing stage (Member 2 — Week 1).

YOLO26n uses an end-to-end one-to-one detection head (NMS-free): the ONNX graph
emits at most 300 already-decoded candidate boxes ``(1, 300, 6)`` formatted as
``[x1, y1, x2, y2, conf, class_id]`` in ``640x640`` letterboxed coordinates,
so no ``cv2.dnn.NMSBoxes`` pass is required.
"""

import numpy as np


def postprocess(
    raw_output: np.ndarray,
    ratio: float,
    pad: tuple[int, int],
    conf_thresh: float = 0.5,
) -> list[dict]:
    """Filter NMS-free YOLO26n detections and rescale boxes to original image pixels.

    Args:
        raw_output: Raw model output tensor of shape ``(1, 300, 6)`` (or ``(300, 6)``)
            with columns ``[x1, y1, x2, y2, conf, class_id]`` in ``640x640`` space.
        ratio: Scale ratio returned by :func:`vision.preprocess.preprocess`.
        pad: Tuple ``(pad_w, pad_h)`` (left, top padding) from :func:`preprocess`.
        conf_thresh: Minimum confidence threshold (default ``0.5``).

    Returns:
        List of detection dicts formatted as:
        ``{"bbox": [x1, y1, x2, y2], "conf": float, "class_id": int}``
        where ``class_id`` is ``0`` (``cap_missing``) or ``1`` (``cap_ok``).

    Raises:
        ValueError: If ``raw_output`` does not end with 6 columns or ``ratio <= 0``.
    """
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}.")

    arr = np.asarray(raw_output)
    if arr.ndim == 3:
        rows = arr[0]
    elif arr.ndim == 2:
        rows = arr
    else:
        raise ValueError(
            f"Expected raw_output with shape (1, N, 6) or (N, 6), got {arr.shape}."
        )

    if rows.shape[-1] != 6:
        raise ValueError(
            f"Expected NMS-free YOLO26n rows of width 6 [x1,y1,x2,y2,conf,cls], got {rows.shape}."
        )

    # Vectorized confidence filter (no Python loop over all 300 slots, no NMS)
    keep = rows[:, 4] >= conf_thresh
    kept = rows[keep]
    if kept.shape[0] == 0:
        return []

    pad_w, pad_h = pad
    inv_ratio = 1.0 / float(ratio)

    # Vectorized unpad + rescale from 640x640 letterbox pixels to original image pixels
    boxes = kept[:, :4].astype(np.float64, copy=True)
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) * inv_ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) * inv_ratio

    confs = kept[:, 4]
    class_ids = kept[:, 5].astype(np.int64)

    return [
        {
            "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
            "conf": float(c),
            "class_id": int(cid),
        }
        for b, c, cid in zip(boxes, confs, class_ids)
    ]
