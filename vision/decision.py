"""Cap inspection decision logic (Member 2 — Week 1)."""


def decide(detections: list[dict]) -> str:
    """Determine pass/reject inspection result from decoded detections.

    Args:
        detections: List of detection dicts from postprocess().

    Returns:
        "CAP_OK" if a valid target object is detected (COCO bottle ``class_id == 39``
        for the interim ``yolov8s`` surrogate model, or the cap class ID once the
        custom model is dropped in), otherwise "NO_CAP_DEFECT".
    """
    raise NotImplementedError("TODO (Member 2): Implement cap-presence decision rule.")
