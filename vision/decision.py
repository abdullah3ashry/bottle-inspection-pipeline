"""Cap inspection decision logic (Member 2 — Week 1)."""


def decide(detections: list[dict]) -> str:
    """Determine pass/reject inspection result from decoded detections.

    Args:
        detections: List of detection dicts from postprocess().

    Returns:
        "CAP_OK" if a valid cap is detected, otherwise "NO_CAP_DEFECT".
    """
    raise NotImplementedError("TODO (Member 2): Implement cap-presence decision rule.")
