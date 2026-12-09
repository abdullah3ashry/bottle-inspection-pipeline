"""Cap inspection decision logic (Member 2 — Week 1)."""

CAP_MISSING = 0  # class 0: cap_missing -> REJECT
CAP_OK = 1       # class 1: cap_ok      -> PASS


def decide(detections: list[dict]) -> str:
    """Determine the pass/reject inspection result for one frame.

    Rules (a frame can contain several cans):
        * Any detection with ``class_id == 0`` (``cap_missing``) -> ``"NO_CAP_DEFECT"`` (REJECT).
        * Otherwise, at least one ``class_id == 1`` (``cap_ok``) -> ``"CAP_OK"`` (PASS).
        * No detections at all -> ``"NO_CAP_DEFECT"`` (REJECT, fail-safe).

    Args:
        detections: List of detection dicts from ``postprocess()``.

    Returns:
        ``"CAP_OK"`` or ``"NO_CAP_DEFECT"``.
    """
    raise NotImplementedError("TODO (Member 2): Implement cap-presence decision rule.")
