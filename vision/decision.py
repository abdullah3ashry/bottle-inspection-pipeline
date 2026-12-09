"""Cap inspection decision logic (Member 2 — Week 1)."""

CAP_MISSING = 0  # class 0: cap_missing -> REJECT ("NO_CAP_DEFECT")
CAP_OK = 1       # class 1: cap_ok      -> PASS   ("CAP_OK")


def decide(detections: list[dict]) -> str:
    """Determine the pass/reject inspection result for one frame.

    Rules (a conveyor frame may contain multiple V Cola cans):
        * Any detection with ``class_id == 0`` (``cap_missing``) -> ``"NO_CAP_DEFECT"`` (REJECT).
        * Otherwise, at least one ``class_id == 1`` (``cap_ok``) -> ``"CAP_OK"`` (PASS).
        * Empty detections (or unrecognized class IDs) -> ``"NO_CAP_DEFECT"`` (fail-safe REJECT).

    Args:
        detections: List of detection dicts produced by :func:`vision.postprocess.postprocess`.

    Returns:
        ``"CAP_OK"`` or ``"NO_CAP_DEFECT"``.
    """
    if not detections:
        return "NO_CAP_DEFECT"

    has_cap_ok = False
    for det in detections:
        cid = det["class_id"]
        if cid == CAP_MISSING:
            return "NO_CAP_DEFECT"
        if cid == CAP_OK:
            has_cap_ok = True

    return "CAP_OK" if has_cap_ok else "NO_CAP_DEFECT"


if __name__ == "__main__":
    import os
    import sys

    import cv2
    import numpy as np
    import onnxruntime as ort

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from vision.postprocess import postprocess
    from vision.preprocess import preprocess

    model_path = os.path.join(repo_root, "models", "cap_fp32.onnx")
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # Test 1: Positive frame (both cans capped -> CAP_OK)
    pos_img = cv2.imread(os.path.join(repo_root, "data", "golden", "IMG_2169.jpg"))
    t_pos, r_pos, p_pos = preprocess(pos_img)
    dets_pos = postprocess(session.run(None, {input_name: t_pos})[0], r_pos, p_pos)
    res_pos = decide(dets_pos)
    print(f"[PASS-branch test] IMG_2169.jpg -> {res_pos} ({len(dets_pos)} detections)")
    assert res_pos == "CAP_OK", f"Expected CAP_OK, got {res_pos}"

    # Test 2: Defect frame (mixed cap_ok + cap_missing -> NO_CAP_DEFECT)
    neg_img = cv2.imread(os.path.join(repo_root, "data", "golden", "IMG_1879.jpg"))
    t_neg, r_neg, p_neg = preprocess(neg_img)
    dets_neg = postprocess(session.run(None, {input_name: t_neg})[0], r_neg, p_neg)
    res_neg = decide(dets_neg)
    print(f"[REJECT-branch test] IMG_1879.jpg -> {res_neg} ({len(dets_neg)} detections)")
    assert res_neg == "NO_CAP_DEFECT", f"Expected NO_CAP_DEFECT, got {res_neg}"

    # Test 3: Blank synthetic frame (0 detections -> fail-safe NO_CAP_DEFECT)
    blank = np.full((640, 640, 3), 114, dtype=np.uint8)
    t_blk, r_blk, p_blk = preprocess(blank)
    dets_blk = postprocess(session.run(None, {input_name: t_blk})[0], r_blk, p_blk)
    res_blk = decide(dets_blk)
    print(f"[Blank fail-safe test] synthetic_gray -> {res_blk} ({len(dets_blk)} detections)")
    assert res_blk == "NO_CAP_DEFECT", f"Expected NO_CAP_DEFECT, got {res_blk}"
    print("All Week 1 vision smoke tests passed.")
