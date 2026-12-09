"""Reference pre- and post-processing for the V Cola cap model (2 classes).

Works for both models in the handoff:
  ../model/vcola_caps_gray.onnx        YOLO26n (main)     output [1, 300, 6], no NMS needed
  ../fallback/vcola_caps_gray_v8.onnx  YOLOv8n (fallback) output [1, 6, 8400], needs NMS (done here)

Only numpy + OpenCV, no Ultralytics. This is the exact recipe for anyone who writes their own
pipeline (Raspberry Pi in C++, the FPGA golden model, ...).

Try it on one photo:
  python preprocess.py ../model/vcola_caps_gray.onnx ../golden/photos/<name>.jpg
"""
import sys

import cv2
import numpy as np

SIZE = 640                      # the model input is SIZE x SIZE pixels
PAD = 114                       # gray value used for the padding
CONF = 0.5                      # keep boxes the model is at least this sure about
NAMES = ["cap_missing", "cap_ok"]   # class id -> name (0, 1)
BAD = {"cap_missing"}           # a can with this class is rejected


def to_gray(bgr):
    """Camera frame (BGR, as OpenCV reads it) -> one gray plane.
    Standard weights: gray = 0.299 R + 0.587 G + 0.114 B (the training photos used the same)."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def letterbox(gray, size=SIZE):
    """Shrink so the long side is `size`, keep the shape, pad the rest with gray 114.
    Same maths as Ultralytics. Returns the padded image, the scale r and the padding (left, top)."""
    h, w = gray.shape
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        gray = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    out = cv2.copyMakeBorder(gray, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD)
    return out, r, (left, top)


def to_tensor(gray640):
    """640x640 uint8 gray -> float32 [1, 3, 640, 640] with values 0..1.
    The model has 3 input channels; all three get the same gray plane."""
    x = gray640.astype(np.float32) / 255.0
    return np.ascontiguousarray(np.broadcast_to(x, (1, 3) + x.shape))


def decode(out, conf=CONF, iou=0.7):
    """Model output -> list of (class_id, score, [x1, y1, x2, y2]) in 640x640 pixels.
    Works for the NMS-free output [1, 300, 6] (YOLO26n, no extra step needed)
    and for the raw output [1, 4 + classes, 8400] (YOLOv8n, needs NMS, done here)."""
    out = np.asarray(out)[0]
    if out.shape[-1] == 6:                      # rows: x1, y1, x2, y2, score, class
        return [(int(c), float(s), [float(v) for v in b]) for *b, s, c in out if s >= conf]
    p = out.T                                   # 8400 rows: cx, cy, w, h, one score per class
    scores, cls = p[:, 4:].max(1), p[:, 4:].argmax(1)
    keep = scores >= conf
    p, scores, cls = p[keep], scores[keep], cls[keep]
    xyxy = np.c_[p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2]
    idx = cv2.dnn.NMSBoxes([[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in xyxy.tolist()],
                           scores.tolist(), conf, iou)
    return [(int(cls[i]), float(scores[i]), xyxy[i].tolist()) for i in np.array(idx, dtype=int).flatten()]


def to_original(box, r, pad):
    """A box in 640x640 pixels -> the same box in the original photo's pixels."""
    left, top = pad
    return [(box[0] - left) / r, (box[1] - top) / r, (box[2] - left) / r, (box[3] - top) / r]


if __name__ == "__main__":
    import onnxruntime as ort

    sess = ort.InferenceSession(sys.argv[1])
    g640, r, pad = letterbox(to_gray(cv2.imread(sys.argv[2])))
    dets = decode(sess.run(None, {sess.get_inputs()[0].name: to_tensor(g640)})[0])
    for c, s, b in dets:
        print(f"{NAMES[c]:12s} {s:.0%}  box in the photo: {[round(v) for v in to_original(b, r, pad)]}")
    print("REJECT" if any(NAMES[c] in BAD for c, _, _ in dets) else "PASS")
