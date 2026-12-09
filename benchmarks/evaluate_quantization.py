"""Reproducible FP32 vs. INT8 quantization accuracy & stage-timing evaluator (Member 2 — Week 2).

Evaluates ``models/cap_fp32.onnx`` and ``models/cap_int8.onnx`` (Static PTQ QDQ) across all 62
labeled V Cola images in ``data/sample_images/`` against ``data/sample_labels.json``,
saves 5 side-by-side FP32-vs-INT8 annotated images in ``docs/samples/``, and
exports raw metrics JSON to ``benchmarks/results/quantization_metrics.json``.

Usage:
    python benchmarks/evaluate_quantization.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vision import CAP_MISSING, CAP_OK, decide, postprocess, preprocess

CLASS_NAMES = {CAP_MISSING: "cap_missing", CAP_OK: "cap_ok"}
CONF_OPERATING = 0.50
CONF_MAP_CURVE = 0.001
IOU_THRESH = 0.50


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two ``[x1, y1, x2, y2]`` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_ap101(tp_flags: list[int], fp_flags: list[int], n_gt: int) -> float:
    """Compute 101-point COCO/Ultralytics interpolated Average Precision."""
    if n_gt == 0 or not tp_flags:
        return 0.0
    tp_cum = np.cumsum(np.asarray(tp_flags, dtype=np.float64))
    fp_cum = np.cumsum(np.asarray(fp_flags, dtype=np.float64))
    recalls = tp_cum / float(n_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    # Monotonic precision envelope
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    recall_points = np.linspace(0.0, 1.0, 101)
    interp_prec = [float(np.max(mpre[mrec >= r])) if np.any(mrec >= r) else 0.0 for r in recall_points]
    return float(np.mean(interp_prec))


def evaluate_model(
    model_path: str,
    image_names: list[str],
    labels_meta: dict[str, Any],
) -> dict[str, Any]:
    """Run one ONNX model across all images and compute accuracy + timing metrics."""
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Warmup (3 iterations on first image so cold-start allocation does not skew timings)
    first_img = cv2.imread(os.path.join(_REPO_ROOT, "data", "sample_images", image_names[0]))
    for _ in range(3):
        t0, r0, p0 = preprocess(first_img)
        raw0 = sess.run(None, {in_name: t0})[0]
        d0 = postprocess(raw0, r0, p0, conf_thresh=CONF_OPERATING)
        _ = decide(d0)

    t_acq_ms, t_pre_ms, t_inf_ms, t_post_ms, t_dec_ms = [], [], [], [], []
    per_image_preds: dict[str, dict[str, Any]] = {}

    # For operating-point (conf >= 0.50) counts and full PR curve (conf >= 0.001)
    op_counts = {cid: {"tp": 0, "fp": 0, "fn": 0, "gt": 0} for cid in CLASS_NAMES}
    pr_records: dict[int, list[tuple[float, int, int]]] = {cid: [] for cid in CLASS_NAMES}

    # Frame-level pass/reject tracking (defect = NO_CAP_DEFECT, ok = CAP_OK)
    frame_cm = {"tp_defect": 0, "tn_ok": 0, "fp_false_reject": 0, "fn_escaped_defect": 0}
    mismatched_frames: list[dict[str, Any]] = []

    for fname in image_names:
        img_path = os.path.join(_REPO_ROOT, "data", "sample_images", fname)

        ta0 = time.perf_counter()
        frame_bgr = cv2.imread(img_path)
        ta1 = time.perf_counter()

        tp0 = time.perf_counter()
        tensor, ratio, pad = preprocess(frame_bgr)
        tp1 = time.perf_counter()

        ti0 = time.perf_counter()
        raw_out = sess.run(None, {in_name: tensor})[0]
        ti1 = time.perf_counter()

        tpo0 = time.perf_counter()
        dets_op = postprocess(raw_out, ratio, pad, conf_thresh=CONF_OPERATING)
        tpo1 = time.perf_counter()

        td0 = time.perf_counter()
        pred_decision = decide(dets_op)
        td1 = time.perf_counter()

        t_acq_ms.append((ta1 - ta0) * 1000.0)
        t_pre_ms.append((tp1 - tp0) * 1000.0)
        t_inf_ms.append((ti1 - ti0) * 1000.0)
        t_post_ms.append((tpo1 - tpo0) * 1000.0)
        t_dec_ms.append((td1 - td0) * 1000.0)

        gt_entry = labels_meta["images"][fname]
        gt_objs = gt_entry["objects"]
        exp_decision = gt_entry["expected_decision"]

        if exp_decision == "NO_CAP_DEFECT" and pred_decision == "NO_CAP_DEFECT":
            frame_cm["tp_defect"] += 1
        elif exp_decision == "CAP_OK" and pred_decision == "CAP_OK":
            frame_cm["tn_ok"] += 1
        elif exp_decision == "CAP_OK" and pred_decision == "NO_CAP_DEFECT":
            frame_cm["fp_false_reject"] += 1
            mismatched_frames.append({"image": fname, "expected": exp_decision, "predicted": pred_decision})
        else:
            frame_cm["fn_escaped_defect"] += 1
            mismatched_frames.append({"image": fname, "expected": exp_decision, "predicted": pred_decision})

        # Operating-point greedy matching per class (conf >= 0.50, IoU >= 0.50)
        for cid in CLASS_NAMES:
            gt_boxes = [o["bbox_xyxy"] for o in gt_objs if o["class_id"] == cid]
            op_counts[cid]["gt"] += len(gt_boxes)
            preds_c = sorted(
                [d for d in dets_op if d["class_id"] == cid],
                key=lambda d: d["conf"],
                reverse=True,
            )
            matched_gt = set()
            for p in preds_c:
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(gt_boxes):
                    if j in matched_gt:
                        continue
                    iou = box_iou(p["bbox"], gb)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= IOU_THRESH and best_j >= 0:
                    matched_gt.add(best_j)
                    op_counts[cid]["tp"] += 1
                else:
                    op_counts[cid]["fp"] += 1
            op_counts[cid]["fn"] += len(gt_boxes) - len(matched_gt)

        # Full PR-curve greedy matching per class (conf >= 0.001, IoU >= 0.50)
        dets_curve = postprocess(raw_out, ratio, pad, conf_thresh=CONF_MAP_CURVE)
        for cid in CLASS_NAMES:
            gt_boxes = [o["bbox_xyxy"] for o in gt_objs if o["class_id"] == cid]
            preds_c = sorted(
                [d for d in dets_curve if d["class_id"] == cid],
                key=lambda d: d["conf"],
                reverse=True,
            )
            matched_gt = set()
            for p in preds_c:
                best_iou, best_j = 0.0, -1
                for j, gb in enumerate(gt_boxes):
                    if j in matched_gt:
                        continue
                    iou = box_iou(p["bbox"], gb)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= IOU_THRESH and best_j >= 0:
                    matched_gt.add(best_j)
                    pr_records[cid].append((p["conf"], 1, 0))
                else:
                    pr_records[cid].append((p["conf"], 0, 1))

        per_image_preds[fname] = {
            "detections": dets_op,
            "decision": pred_decision,
            "expected_decision": exp_decision,
        }

    # Aggregate per-class and overall detection metrics
    per_class_metrics: dict[str, Any] = {}
    ap50_list = []
    tot_tp = tot_fp = tot_fn = tot_gt = 0
    for cid, cname in CLASS_NAMES.items():
        tp = op_counts[cid]["tp"]
        fp = op_counts[cid]["fp"]
        fn = op_counts[cid]["fn"]
        gt = op_counts[cid]["gt"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        tot_gt += gt
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        recs_sorted = sorted(pr_records[cid], key=lambda x: x[0], reverse=True)
        ap50 = compute_ap101(
            [x[1] for x in recs_sorted],
            [x[2] for x in recs_sorted],
            gt,
        )
        ap50_list.append(ap50)
        per_class_metrics[cname] = {
            "gt": gt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "ap50": ap50,
        }

    micro_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = 2 * micro_prec * micro_rec / (micro_prec + micro_rec) if (micro_prec + micro_rec) > 0 else 0.0
    macro_prec = float(np.mean([m["precision"] for m in per_class_metrics.values()]))
    macro_rec = float(np.mean([m["recall"] for m in per_class_metrics.values()]))
    macro_f1 = float(np.mean([m["f1"] for m in per_class_metrics.values()]))
    map50 = float(np.mean(ap50_list))

    n_frames = len(image_names)
    frame_acc = (frame_cm["tp_defect"] + frame_cm["tn_ok"]) / float(n_frames)

    def _stat(vals: list[float]) -> dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean_ms": float(np.mean(a)),
            "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)),
        }

    timings = {
        "imread": _stat(t_acq_ms),
        "preprocess": _stat(t_pre_ms),
        "inference_cpu": _stat(t_inf_ms),
        "postprocess": _stat(t_post_ms),
        "decide": _stat(t_dec_ms),
        "preprocess_to_postprocess_ratio": float(np.mean(t_pre_ms) / max(np.mean(t_post_ms), 1e-9)),
    }

    return {
        "model_path": model_path,
        "model_size_mb": os.path.getsize(model_path) / (1024.0 * 1024.0),
        "num_frames": n_frames,
        "per_class": per_class_metrics,
        "overall_micro": {
            "gt": tot_gt,
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": micro_prec,
            "recall": micro_rec,
            "f1": micro_f1,
        },
        "overall_macro": {
            "precision": macro_prec,
            "recall": macro_rec,
            "f1": macro_f1,
            "map50": map50,
        },
        "frame_decision": {
            "accuracy": frame_acc,
            "confusion": frame_cm,
            "mismatched_frames": mismatched_frames,
        },
        "timings_local_cpu": timings,
        "per_image": per_image_preds,
    }


def compare_fp32_int8(
    fp32_res: dict[str, Any], int8_res: dict[str, Any], image_names: list[str]
) -> dict[str, Any]:
    """Measure direct detection-by-detection and decision parity between FP32 and INT8."""
    same_decision = 0
    same_det_count = 0
    matched_ious: list[float] = []
    coord_diffs_px: list[float] = []
    conf_diffs: list[float] = []
    unmatched_fp32 = 0
    unmatched_int8 = 0
    decision_disagreements: list[dict[str, Any]] = []

    for fname in image_names:
        p32 = fp32_res["per_image"][fname]
        p8 = int8_res["per_image"][fname]
        if p32["decision"] == p8["decision"]:
            same_decision += 1
        else:
            decision_disagreements.append(
                {
                    "image": fname,
                    "expected": p32["expected_decision"],
                    "fp32": p32["decision"],
                    "int8": p8["decision"],
                }
            )
        d32 = p32["detections"]
        d8 = p8["detections"]
        if len(d32) == len(d8):
            same_det_count += 1

        used8 = set()
        for a in d32:
            best_iou, best_k = 0.0, -1
            for k, b in enumerate(d8):
                if k in used8 or b["class_id"] != a["class_id"]:
                    continue
                iou = box_iou(a["bbox"], b["bbox"])
                if iou > best_iou:
                    best_iou, best_k = iou, k
            if best_iou >= 0.5 and best_k >= 0:
                used8.add(best_k)
                b = d8[best_k]
                matched_ious.append(best_iou)
                coord_diffs_px.extend([abs(x - y) for x, y in zip(a["bbox"], b["bbox"])])
                conf_diffs.append(abs(a["conf"] - b["conf"]))
            else:
                unmatched_fp32 += 1
        unmatched_int8 += len(d8) - len(used8)

    n = len(image_names)
    return {
        "decision_agreement_frames": same_decision,
        "decision_agreement_rate": same_decision / float(n),
        "decision_disagreements": decision_disagreements,
        "identical_det_count_frames": same_det_count,
        "matched_boxes": len(matched_ious),
        "unmatched_fp32_boxes": unmatched_fp32,
        "unmatched_int8_boxes": unmatched_int8,
        "mean_box_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "min_box_iou": float(np.min(matched_ious)) if matched_ious else 0.0,
        "mean_coord_diff_px": float(np.mean(coord_diffs_px)) if coord_diffs_px else 0.0,
        "max_coord_diff_px": float(np.max(coord_diffs_px)) if coord_diffs_px else 0.0,
        "mean_conf_diff": float(np.mean(conf_diffs)) if conf_diffs else 0.0,
        "max_conf_diff": float(np.max(conf_diffs)) if conf_diffs else 0.0,
    }


def _draw_panel(
    img_bgr: np.ndarray,
    title: str,
    detections: list[dict[str, Any]],
    decision_str: str,
    expected_str: str,
) -> np.ndarray:
    """Annotate one image panel with bounding boxes and a header banner."""
    canvas = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        cid = det["class_id"]
        # Green for cap_ok (1), Red for cap_missing (0)
        color = (40, 190, 40) if cid == CAP_OK else (30, 40, 230)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness=4)
        label = f"{CLASS_NAMES[cid]} {det['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        ty = max(y1 - 10, th + 12)
        cv2.rectangle(canvas, (x1, ty - th - 10), (x1 + tw + 12, ty + 4), color, -1)
        cv2.putText(
            canvas, label, (x1 + 6, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA,
        )

    # Top banner
    banner_color = (30, 130, 30) if decision_str == "CAP_OK" else (30, 30, 180)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 105), banner_color, -1)
    cv2.putText(
        canvas, f"{title} | Pred: {decision_str} (GT: {expected_str})",
        (24, 66), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3, cv2.LINE_AA,
    )
    return canvas


def save_visual_samples(
    fp32_res: dict[str, Any],
    int8_res: dict[str, Any],
    image_names: list[str],
) -> list[dict[str, str]]:
    """Save 5 side-by-side FP32 vs. INT8 annotated comparison images in docs/samples/."""
    samples_dir = os.path.join(_REPO_ROOT, "docs", "samples")
    os.makedirs(samples_dir, exist_ok=True)

    # Select 5 representative images by prefix covering PASS, mixed REJECT, dual-missing REJECT,
    # duplicate-anchor mixed REJECT, and empty/edge REJECT.
    target_prefixes = [
        ("IMG_2169", "sample_01_IMG_2169_cap_ok_pass.jpg"),
        ("IMG_2176", "sample_02_IMG_2176_cap_ok_pass.jpg"),
        ("IMG_1955", "sample_03_IMG_1955_mixed_defect_reject.jpg"),
        ("IMG_2033", "sample_04_IMG_2033_dual_missing_reject.jpg"),
        ("IMG_1886", "sample_05_IMG_1886_mixed_duplicate_box_reject.jpg"),
    ]

    saved: list[dict[str, str]] = []
    for prefix, out_name in target_prefixes:
        matches = [n for n in image_names if n.startswith(prefix)]
        if not matches:
            continue
        fname = matches[0]
        img = cv2.imread(os.path.join(_REPO_ROOT, "data", "sample_images", fname))
        p32 = fp32_res["per_image"][fname]
        p8 = int8_res["per_image"][fname]

        left = _draw_panel(img, "FP32 ONNX", p32["detections"], p32["decision"], p32["expected_decision"])
        right = _draw_panel(img, "INT8 ONNX (Static PTQ QDQ)", p8["detections"], p8["decision"], p8["expected_decision"])

        divider = np.full((left.shape[0], 12, 3), 240, dtype=np.uint8)
        combined = np.hstack([left, divider, right])
        # Downscale 50% so 2892x1920 -> 1446x960 crisp, lightweight inspection figure
        resized = cv2.resize(
            combined,
            (combined.shape[1] // 2, combined.shape[0] // 2),
            interpolation=cv2.INTER_AREA,
        )
        out_path = os.path.join(samples_dir, out_name)
        cv2.imwrite(out_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        saved.append({"source_image": fname, "output_file": f"docs/samples/{out_name}"})

    return saved


def main() -> None:
    """Execute the full Week 2 FP32 vs. INT8 evaluation and save artifacts."""
    labels_path = os.path.join(_REPO_ROOT, "data", "sample_labels.json")
    with open(labels_path, "r", encoding="utf-8") as f:
        labels_meta = json.load(f)

    image_names = sorted(labels_meta["images"].keys())
    fp32_path = os.path.join(_REPO_ROOT, "models", "cap_fp32.onnx")
    int8_path = os.path.join(_REPO_ROOT, "models", "cap_int8.onnx")

    fp32_res = evaluate_model(fp32_path, image_names, labels_meta)
    int8_res = evaluate_model(int8_path, image_names, labels_meta)
    parity = compare_fp32_int8(fp32_res, int8_res, image_names)
    saved_samples = save_visual_samples(fp32_res, int8_res, image_names)

    # Strip verbose per-image dict before dumping compact summary JSON
    fp32_summary = {k: v for k, v in fp32_res.items() if k != "per_image"}
    int8_summary = {k: v for k, v in int8_res.items() if k != "per_image"}

    report_payload = {
        "dataset_images": len(image_names),
        "conf_operating": CONF_OPERATING,
        "iou_threshold": IOU_THRESH,
        "fp32": fp32_summary,
        "int8": int8_summary,
        "fp32_vs_int8_parity": parity,
        "saved_samples": saved_samples,
    }

    results_dir = os.path.join(_REPO_ROOT, "benchmarks", "results")
    os.makedirs(results_dir, exist_ok=True)
    out_json = os.path.join(results_dir, "quantization_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print(json.dumps(report_payload, indent=2))


if __name__ == "__main__":
    main()
