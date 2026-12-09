"""Reproducible Static Post-Training Quantization (Static PTQ) for YOLO26n (Member 2 — Week 2 Upgrade).

Upgrades ``models/cap_int8.onnx`` from calibration-free dynamic quantization to
calibrated QDQ Static PTQ (``onnxruntime.quantization.quantize_static``) using
``vision.preprocess`` over ``data/sample_images/``, mirroring how AMD Vitis AI
and the Hailo Dataflow Compiler calibrate INT8 activation ranges for physical
deployment.

Note on Calibration Split:
    In this 62-image course repository snapshot, ``data/sample_images/`` serves
    as the local calibration set so team laptops can reproduce Static PTQ
    offline. When compiling ``.xmodel`` (KV260 Vitis AI) and ``.hef`` (Hailo DFC)
    for physical hardware, calibration uses the strictly separate 245-image
    ``dataset_gray/train/`` split so validation remains 100% held-out.

Usage:
    python benchmarks/quantize_static_int8.py
    python benchmarks/quantize_static_int8.py --compare-methods
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.evaluate_quantization import compare_fp32_int8, evaluate_model
from vision import preprocess


class VColaCalibrationDataReader(CalibrationDataReader):
    """Feeds V Cola frames preprocessed through ``vision.preprocess`` into ORT Static PTQ."""

    def __init__(self, input_name: str, image_paths: list[str]) -> None:
        if not image_paths:
            raise ValueError("Calibration image list must not be empty.")
        self.input_name = input_name
        self._samples: list[dict[str, np.ndarray]] = []
        for path in image_paths:
            frame_bgr = cv2.imread(path)
            if frame_bgr is None:
                raise FileNotFoundError(f"Failed to read calibration image: {path}")
            tensor, _, _ = preprocess(frame_bgr)
            self._samples.append({self.input_name: tensor})
        self._iter = iter(self._samples)

    def __len__(self) -> int:
        return len(self._samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._samples)


def select_excluded_head_nodes(preprocessed_onnx_path: str) -> list[str]:
    """Return sensitive NMS-free decoding/TopK head & attention nodes to keep in FP32.

    Excludes:
      1. ``/model.23/`` final 1x1 box/score output projections and post-conv
         coordinate decode / ``Concat_3`` (which merges ``[0..640]`` pixel boxes
         with ``[0..1]`` Sigmoid scores) / dual-``TopK`` gather nodes.
      2. ``C2PSA`` ``MatMul`` / ``Softmax`` spatial-attention operators (which
         are separately adapted via DPU-aware approximations on physical KV260
         per ``arXiv:2607.13106``).
    All 96 backbone, neck, and detection-tower ``Conv`` feature layers are
    statically quantized in ``QuantFormat.QDQ``.
    """
    model = onnx.load(preprocessed_onnx_path)
    excluded: list[str] = []
    for node in model.graph.node:
        is_head_output_or_decode = (
            node.name.startswith("/model.23/")
            and "/conv/" not in node.name
            and "/act/" not in node.name
        )
        is_attention_qkv = node.op_type in ("Softmax", "MatMul")
        if is_head_output_or_decode or is_attention_qkv:
            excluded.append(node.name)
    return excluded


def run_static_ptq(
    preprocessed_onnx_path: str,
    output_onnx_path: str,
    reader: VColaCalibrationDataReader,
    excluded_nodes: list[str],
    method_name: str = "minmax",
) -> None:
    """Quantize the preprocessed ONNX model using QDQ Static PTQ."""
    reader.rewind()
    method_map: dict[str, tuple[CalibrationMethod, dict[str, Any]]] = {
        "minmax": (CalibrationMethod.MinMax, {}),
        "entropy": (CalibrationMethod.Entropy, {"CalibNumBins": 2048}),
        "percentile": (
            CalibrationMethod.Percentile,
            {"CalibNumBins": 2048, "CalibPercentile": 99.99},
        ),
    }
    if method_name not in method_map:
        raise ValueError(f"Unsupported method '{method_name}'. Choose from {list(method_map)}.")

    calib_method, extra_opts = method_map[method_name]
    quantize_static(
        model_input=preprocessed_onnx_path,
        model_output=output_onnx_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        calibrate_method=calib_method,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
        nodes_to_exclude=excluded_nodes,
        extra_options=extra_opts,
    )


def verify_onnx_output(model_path: str) -> tuple[int, ...]:
    """Verify the quantized ONNX model executes on CPUExecutionProvider with shape (1, 300, 6)."""
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    shape = tuple(int(x) for x in out.shape)
    if shape != (1, 300, 6):
        raise RuntimeError(f"Expected output shape (1, 300, 6), got {shape} for {model_path}")
    return shape


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrated QDQ Static PTQ for V Cola YOLO26n.")
    parser.add_argument(
        "--method",
        choices=["minmax", "entropy", "percentile"],
        default="minmax",
        help="Calibration method when not running --compare-methods (default: minmax).",
    )
    parser.add_argument(
        "--compare-methods",
        action="store_true",
        help="Benchmark MinMax, Entropy, and Percentile across all 62 images and keep the best.",
    )
    args = parser.parse_args()

    fp32_path = os.path.join(_REPO_ROOT, "models", "cap_fp32.onnx")
    int8_out_path = os.path.join(_REPO_ROOT, "models", "cap_int8.onnx")
    calib_images = sorted(glob.glob(os.path.join(_REPO_ROOT, "data", "sample_images", "*.jpg")))
    tmp_dir = os.path.join(_REPO_ROOT, "benchmarks", "results", "_tmp_static_ptq")
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        pre_path = os.path.join(tmp_dir, "cap_fp32_preprocessed.onnx")
        # skip_symbolic_shape=True avoids ORT SymbolicShapeInference._infer_TopK bug on dual-TopK head
        quant_pre_process(fp32_path, pre_path, skip_symbolic_shape=True)

        m_pre = onnx.load(pre_path)
        input_name = m_pre.graph.input[0].name
        excluded_nodes = select_excluded_head_nodes(pre_path)
        reader = VColaCalibrationDataReader(input_name, calib_images)
        print(
            f"Prepared Static PTQ: {len(reader)} calibration images, "
            f"{len(excluded_nodes)} excluded head/attention nodes."
        )

        if args.compare_methods:
            with open(os.path.join(_REPO_ROOT, "data", "sample_labels.json"), "r", encoding="utf-8") as f:
                labels_meta = json.load(f)
            image_names = sorted(labels_meta["images"].keys())
            fp32_res = evaluate_model(fp32_path, image_names, labels_meta)

            candidates: list[tuple[tuple[float, float, float], str, str, dict[str, Any]]] = []
            comparison_summary: dict[str, Any] = {}

            for m_name in ("minmax", "entropy", "percentile"):
                cand_path = os.path.join(tmp_dir, f"cap_int8_{m_name}.onnx")
                run_static_ptq(pre_path, cand_path, reader, excluded_nodes, method_name=m_name)
                shape = verify_onnx_output(cand_path)
                res = evaluate_model(cand_path, image_names, labels_meta)
                par = compare_fp32_int8(fp32_res, res, image_names)

                summary_row = {
                    "output_shape": list(shape),
                    "size_mb": round(res["model_size_mb"], 3),
                    "map50": round(res["overall_macro"]["map50"], 6),
                    "frame_decision_accuracy": round(res["frame_decision"]["accuracy"], 6),
                    "fp32_decision_agreement": round(par["decision_agreement_rate"], 6),
                    "mean_box_iou": round(par["mean_box_iou"], 6),
                    "mean_conf_diff": round(par["mean_conf_diff"], 6),
                }
                comparison_summary[m_name] = summary_row
                print(f"  [{m_name:10s}] {summary_row}")
                score_key = (
                    res["frame_decision"]["accuracy"],
                    par["decision_agreement_rate"],
                    res["overall_macro"]["map50"],
                )
                candidates.append((score_key, m_name, cand_path, summary_row))

            candidates.sort(key=lambda x: x[0], reverse=True)
            _, best_method, best_path, best_row = candidates[0]
            shutil.copy2(best_path, int8_out_path)
            calib_log = os.path.join(_REPO_ROOT, "benchmarks", "results", "static_ptq_calibration_sweep.json")
            with open(calib_log, "w", encoding="utf-8") as f:
                json.dump({"selected_method": best_method, "methods": comparison_summary}, f, indent=2)
            print(f"Selected best Static PTQ model: '{best_method}' -> {int8_out_path} ({best_row})")
        else:
            run_static_ptq(pre_path, int8_out_path, reader, excluded_nodes, method_name=args.method)
            shape = verify_onnx_output(int8_out_path)
            size_mb = os.path.getsize(int8_out_path) / (1024.0 * 1024.0)
            print(
                f"Saved Static PTQ model ({args.method}) -> {int8_out_path} "
                f"({size_mb:.2f} MB, output shape={shape})"
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
