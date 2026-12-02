# Architectural Decision Log

This log records key interface, calibration, and architectural choices made across the 4-week project for traceability in the final report.

---

## DEC-001 — Unified `BaseAccelerator.infer()` Return Contract (Week 1)
* **Decision:** `BaseAccelerator.infer(self, input_tensor: np.ndarray)` returns `tuple[np.ndarray, dict[str, float]]` (`(raw_output, timing_dict)`).
* **Context:** Member 1's initial playbook snippet showed `-> np.ndarray`, while Member 3's `SimulatedAccelerator` specification required returning `(raw_output, timing_dict)` so `MetricsLogger` can isolate `h2d_transfer_ms`, `inference_ms`, and `d2h_transfer_ms` from end-to-end latency.
* **Rationale:** Locking `tuple[np.ndarray, dict[str, float]]` into the abstract interface guarantees that `SimulatedAccelerator`, future `VartDPUAccelerator` (KV260), and `HailoAccelerator` (RPi 5 + Hailo-8) remain drop-in compatible without breaking pipeline callers or metrics collection.

---

## DEC-002 — Repository Layout & Module Ownership (Week 1)
* **Decision:** Standardized on the `bottle-inspection-pipeline/` layout from `team_member_step_by_step_playbooks.md` (`vision/base_accelerator.py`, `simulator/architecture_sim.py`, `data/sample_images/`, `docs/`).
* **Rationale:** Aligning folder and module paths to one canonical layout prevents import mismatches between Member 2 (`vision/`), Member 3 (`pipelines/`), Member 4 (`simulator/`), and Member 5 (`benchmarks/`).

---

## DEC-003 — Keep YOLOv8 Decoding & NMS on Host CPU (Week 1)
* **Decision:** Export raw YOLOv8 ONNX output (`(1, 4 + num_classes, 8400)`) without embedded NMS, running `postprocess()` (`cv2.dnn.NMSBoxes`) on the ARM host CPU.
* **Rationale:** Both Vitis AI DPU B4096 and Hailo-8 execute tensor convolutions/activations efficiently in INT8, whereas branch-heavy Non-Max Suppression runs on the host CPU. Keeping NMS outside the ONNX graph allows explicit measurement and modeling of CPU postprocessing bottlenecks across Configs 1–4.

---

## DEC-004 — Literature-Calibrated JSON Profiles (Week 1)
* **Decision:** Store all platform latencies, core counts, bus models, and power terms in `config/hardware_profiles.json` (`kv260_dpu` and `rpi5_hailo8`) rather than hardcoding constants in Python or SimPy.
* **Rationale:** Ensures `SimulatedAccelerator` and `simulator/architecture_sim.py` share one single source of truth, enabling zero-code-change recalibration when real board measurements are collected later.

---

## DEC-005 — Interim `yolov8s.pt` Surrogate Model & Static ONNX Export (Week 1 Prep)
* **Decision:** Use official pretrained `yolov8s.pt` (COCO 80 classes, `"bottle"` = `class_id == 39`) placed at `models/cap_best.pt` (`21.54 MB`), and export static `640x640` FP32 ONNX (`models/cap_fp32.onnx`, `42.79 MB`, `opset=18`, `dynamic=False`, raw `(1, 84, 8400)` output without embedded NMS).
* **Context:** The custom cap-detection `.pt` model is not yet ready, while downstream team playbooks reference `models/cap_best.pt`, `models/cap_fp32.onnx`, and `models/cap_int8.onnx`.
* **Rationale:** Keeping canonical filenames allows zero edits to team scripts and a 1-file drop-in replacement once the custom cap model arrives. Static `1x3x640x640` graphs match KV260 DPU and Hailo-8 compilation constraints, and omitting embedded NMS isolates host-CPU postprocessing latency (`DEC-003`). Note that `config/hardware_profiles.json` metadata currently labels the baseline as `YOLOv8n` while `yolov8s` provides a realistic interim workload; recalibrate `stage_latencies_ms` when the final custom cap model is benchmarked on hardware.

---

## DEC-006 — Dynamic INT8 Quantization Without Calibration YAML (Week 1 Prep)
* **Decision:** Generate `models/cap_int8.onnx` (`10.99 MB`) using `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)` instead of Ultralytics `quantize=8`.
* **Rationale:** Static INT8 export (`quantize=8`) requires a labeled `data.yaml` calibration dataset that is not yet available. Dynamic `QUInt8` weight quantization reduces model size by ~3.9x (`42.79 MB` $\rightarrow$ `10.99 MB`), runs reliably on ONNX Runtime `CPUExecutionProvider`, and unblocks Member 3's `SimulatedAccelerator` and Member 2's FP32 vs. INT8 drift checks immediately.

---

## DEC-007 — Interim Validation Dataset & Ground-Truth Labels (Week 1 Prep)
* **Decision:** Populate `data/sample_images/` with 60 real COCO `val2017` images containing `"bottle"` annotations (`COCO category_id=44`, mapped to `YOLO class_id=39`), and store ground-truth `[x1, y1, x2, y2]` bounding boxes in `data/sample_labels.json`.
* **Rationale:** 60 frames are sufficient to warm up ONNX Runtime and measure steady-state FPS/latency across Configs 1–4, while `data/sample_labels.json` enables Member 2 to compute Precision, Recall, and F1/mAP@50 between `cap_fp32.onnx` and `cap_int8.onnx` in Week 2 without manual annotation.

---

## DEC-008 — Playbook Contract Synchronization (Week 1 Prep)
* **Decision:** Updated `vision/base_accelerator.py`, `benchmarks/metrics_logger.py`, and `README.md` so `timing_dict` uses keys `h2d_ms`, `infer_ms`, `d2h_ms`, `total_accel_ms` and `MetricsLogger` exposes `log_frame(frame_id, t_acq_start, ...)` and `save()`.
* **Rationale:** Aligns locked contracts with the updated team playbooks so Members 2, 3, 4, and 5 integrate without key/method mismatches.

---

## Project Progress & Next Roadmap

### Completed
* Repository structure scaffolded and pushed to `main`.
* Python `3.12.10` `.venv` created and verified with `requirements.txt` (`ultralytics`, `opencv-python`, `onnxruntime`, `simpy`, `psutil`, `pandas`, `matplotlib`, `numpy`).
* `models/cap_best.pt`, `models/cap_fp32.onnx`, `models/cap_int8.onnx`, `data/sample_images/` (60 images), and `data/sample_labels.json` prepared and verified.

### Upcoming (Members 2–5)
* **Member 2 (Week 1–2):** Branch `member2-vision`, implement `vision/preprocess.py`, `vision/postprocess.py`, and `vision/decision.py` (`class_id == 39` for interim `"bottle"`), verify FP32 vs. INT8 parity, and publish `docs/quantization_results.md`.
* **Member 3 (Week 1–3):** Implement `pipelines/simulated_accelerator.py` and `config1`–`config4`.
* **Member 4 (Week 1–3):** Implement `simulator/architecture_sim.py` and `--sweep` design-space exploration.
* **Member 5 (Week 1–4):** Implement `benchmarks/metrics_logger.py`, `run_experiments.py`, `plot_results.py`, and `demo.py`.
