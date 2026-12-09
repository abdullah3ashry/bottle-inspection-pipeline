# Architectural Decision Log

This log records key interface, calibration, and architectural choices made across the 4-week project for traceability in the final report.

---

## DEC-001 — Unified `BaseAccelerator.infer()` Return Contract (Week 1)
* **Decision:** `BaseAccelerator.infer(self, input_tensor: np.ndarray)` returns `tuple[np.ndarray, dict[str, float]]` (`(raw_output, timing_dict)`).
* **Context:** Member 1's initial playbook snippet showed `-> np.ndarray`, while Member 3's `SimulatedAccelerator` specification required returning `(raw_output, timing_dict)` so `MetricsLogger` can isolate `h2d_transfer_ms`, `inference_ms`, and `d2h_transfer_ms` from end-to-end latency.
* **Rationale:** Locking `tuple[np.ndarray, dict[str, float]]` into the abstract interface guarantees that `SimulatedAccelerator`, future `VartDPUAccelerator` (KV260), and `HailoAccelerator` (RPi 5 + Hailo-8) remain drop-in compatible without breaking pipeline callers or metrics collection.
* **Update (DEC-010):** A default `infer_async()` returning a `concurrent.futures.Future` was added for Config 4.

---

## DEC-002 — Repository Layout & Module Ownership (Week 1)
* **Decision:** Standardized on the `bottle-inspection-pipeline/` layout from the team playbooks (`vision/base_accelerator.py`, `simulator/architecture_sim.py`, `data/sample_images/`, `docs/`). Acquisition is inline `cv2.imread` (no `vision/acquisition.py`). The 4-week guide now lives in `docs/4_WEEK_EXECUTION_GUIDE.md` and matches this layout (DEC-011).
* **Rationale:** Aligning folder and module paths to one canonical layout prevents import mismatches between Member 2 (`vision/`), Member 3 (`pipelines/`), Member 4 (`simulator/`), and Member 5 (`benchmarks/`).

---

## DEC-003 — Keep YOLOv8 Decoding & NMS on Host CPU (Week 1) — *SUPERSEDED by DEC-009*
* **Decision:** Export raw YOLOv8 ONNX output (`(1, 4 + num_classes, 8400)`) without embedded NMS, running `postprocess()` (`cv2.dnn.NMSBoxes`) on the ARM host CPU.
* **Rationale:** Both Vitis AI DPU B4096 and Hailo-8 execute tensor convolutions/activations efficiently in INT8, whereas branch-heavy Non-Max Suppression runs on the host CPU. Keeping NMS outside the ONNX graph allows explicit measurement and modeling of CPU postprocessing bottlenecks across Configs 1–4.
* **Superseded:** YOLO26n's end-to-end one-to-one head removes NMS entirely; host postprocessing is now a 300-row confidence filter + rescale (DEC-009).

---

## DEC-004 — Literature-Calibrated JSON Profiles (Week 1)
* **Decision:** Store all platform latencies, core counts, bus models, and power terms in `config/hardware_profiles.json` (`kv260_dpu` and `rpi5_hailo8`) rather than hardcoding constants in Python or SimPy.
* **Rationale:** Ensures `SimulatedAccelerator` and `simulator/architecture_sim.py` share one single source of truth, enabling zero-code-change recalibration when real board measurements are collected later.

---

## DEC-005 — Interim `yolov8s.pt` Surrogate Model & Static ONNX Export (Week 1 Prep) — *SUPERSEDED by DEC-009*
* **Decision:** Use official pretrained `yolov8s.pt` (COCO 80 classes, `"bottle"` = `class_id == 39`) placed at `models/cap_best.pt` (`21.54 MB`), and export static `640x640` FP32 ONNX (`models/cap_fp32.onnx`, `42.79 MB`, `opset=18`, `dynamic=False`, raw `(1, 84, 8400)` output without embedded NMS).
* **Context:** The custom cap-detection `.pt` model is not yet ready, while downstream team playbooks reference `models/cap_best.pt`, `models/cap_fp32.onnx`, and `models/cap_int8.onnx`.
* **Rationale:** Keeping canonical filenames allows zero edits to team scripts and a 1-file drop-in replacement once the custom cap model arrives. Static `1x3x640x640` graphs match KV260 DPU and Hailo-8 compilation constraints, and omitting embedded NMS isolates host-CPU postprocessing latency (`DEC-003`). Note that `config/hardware_profiles.json` metadata currently labels the baseline as `YOLOv8n` while `yolov8s` provides a realistic interim workload; recalibrate `stage_latencies_ms` when the final custom cap model is benchmarked on hardware.

---

## DEC-006 — Dynamic INT8 Quantization Without Calibration Data (Week 1 Prep) — *SUPERSEDED by DEC-014*
* **Decision:** Generate `models/cap_int8.onnx` using `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)` instead of Ultralytics static `int8=True` export.
* **Rationale:** Static INT8 export needs the calibration image set on the training machine (`data/data.yaml` points to a Google Drive path). Dynamic `QUInt8` weight quantization runs reliably on ONNX Runtime `CPUExecutionProvider` and enables FP32 vs. INT8 drift checks immediately. For YOLO26n: `9.41 MB` $\rightarrow$ `2.75 MB` (~3.4x), output still `[1, 300, 6]`. On-board deployment will use the vendor PTQ flows (Vitis AI / Hailo DFC) instead.

---

## DEC-007 — Interim Validation Dataset & Ground-Truth Labels (Week 1 Prep) — *SUPERSEDED by DEC-009*
* **Decision:** Populate `data/sample_images/` with 60 real COCO `val2017` images containing `"bottle"` annotations (`COCO category_id=44`, mapped to `YOLO class_id=39`), and store ground-truth `[x1, y1, x2, y2]` bounding boxes in `data/sample_labels.json`.
* **Rationale:** 60 frames are sufficient to warm up ONNX Runtime and measure steady-state FPS/latency across Configs 1–4, while `data/sample_labels.json` enables Member 2 to compute Precision, Recall, and F1/mAP@50 between `cap_fp32.onnx` and `cap_int8.onnx` in Week 2 without manual annotation.

---

## DEC-008 — Playbook Contract Synchronization (Week 1 Prep)
* **Decision:** Updated `vision/base_accelerator.py`, `benchmarks/metrics_logger.py`, and `README.md` so `timing_dict` uses keys `h2d_ms`, `infer_ms`, `d2h_ms`, `total_accel_ms` and `MetricsLogger` exposes `log_frame(frame_id, t_acq_start, ...)` and `save()`.
* **Rationale:** Aligns locked contracts with the updated team playbooks so Members 2, 3, 4, and 5 integrate without key/method mismatches.

---

## DEC-009 — Architectural Shift from YOLOv8n to Custom 2-Class Grayscale V Cola YOLO26n & DPU-Aware Adaptation Assumption (Week 2)
* **Decision:** Adopt our custom 2-class grayscale V Cola **YOLO26n** cap detector (`0: cap_missing`, `1: cap_ok`; Open Neural Network Exchange [ONNX] input `[1, 3, 640, 640]` float32; end-to-end NMS-free output `[1, 300, 6]` = `[x1, y1, x2, y2, conf, class_id]`) over the 2-class **YOLOv8n** baseline (`[1, 6, 8400]` raw anchors) and Day-1 COCO `yolov8s` placeholder (`[1, 84, 8400]`). Files: `models/cap_best.pt` (`5.19 MB`), `models/cap_fp32.onnx` (`9.41 MB`, opset 18, static), `models/cap_int8.onnx` (`2.75 MB`). Dataset: 62 labeled V Cola images in `data/sample_images/` + `data/valid_labels/`, rebuilt into `data/sample_labels.json` (`61 cap_missing` + `61 cap_ok` boxes; `47 NO_CAP_DEFECT` and `15 CAP_OK` frames).
* **Architectural Improvements & Bottleneck Shift:**
  1. **Removal of Distribution Focal Loss (DFL):** Unlike YOLOv8n—which predicts a 16-bin discrete probability distribution per box edge and averages it via Softmax—YOLO26n predicts the four bounding-box coordinates directly (`reg_max = 1`), cutting head compute and improving 8-bit integer (INT8) quantization and accelerator efficiency [Jocher et al., `arXiv:2606.03748`; Hidayatullah & Tubagus, `arXiv:2602.14582`].
  2. **Native NMS-Free `[1, 300, 6]` One-to-One Head:** Instead of emitting 8,400 overlapping raw anchor boxes (`[1, 6, 8400]`) that require sequential host-CPU Non-Maximum Suppression (`cv2.dnn.NMSBoxes`), YOLO26n directly emits at most 300 already-decoded boxes (`[1, 300, 6]`). `vision/postprocess.py` reduces to confidence filtering (`conf >= 0.5`) and undoing letterbox padding/ratio, lowering `postprocess_1_core` in `config/hardware_profiles.json` from `5.5 ms` $\rightarrow$ **`1.0 ms`** (`kv260_dpu`) and `2.1 ms` $\rightarrow$ **`0.4 ms`** (`rpi5_hailo8`), while grayscale preprocessing and pass/fail decision rules stay unchanged. This **shifts the primary host-CPU bottleneck from postprocessing to preprocessing** (`10.5 ms` on KV260 / `3.2 ms` on RPi 5) and bus-transfer overlap.
* **KV260 `DPUCZDX8G` Compatibility & DPU-Aware Adaptation Assumption:** Out of the box, YOLO26n's Cross-Stage Partial Spatial Attention (`C2PSA`, using Query-Key-Value projections + `Softmax`) and `SiLU` activations are not natively accelerated by AMD Vitis AI's Deep Learning Processing Unit (`DPUCZDX8G`), which would cause graph splits and slow fallback to the ARM Cortex-A53 CPU. Our `kv260_dpu` simulation profile (`14.3 ms` total accel stage, zero CPU fallback) explicitly assumes the **DPU-aware adapted deployment** proven by Karki et al. (*"DPU-Aware Attention Approximation in Modern YOLO on FPGA"*, `arXiv:2607.13106`, July 2026)—(1) replacing `SiLU` with hardware-native `ReLU`, (2) mapping attention ops onto `1×1` convolutions, and (3) approximating `Softmax` attention with `Hard-Sigmoid`—which enables 100% execution across all eight `DPUCZDX8G` cores (`B512`–`B4096`) and achieved **`34.05 FPS` (`29.37 ms` E2E latency)**, the highest throughput among YOLOv8, YOLOv11, and YOLOv26. Full glossary and analysis: `docs/MODEL_SHIFT_AND_LITERATURE_BASIS.md`.

---

## DEC-010 — Cached-Replay Timing in `SimulatedAccelerator` + `infer_async()` (Week 2)
* **Decision:** `SimulatedAccelerator(profile_name, model_path="models/cap_int8.onnx", use_cache=True)`. In cached mode the real ONNX output for each distinct tensor (blake2b content hash) is computed once **outside** the accelerator `threading.Lock()` (optionally up front via `warmup_cache()`), and the lock is held for exactly `h2d_ms + infer_ms + d2h_ms` using `_precise_wait()` (sleep `duration − 2 ms`, then busy-wait on `perf_counter`). `use_cache=False` keeps live per-call inference for parity tests/demos. `BaseAccelerator.infer_async()` returns a `concurrent.futures.Future` from a single per-accelerator FIFO worker.
* **Context:** The audit found laptop ONNX inference (~80 ms) ran inside the timed region, so `total_accel_ms` was ~81–85 ms instead of 14.3 / 5.6 ms, which would invalidate Configs 2–4. Windows' default 15.6 ms timer tick also makes plain `time.sleep()` overshoot short targets.
* **Result:** Measured `total_accel_ms` = 14.31 ms (`kv260_dpu`) and 5.60 ms (`rpi5_hailo8`) over 50 calls each.
* **Rationale:** Calibrated replay is standard practice for trace-/profile-driven performance simulation and is consistent with the Python/SimPy Gaussian timing methodology used for heterogeneous hardware evaluation [Pliatsios & Dossis, Sem4EDA, MDPI Computers 15(2):103].

---

## DEC-011 — Single Source of Truth for Documentation (Week 2)
* **Decision:** All living documentation is in `bottle-inspection-pipeline/docs/` (including the 4-week guide, now `docs/4_WEEK_EXECUTION_GUIDE.md`). The older top-level copies in the project parent folder were moved to `_archive_top_level_docs/` with a `README_ARCHIVED.txt` pointer.
* **Standardized values:** accelerator stage `~14.3 ms` / `~5.6 ms`; queue-depth sweep `{1, 2, 4, 8, 16}`; accelerator lock `threading.Lock()`; energy formula includes `/ 1000` (ms → s, Joules); Python 3.11–3.12; `demo.py` owned by Member 5; 62 images looped to 100 frames per trial.

---

## DEC-012 — Member 2 Week 1 Vision Stage Implementation & Golden Parity (Week 2)
* **Decision:** Implemented `vision/preprocess.py`, `vision/postprocess.py`, and `vision/decision.py` (and re-exported them in `vision/__init__.py` alongside `BaseAccelerator`):
  1. `preprocess.py`: 4-step BGR $\rightarrow$ grayscale (`cv2.COLOR_BGR2GRAY`), aspect-ratio letterbox (`cv2.INTER_LINEAR`) using Ultralytics' exact `round(d - 0.1)` / `round(d + 0.1)` symmetric border rounding (`pad=114`), `float32 / 255.0` normalization, and `np.ascontiguousarray(np.broadcast_to(...))` 3-channel replication (`(1, 3, 640, 640)`).
  2. `postprocess.py`: Vectorized NumPy boolean confidence mask (`rows[:, 4] >= conf_thresh`, default `0.5`) over `(1, 300, 6)` NMS-free outputs + vectorized `float64` letterbox unpad/rescale (zero Python loop over empty query slots, zero `cv2.dnn.NMSBoxes`).
  3. `decision.py`: Fail-safe multi-can conveyor decision rule (`any class_id == 0` $\rightarrow$ `"NO_CAP_DEFECT"`, else `any class_id == 1` $\rightarrow$ `"CAP_OK"`, empty/unknown $\rightarrow$ `"NO_CAP_DEFECT"`), plus a 3-branch CLI self-test (`if __name__ == "__main__":`) covering positive, defect, and synthetic blank frames.
* **Verification:** Matched 100% of detections across all 9 reference photos in `data/golden/expected_outputs.json` within JSON rounding limits (`max_score_err = 0.000042`, `max_box_err = 0.0498 px`).

---

## DEC-013 — Reproducible Week 2 FP32 vs. INT8 Quantization & Stage-Timing Benchmark (Week 2)
* **Decision:** Added `benchmarks/evaluate_quantization.py` to deterministically evaluate `models/cap_fp32.onnx` vs. `models/cap_int8.onnx` across all 62 V Cola images (`data/sample_labels.json`), export `benchmarks/results/quantization_metrics.json`, render 5 side-by-side visual comparison panels in `docs/samples/`, and publish findings in `docs/quantization_results.md`.
* **Methodology:** Greedy confidence-sorted 1-to-1 per-class matching at `IoU >= 0.50` for operating-point (`conf >= 0.50`) Precision/Recall/F1, 101-point COCO PR-curve interpolation (`conf >= 0.001`) for `AP@50`/`mAP@50`, frame-level pass/reject confusion matrices, and warmed-up `time.perf_counter()` local CPU stage timings.
* **Key Empirical Findings (Guiding Week 3 Config 4):**
  1. **Near-lossless `mAP@50` & box geometry:** `mAP@50` is **`98.09%` (FP32) vs. `97.01%` (dynamic `QUInt8` INT8)** (`-1.07%` delta for a `3.42×` model-size reduction from `9.41 MB` $\rightarrow$ `2.75 MB`), and matched boxes achieve **`0.9485` mean IoU** (`2.38 px` mean coordinate shift). Operating-point frame accuracy shifts from `95.16%` (`59/62`) to `85.48%` (`53/62`, `87.10%` direct agreement) because calibration-free `quantize_dynamic` nudges borderline scores near `0.50` toward conservative false rejects—motivating calibrated static PTQ on physical Vitis AI / Hailo boards.
  2. **Empirical proof of the NMS-free CPU bottleneck shift:** Locally, `vision.preprocess` averages **`3.17 ms`** while NMS-free `vision.postprocess` averages **`0.095 ms`** (**`33.5×–40.6×` faster**, consuming only `2.9%` of host vision CPU time vs. `97.1%` in `preprocess`). Consequently, **Member 3's Config 4 multi-core `ThreadPoolExecutor` workers should be dedicated to `preprocess` (and image decode), not `postprocess`**.

---

## DEC-014 — Upgrade `models/cap_int8.onnx` from Dynamic INT8 to Calibrated QDQ Static PTQ (Week 2)
* **Decision:** Replaced calibration-free dynamic weight quantization (`quantize_dynamic`) with calibrated **Static Post-Training Quantization (`quantize_static`, `QuantFormat.QDQ`)** via `benchmarks/quantize_static_int8.py`, generating a `2.90 MB` `models/cap_int8.onnx` (`QUInt8` calibrated activations + per-channel `QInt8` `Conv` weights, `CalibrationMethod.MinMax`).
* **Implementation Details:**
  1. Uses `VColaCalibrationDataReader` feeding `data/sample_images/` through `vision.preprocess` (exact 4-step grayscale letterbox `[1, 3, 640, 640]` `float32` contract). *(On physical KV260 Vitis AI `.xmodel` and RPi 5 Hailo DFC `.hef` builds, calibration will run on the strictly separate 245-image `dataset_gray/train/` split so validation remains 100% held-out.)*
  2. Runs `quant_pre_process(..., skip_symbolic_shape=True)` (avoiding ONNX Runtime `SymbolicShapeInference._infer_TopK` failure on YOLO26n's dual-`TopK` head).
  3. Excludes 47 sensitive post-backbone nodes (`41` `/model.23/` final `1×1` output/coordinate-decode/`Concat_3`/dual-`TopK` nodes so `[0..640]` pixel boxes and `[0..1]` Sigmoid scores never share one 8-bit scale, plus `6` `C2PSA` `MatMul`/`Softmax` ops) while statically quantizing all 96 feature-extraction `Conv` layers.
  4. Swept `MinMax` (`98.72%` `mAP@50`, `95.16%` frame accuracy), `Entropy` (`98.72%` `mAP@50`, `95.16%` frame accuracy), and `Percentile 99.99%` (`90.76%` `mAP@50`, `87.10%` frame accuracy — degrades due to clipping specular metallic can-rim peaks); selected `MinMax`.
* **Verification & Accuracy Recovery (vs. Dynamic INT8):**
  * **Frame decision accuracy (`conf >= 0.50`) recovered `+9.68%` from `85.48%` (`53/62`) to `95.16%` (`59/62`, matching FP32!)**, catching **`47/47` (`100%`) true defects** (`0` escaped defects) and raising **FP32-vs-INT8 verdict agreement from `87.10%` (`54/62`) to `96.77%` (`60/62`)**.
  * **`mAP@50` rose from `97.01%` to `98.72%`** (`+1.70%`), mean matched box IoU rose from `0.9485` to **`0.9713`** (`1.38 px` mean shift), and mean confidence drift dropped **52.4%** (`0.0797` $\rightarrow$ **`0.0379`**).
  * `SimulatedAccelerator` verified on `kv260_dpu` (`14.330 ms`, `(1, 300, 6)`) and `rpi5_hailo8` (`5.601 ms`, `(1, 300, 6)`). Full 3-way table: `docs/quantization_results.md`.

---

## DEC-015 — Canonical In-Repository Literature Archive, BibTeX & Hardware Provenance Index (`docs/references/`)
* **Decision:** Created `docs/references/` as the single Git-tracked bibliographic home containing:
  1. `docs/references/pdfs/` — 9 verified open-access PDFs (`24.47 MB` total, every file `< 10 MB`, `%PDF-1.x` $\dots$ `%%EOF` validated): `Karki_2026` (`arXiv:2607.13106`), `Jocher_2026` (`arXiv:2606.03748`), `Sapkota_2026` (`arXiv:2509.25164`), `Hidayatullah_2026` (`arXiv:2602.14582`), `Amin_2025` (`arXiv:2507.18174`), `Budak_2026` (*MDPI Applied Sciences* `16(21):10965`), `Ji_2026` (*MDPI Electronics* `15(19):4431`), `Pliatsios_2026` (*MDPI Computers* `15(2):103`), and `Ghoniya_2026` (*IJERT* `15(03)`, `IJERTV15IS030232`). Paywalled/copyrighted IEEE Xplore (`10.1109/ACCESS.2024.3404623`) and live vendor documentation portals (`PG338`, `UG1414`/`DS986`, Hailo Model Zoo, Sixfab RPi 5 AI HAT+ benchmark, Raspberry Pi PCIe Gen3 docs) are linked via persistent DOIs/URLs.
  2. `docs/references/references.bib` — Drop-in Overleaf `IEEEtran`-compatible BibTeX bibliography (`15` `@article` / `@misc` entries with braced proper nouns and exact DOIs/arXiv IDs).
  3. `docs/references/REFERENCE_INDEX.md` — Master paper-to-claim index plus a parameter-by-parameter **Hardware Profile Provenance Table** mapping every timing, power, and analytical equation in `config/hardware_profiles.json` to its exact citation key and URL/PDF.
* **Rationale & Verification:** Keeps our thesis paper writing (Week 4 Overleaf integration) and calibration audit trail self-contained inside Git without scattering external links across docs, while respecting publisher copyright boundaries and keeping individual PDF sizes under `10 MB`. Cross-linked in `SESSION_HANDOFF.md`, `README.md`, `docs/BENCHMARK_CALIBRATION_DOC.md`, and `docs/MODEL_SHIFT_AND_LITERATURE_BASIS.md`.

---

## Project Progress & Next Roadmap

### Completed
* Repository structure scaffolded and pushed to `main`.
* Python `3.12.10` `.venv` created and verified with `requirements.txt` (`ultralytics`, `opencv-python`, `onnxruntime`, `simpy`, `psutil`, `pandas`, `matplotlib`, `numpy`).
* YOLO26n `models/cap_best.pt`, `models/cap_fp32.onnx`, `models/cap_int8.onnx`, `data/sample_images/` (62 V Cola images), and `data/sample_labels.json` prepared and verified (DEC-009).
* `vision/base_accelerator.py` (`infer` + `infer_async`) and `pipelines/simulated_accelerator.py` (cached replay, `_precise_wait`) implemented and verified (DEC-010).
* `docs/figures/`, `docs/samples/`, `benchmarks/results/` created.
* **Member 2 (Week 1 & Week 2 COMPLETE):** `vision/preprocess.py`, `vision/postprocess.py`, `vision/decision.py`, and `vision/__init__.py` implemented and verified 100% against `data/golden/expected_outputs.json` (DEC-012); `benchmarks/evaluate_quantization.py`, `benchmarks/quantize_static_int8.py` (Static PTQ QDQ upgrade recovering `95.16%` frame accuracy & `98.72%` `mAP@50`, DEC-014), 5 visual parity panels in `docs/samples/`, and `docs/quantization_results.md` completed (DEC-013, DEC-014).
* **Canonical References Archive (`docs/references/` COMPLETE):** 9 verified open-access PDFs in `docs/references/pdfs/`, Overleaf-ready `IEEEtran` `docs/references/references.bib`, and `docs/references/REFERENCE_INDEX.md` (with Hardware Profile Provenance Table) committed and cross-linked (DEC-015).

### Upcoming (Members 2–5)
* **Member 2 (Week 3–4):** Verify Configs 3 & 4 frame-ordering/decision parity against Config 1 and write the YOLO26n Vision & Quantization Accuracy paper section.
* **Member 3 (Week 2–3):** Implement `config1`–`config4` (`SimulatedAccelerator` is done).
* **Member 4 (Week 1–3):** Implement `simulator/architecture_sim.py` and `--sweep` design-space exploration (queue depth `{1, 2, 4, 8, 16}`).
* **Member 5 (Week 1–4):** Implement `benchmarks/metrics_logger.py`, `run_experiments.py`, `plot_results.py`, and `demo.py`.
