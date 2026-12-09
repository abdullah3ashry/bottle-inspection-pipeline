# Week 2 Report: YOLO26n FP32 vs. INT8 Quantization Accuracy & Local Stage Profiling

**Owner:** Member 2 (Vision & YOLO26n Engineer)  
**Models Evaluated:**
* **FP32 Baseline:** [`models/cap_fp32.onnx`](../models/cap_fp32.onnx) (`9.41 MB`, static `1×3×640×640`, opset 18, NMS-free `[1, 300, 6]` end-to-end head)
* **INT8 Quantized:** [`models/cap_int8.onnx`](../models/cap_int8.onnx) (`2.75 MB`, **3.42× smaller**, generated via `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)`)

**Dataset:** 62 real V Cola conveyor validation photos (`1440×1920`, [`data/sample_images/`](../data/sample_images/)) evaluated against [`data/sample_labels.json`](../data/sample_labels.json) (**122 ground-truth objects:** `61 cap_missing` + `61 cap_ok`; **62 frame labels:** `47 NO_CAP_DEFECT` + `15 CAP_OK`).  
**Reproducibility Command:**
```bash
python benchmarks/evaluate_quantization.py
```

---

## 1. Golden Handoff Verification (Week 1 Parity Check)

Before benchmarking quantization drift, [`vision/preprocess.py`](../vision/preprocess.py), [`vision/postprocess.py`](../vision/postprocess.py), and [`vision/decision.py`](../vision/decision.py) were verified against all 9 reference photos in [`data/golden/expected_outputs.json`](../data/golden/expected_outputs.json):

* **Matched detections:** `100%` (all 9 photos, including `0`-detection edge case `IMG_2203.jpg` and 3-detection duplicate-slot case `IMG_1886.jpg`).
* **Maximum confidence deviation:** `0.000042` (within the 4-decimal rounding of `expected_outputs.json`).
* **Maximum bounding-box coordinate deviation:** `0.0498 px` on `1440×1920` images (within the `0.1 px` rounding of `expected_outputs.json`).

---

## 2. Object Detection Accuracy: FP32 vs. Dynamic INT8 (`IoU >= 0.50`)

* **Operating-Point Metrics (`conf_thresh = 0.50`):** Greedy confidence-sorted 1-to-1 matching per image and class at `IoU >= 0.50`.
* **`AP@50` / `mAP@50`:** Standard 101-point interpolated Precision–Recall curve (`conf >= 0.001`, `IoU >= 0.50`).

| Metric / Class | `cap_fp32.onnx` (FP32) | `cap_int8.onnx` (Dynamic `QUInt8`) | Delta (`INT8 - FP32`) |
| :--- | :---: | :---: | :---: |
| **Model File Size** | `9.41 MB` | **`2.75 MB`** | **`-70.7%` (`3.42×` compression)** |
| **`cap_missing` (`class 0`, `GT = 61`) — Precision** | `83.10%` (`59 TP / 12 FP`) | `84.38%` (`54 TP / 10 FP`) | `+1.28%` |
| **`cap_missing` (`class 0`, `GT = 61`) — Recall** | `96.72%` (`2 FN`) | `88.52%` (`7 FN`) | `-8.20%` |
| **`cap_missing` (`class 0`, `GT = 61`) — F1** | `89.39%` | `86.40%` | `-2.99%` |
| **`cap_missing` (`class 0`, `GT = 61`) — AP@50** | **`96.73%`** | **`94.84%`** | **`-1.88%`** |
| **`cap_ok` (`class 1`, `GT = 61`) — Precision** | `100.00%` (`53 TP / 0 FP`) | `100.00%` (`46 TP / 0 FP`) | `0.00%` |
| **`cap_ok` (`class 1`, `GT = 61`) — Recall** | `86.89%` (`8 FN`) | `75.41%` (`15 FN`) | `-11.48%` |
| **`cap_ok` (`class 1`, `GT = 61`) — F1** | `92.98%` | `85.98%` | `-7.00%` |
| **`cap_ok` (`class 1`, `GT = 61`) — AP@50** | **`99.45%`** | **`99.18%`** | **`-0.27%`** |
| **Overall Micro Precision (`GT = 122`)** | `90.32%` (`112 TP / 12 FP`) | `90.91%` (`100 TP / 10 FP`) | `+0.59%` |
| **Overall Micro Recall (`GT = 122`)** | `91.80%` (`10 FN`) | `81.97%` (`22 FN`) | `-9.84%` |
| **Overall Micro F1 (`GT = 122`)** | `91.06%` | `86.21%` | `-4.85%` |
| **Overall Macro **`mAP@50`**** | **`98.09%`** | **`97.01%`** | **`-1.07%`** |

### Direct Box & Confidence Parity (`FP32` vs. `INT8` Matched Detections at `conf >= 0.50`)

| Direct Drift Metric | Measured Value | Interpretation |
| :--- | :---: | :--- |
| **Matched Detection Boxes (`IoU >= 0.50`)** | `104` boxes | High structural correspondence across the 62 frames |
| **Mean Pairwise Bounding-Box IoU** | **`0.9485`** (`min = 0.8847`) | DFL-free direct box regression (`reg_max = 1`) preserves geometry under INT8 |
| **Mean Coordinate Shift (`|Δx|, |Δy|`)** | **`2.38 px`** (`max = 19.91 px`) | `0.12%` of `1920 px` frame height — virtually invisible visually |
| **Mean Confidence Score Shift (`|Δconf|`)** | **`0.0797`** (`max = 0.3534`) | Uncalibrated dynamic quantization slightly shifts borderline scores near `0.50` |

---

## 3. Frame-Level Inspection Decision Accuracy (`CAP_OK` vs. `NO_CAP_DEFECT`)

Each multi-can frame is classified by [`vision/decision.py`](../vision/decision.py): any `cap_missing` $\rightarrow$ `"NO_CAP_DEFECT"` (REJECT); else at least one `cap_ok` $\rightarrow$ `"CAP_OK"` (PASS); empty $\rightarrow$ `"NO_CAP_DEFECT"` (fail-safe REJECT).

| Frame-Level Metric (`N = 62` Frames) | `cap_fp32.onnx` | `cap_int8.onnx` (Dynamic `QUInt8`) | Notes |
| :--- | :---: | :---: | :--- |
| **Overall Pass/Reject Accuracy** | **`95.16%`** (`59 / 62`) | **`85.48%`** (`53 / 62`) | `-9.68%` at fixed `conf_thresh = 0.50` |
| **True Defects Rejected (`TP_defect` / `47`)** | `46 / 47` (`97.87%`) | `44 / 47` (`93.62%`) | High defect-catch sensitivity |
| **Good Frames Passed (`TN_ok` / `15`)** | `13 / 15` (`86.67%`) | `9 / 15` (`60.00%`) | Dynamic INT8 errs toward conservative false rejects |
| **False Rejects (`FP_false_reject`)** | `2` | `6` | Safe-side errors (good cans flagged for re-check) |
| **Escaped Defects (`FN_escaped_defect`)** | `1` | `3` | Borderline `cap_missing` scores (`0.54` $\rightarrow$ `0.37`) dipping below `0.50` |
| **FP32 $\leftrightarrow$ INT8 Decision Agreement** | — | **`87.10%` (`54 / 62` frames)** | Identical pass/reject verdict on 87.1% of frames |

### Key Architectural & Quantization Observations
1. **Near-Lossless Ranking (`98.09%` $\rightarrow$ `97.01%` `mAP@50`) vs. Calibration-Free Threshold Shift:**  
   Full-curve `mAP@50` drops by only **`1.07%`**, confirming that `YOLO26n`'s DFL-free architecture retains almost all discriminative information in 8-bit weights (consistent with `93.5%` $\rightarrow$ `93.2%` mAP@50 on KV260 Vitis AI INT8 PTQ in *MDPI Applied Sciences* 16(21):10965). The larger drop in operating-point recall at a rigid `conf_thresh = 0.50` occurs because `onnxruntime.quantization.quantize_dynamic` quantizes weights **without a calibration image set** for activation scales—nudging borderline predictions (such as `IMG_1879`'s `0.547` `cap_missing` box or `IMG_2176`'s second can) across the `0.50` cutoff. When compiling `.xmodel` (Vitis AI) or `.hef` (Hailo DFC) for physical boards, static Post-Training Quantization (PTQ) uses our 62 V Cola images for activation calibration, restoring threshold calibration.
2. **Duplicate One-to-One Slots on Defective Cans (`IMG_1886`):**  
   Although `YOLO26n`'s one-to-one head requires no NMS, on a few defective cans (e.g., `IMG_1886`, see `sample_05`) two adjacent query slots both fire above `0.50` on the same uncapped rim (`0.759` and `0.754`). Strict 1-to-1 object matching penalizes the second box as an object-level `FP` (explaining why `cap_missing` Precision is `~83–84%` while `cap_ok` Precision is `100.0%`), **yet the frame-level conveyor decision (`NO_CAP_DEFECT`) remains 100% unaffected**.

---

## 4. Local CPU Stage Timing Breakdown & The Bottleneck Shift

Measured across all 62 `1440×1920` images on the development workstation (`CPUExecutionProvider`, after a 3-frame warmup):

| Pipeline Stage | FP32 Run Mean (`ms`) | FP32 Median (`ms`) | FP32 P95 (`ms`) | INT8 Run Mean (`ms`) | Share of Vision CPU Work (`pre + post + decide`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cv2.imread` (Disk JPEG decode, `1440×1920`) | `17.141` | `17.234` | `18.766` | `9.507` *(OS file-cache warm)* | *(I/O acquisition)* |
| **`vision.preprocess`** (Gray + Letterbox `640` + Norm + 3-ch) | **`3.171`** | **`3.050`** | **`4.029`** | **`3.391`** | **`97.05%`** |
| `onnxruntime` CPU Inference (`CPUExecutionProvider`) | `12.793` | `12.634` | `13.984` | `31.880` *(see note below)* | *(Offloaded to DPU / Hailo-8 in Configs 2–4)* |
| **`vision.postprocess`** (NMS-free `(300, 6)` mask + rescale) | **`0.095`** | **`0.094`** | **`0.122`** | **`0.083`** | **`2.90%`** |
| **`vision.decide`** (Multi-can fail-safe pass/reject rule) | **`0.0017`** | **`0.0017`** | **`0.0022`** | **`0.0015`** | **`0.05%`** |

### Architectural Takeaways for Member 3 (Configs 3–4) & Member 4 (`SimPy`)
1. **`preprocess` is `33.5×–40.6×` heavier than NMS-free `postprocess`:**  
   Vectorized NMS-free postprocessing takes **`~0.09 ms` (`< 100 µs`)**, whereas grayscale conversion, `1440×1920` $\rightarrow$ `640×640` bilinear resize, normalization, and 3-channel tensor materialization take **`~3.17–3.39 ms`** locally (and `10.5 ms` on KV260 Cortex-A53 / `3.2 ms` on RPi 5 Cortex-A76 in [`config/hardware_profiles.json`](../config/hardware_profiles.json)). **In Config 4, extra ARM CPU worker threads should be allocated entirely to `preprocess` (and frame decode), not `postprocess`.**
2. **Why `quantize_dynamic` INT8 is slower than FP32 on x86 CPU (`31.88 ms` vs. `12.79 ms`):**  
   ONNX Runtime's `quantize_dynamic` inserts runtime activation min/max range computation and `QuantizeLinear`/`DequantizeLinear` wrappers around layers on general-purpose x86 CPUs, whereas physical edge accelerators (`DPUCZDX8G B4096` @ `12.0 ms`, `Hailo-8` @ `3.8 ms`) execute static INT8 convolutions natively in dedicated MAC arrays. This empirically validates **`DEC-010`** (caching real ONNX outputs outside `SimulatedAccelerator`'s timed hardware lock so laptop CPU `quantize_dynamic` overhead never distorts Config 2–4 timings).

---

## 5. Annotated Visual Parity Samples (`docs/samples/`)

Five side-by-side `FP32 ONNX (Left) | INT8 ONNX (Right)` visual comparisons (`1446×960` JPEGs generated by `benchmarks/evaluate_quantization.py`, ignored in Git per `.gitignore` to keep repository size minimal) are saved locally in `docs/samples/`:

1. `docs/samples/sample_01_IMG_2169_cap_ok_pass.jpg` — Dual intact caps (`CAP_OK` PASS parity: both models detect both `cap_ok` cans with tightly aligned green boxes).
2. `docs/samples/sample_02_IMG_2176_cap_ok_pass.jpg` — Threshold-sensitivity example (`FP32` passes both `cap_ok` cans; uncalibrated dynamic `INT8` shifts the right-hand borderline can across `0.50` into a conservative `NO_CAP_DEFECT` false reject).
3. `docs/samples/sample_03_IMG_1955_mixed_defect_reject.jpg` — Mixed 2-can conveyor frame (1 `cap_ok` green box + 1 `cap_missing` red box $\rightarrow$ both models output `NO_CAP_DEFECT` REJECT).
4. `docs/samples/sample_04_IMG_2033_dual_missing_reject.jpg` — Dual uncapped cans (2 `cap_missing` red boxes $\rightarrow$ identical `NO_CAP_DEFECT` REJECT on FP32 and INT8).
5. `docs/samples/sample_05_IMG_1886_mixed_duplicate_box_reject.jpg` — Duplicate one-to-one query slot illustration (`cap_ok` right can + two overlapping `cap_missing` red boxes on left uncapped can $\rightarrow$ identical `NO_CAP_DEFECT` REJECT).
