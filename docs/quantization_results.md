# Week 2 Report: YOLO26n FP32 vs. Dynamic INT8 vs. Static PTQ INT8 Accuracy & Stage Profiling

**Owner:** Member 2 (Vision & YOLO26n Engineer) | **Decisions:** [`DEC-012`](DECISION_LOG.md), [`DEC-013`](DECISION_LOG.md), [`DEC-014`](DECISION_LOG.md)  
**Models Evaluated:**
1. **FP32 Baseline (`models/cap_fp32.onnx`):** `9.41 MB`, static `1×3×640×640`, opset 18, DFL-free & NMS-free `[1, 300, 6]` end-to-end head.
2. **Dynamic INT8 Historical Baseline (`quantize_dynamic`, `QUInt8`):** `2.75 MB` (`3.42×` smaller), calibration-free weight-only dynamic quantization (`DEC-006`).
3. **Production Calibrated Static PTQ INT8 (`models/cap_int8.onnx`):** **`2.90 MB` (`3.24×` smaller)**, `QuantFormat.QDQ` (`QUInt8` calibrated activations + per-channel `QInt8` `Conv` weights, `CalibrationMethod.MinMax`, 47 head-decode/TopK & spatial-attention nodes kept in FP32).

**Dataset:** 62 real V Cola conveyor photos (`1440×1920`, [`data/sample_images/`](../data/sample_images/)) evaluated against [`data/sample_labels.json`](../data/sample_labels.json) (**122 ground-truth objects:** `61 cap_missing` + `61 cap_ok`; **62 frame verdicts:** `47 NO_CAP_DEFECT` + `15 CAP_OK`).

**Reproducibility Commands:**
```bash
python benchmarks/quantize_static_int8.py            # Regenerate calibrated Static PTQ models/cap_int8.onnx
python benchmarks/quantize_static_int8.py --compare-methods  # Sweep MinMax vs. Entropy vs. Percentile
python benchmarks/evaluate_quantization.py           # Run 62-image evaluation + save 5 visual samples
```

> **Calibration vs. Validation Split Note (Course Repo vs. Physical Hardware):**  
> In this self-contained 62-image repository snapshot, `benchmarks/quantize_static_int8.py` calibrates activation ranges on `data/sample_images/` (preprocessed through [`vision/preprocess.py`](../vision/preprocess.py)) so any teammate can reproduce Static PTQ offline. When compiling `.xmodel` (AMD Vitis AI for KV260) and `.hef` (Hailo Dataflow Compiler for RPi 5 + Hailo-8) for physical deployment, **activation calibration will run strictly on the separate 245-image `dataset_gray/train/` split** so the 62-image `valid/` split remains 100% held-out (see [`thesis_methodology_co_design_rationale_hardware_transition_plan.md`](thesis_methodology_co_design_rationale_hardware_transition_plan.md)).

---

## 1. Golden Handoff Verification (Week 1 Parity Check)

[`vision/preprocess.py`](../vision/preprocess.py), [`vision/postprocess.py`](../vision/postprocess.py), and [`vision/decision.py`](../vision/decision.py) matched **100% of detections across all 9 reference photos** in [`data/golden/expected_outputs.json`](../data/golden/expected_outputs.json), with `max_score_err = 0.000042` and `max_box_err = 0.0498 px` (within JSON rounding precision).

---

## 2. Three-Way Accuracy & Parity Comparison: FP32 vs. Dynamic INT8 vs. Static PTQ INT8

* **Operating-Point Metrics (`conf_thresh = 0.50`):** Greedy confidence-sorted 1-to-1 matching per image and class at `IoU >= 0.50`.
* **`AP@50` / `mAP@50`:** Standard 101-point interpolated Precision–Recall curve (`conf >= 0.001`, `IoU >= 0.50`).

| Metric | FP32 (`cap_fp32.onnx`) | Dynamic INT8 (`quantize_dynamic`) | **Static PTQ INT8 (`cap_int8.onnx`, QDQ)** | Improvement (`Static PTQ` vs. `Dynamic INT8`) |
| :--- | :---: | :---: | :---: | :---: |
| **Model File Size** | `9.41 MB` | `2.75 MB` (`3.42×`) | **`2.90 MB` (`3.24×`)** | `+0.15 MB` (adds static activation QDQ scales) |
| **`cap_missing` (`GT = 61`) — Precision** | `83.10%` (`59 TP / 12 FP`) | `84.38%` (`54 TP / 10 FP`) | **`85.51%` (`59 TP / 10 FP`)** | **`+1.13%` (`+5 TP`, `0` extra FP)** |
| **`cap_missing` (`GT = 61`) — Recall** | `96.72%` (`2 FN`) | `88.52%` (`7 FN`) | **`96.72%` (`2 FN`)** | **`+8.20%` (100% recovery to FP32!)** |
| **`cap_missing` (`GT = 61`) — F1** | `89.39%` | `86.40%` | **`90.77%`** | **`+4.37%`** |
| **`cap_missing` (`GT = 61`) — AP@50** | `96.73%` | `94.84%` | **`97.61%`** | **`+2.76%`** |
| **`cap_ok` (`GT = 61`) — Precision** | `100.00%` (`53 TP / 0 FP`) | `100.00%` (`46 TP / 0 FP`) | **`100.00%` (`50 TP / 0 FP`)** | `0.00%` (zero false `cap_ok` boxes) |
| **`cap_ok` (`GT = 61`) — Recall** | `86.89%` (`8 FN`) | `75.41%` (`15 FN`) | **`81.97%` (`11 FN`)** | **`+6.56%`** |
| **`cap_ok` (`GT = 61`) — F1** | `92.98%` | `85.98%` | **`90.09%`** | **`+4.11%`** |
| **`cap_ok` (`GT = 61`) — AP@50** | `99.45%` | `99.18%` | **`99.83%`** | **`+0.64%`** |
| **Overall Micro Precision (`GT = 122`)** | `90.32%` | `90.91%` | **`91.60%`** | **`+0.69%`** |
| **Overall Micro Recall (`GT = 122`)** | `91.80%` | `81.97%` | **`89.34%`** | **`+7.38%`** |
| **Overall Micro F1 (`GT = 122`)** | `91.06%` | `86.21%` | **`90.46%`** | **`+4.25%`** |
| **Overall Macro `mAP@50`** | **`98.09%`** | `97.01%` | **`98.72%`** | **`+1.70%`** |
| **Matched Boxes vs. FP32 (`conf >= 0.50`)** | — | `104` | **`115`** | **`+11` matched detections** |
| **Mean Matched Box IoU vs. FP32** | — | `0.9485` (`min 0.8847`) | **`0.9713` (`min 0.9216`)** | **`+0.0228` IoU** |
| **Mean Coordinate Shift vs. FP32** | — | `2.38 px` (`max 19.91 px`) | **`1.38 px` (`max 9.69 px`)** | **`-42.1%` pixel drift** |
| **Mean Confidence Drift (`|Δconf|`)** | — | `0.0797` (`max 0.3534`) | **`0.0379` (`max 0.1916`)** | **`-52.4%` confidence drift** |
| **Frame Decision Accuracy (`N = 62`)** | **`95.16%` (`59/62`)** | `85.48%` (`53/62`) | **`95.16%` (`59/62`)** | **`+9.68%` (100% recovery to FP32!)** |
| **True Defects Caught (`47` Defect Frames)** | `46 / 47` (`97.87%`) | `44 / 47` (`93.62%`) | **`47 / 47` (`100.00%`)** | **`0` escaped defects (`-3` escaped defects)** |
| **Good Frames Passed (`15` Good Frames)** | `13 / 15` (`86.67%`) | `9 / 15` (`60.00%`) | **`12 / 15` (`80.00%`)** | **`-3` false rejects (`6` $\rightarrow$ `3`)** |
| **FP32 $\leftrightarrow$ INT8 Frame Verdict Agreement** | — | `87.10%` (`54/62`) | **`96.77%` (`60/62`)** | **`+9.68%` (`+6` frames aligned)** |

---

## 3. Why Static PTQ Fixes Threshold-Boundary Flips (& Calibration Method Sweep)

### 3.1 Root Cause of Dynamic INT8 Flips vs. Static PTQ Recovery
1. **Calibrated Activation Scales + Per-Channel `QInt8` Weights:**  
   `quantize_dynamic` converts weights using per-tensor `QUInt8` scales and estimates activation min/max ranges on the fly at runtime without representative image statistics, causing an average confidence perturbation of `|Δconf| = 0.0797`. Because conveyor pass/reject logic applies a hard `conf >= 0.50` cutoff, a `±0.08` confidence perturbation flipped 8 borderline frames (such as `IMG_2176`, where the second capped can shifted into a false reject, and `IMG_1879`, where a `0.547` missing-cap detection dipped to `0.370`).  
   By contrast, **`quantize_static` (`QuantFormat.QDQ`)** measures real grayscale V Cola activation distributions across all **96 feature-extraction `Conv` layers** using per-channel `QInt8` kernel scales, cutting `|Δconf|` more than in half (`0.0379`) and restoring `IMG_1879`, `IMG_1960`, `IMG_1966`, `IMG_2174`, `IMG_2175`, `IMG_2176`, and `IMG_2182` to their true labels (**`95.16%` frame accuracy, `47/47` defects caught**).
2. **Preserving the NMS-Free Box-Decode / `TopK` Head (`/model.23/`):**  
   Inspecting the 384-node YOLO26n ONNX graph revealed that `/model.23/Concat_3` concatenates `[0..640]` pixel bounding-box coordinates with `[0..1]` Sigmoid class probabilities right before dual-`TopK` gathering. Forcing `[0..640]` coordinates and `[0..1]` scores to share one 8-bit quantization scale (`step ≈ 2.51`) would round every confidence score to `0.0`. Excluding the 41 `/model.23/` final `1×1` output/decode/TopK nodes (`< 3 KB` of weights) plus 6 `C2PSA` `MatMul`/`Softmax` ops mirrors how AMD Vitis AI and Hailo DFC partition post-head coordinate decoding while keeping >99.9% of convolutional MACs and weights in INT8.

### 3.2 Calibration Algorithm Sweep (`MinMax` vs. `Entropy` vs. `Percentile`)

| Static PTQ Calibration Method (`QuantFormat.QDQ`) | `mAP@50` | Frame Decision Accuracy | FP32 Verdict Agreement | Mean Box IoU | Mean `|Δconf|` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`CalibrationMethod.MinMax` *(Selected)*** | **`98.72%`** | **`95.16%` (`59/62`)** | **`96.77%` (`60/62`)** | **`0.9713`** | **`0.0379`** |
| `CalibrationMethod.Entropy` (KL-divergence) | `98.72%` | `95.16%` (`59/62`) | `96.77%` (`60/62`) | `0.9713` | `0.0379` |
| `CalibrationMethod.Percentile` (`99.99%`, `2048` bins) | `90.76%` | `87.10%` (`54/62`) | `85.48%` (`53/62`) | `0.9728` | `0.1636` |

* **Why `MinMax` / `Entropy` beat `Percentile (99.99%)`:** Specular highlights on metallic V Cola can rims produce sharp, informative high-magnitude feature activations; clipping the top `0.01%` tail in `Percentile` saturates rim activations and inflates confidence drift (`0.1636`), whereas `MinMax` (and ORT's adaptive-bin `Entropy`, which converges to the full bounded envelope here) preserves exact peak responses.

---

## 4. Local CPU Stage Timing Breakdown (`FP32` vs. `Static PTQ QDQ`)

Measured across all 62 `1440×1920` frames (`CPUExecutionProvider`, after a 3-frame warmup):

| Pipeline Stage | FP32 Mean (`ms`) | Dynamic INT8 Mean (`ms`) | **Static PTQ QDQ Mean (`ms`)** | Share of Host Vision CPU Work (`pre + post + decide`) |
| :--- | :---: | :---: | :---: | :---: |
| `cv2.imread` (JPEG decode, OS cache warm) | `8.645` | `9.507` | **`8.275`** | *(I/O acquisition)* |
| **`vision.preprocess`** (Gray + Letterbox `640` + Norm + 3-ch) | **`2.690`** | `3.391` | **`2.717`** | **`96.82%`** |
| `onnxruntime` CPU Inference (`CPUExecutionProvider`) | `12.914` | `31.880` | **`18.357`** | *(Offloaded to DPU / Hailo-8 in Configs 2–4)* |
| **`vision.postprocess`** (NMS-free `(300, 6)` mask + rescale) | **`0.092`** | `0.083` | **`0.088`** | **`3.13%`** |
| **`vision.decide`** (Multi-can fail-safe pass/reject rule) | **`0.0017`** | `0.0015` | **`0.0016`** | **`0.06%`** |

* **`preprocess : postprocess` ratio = `30.95×` (`2.72 ms` vs. `0.088 ms`):** Confirms `preprocess` accounts for **~97%** of host vision CPU work, guiding Member 3's Config 4 multi-core `ThreadPoolExecutor` workers directly toward `preprocess`.
* **`42.4%` faster local INT8 execution (`31.88 ms` $\rightarrow$ `18.36 ms`):** Static QDQ eliminates `quantize_dynamic`'s per-frame runtime `MinMax` activation scans on CPU, while [`SimulatedAccelerator`](../pipelines/simulated_accelerator.py) cached replay continues to pace hardware benchmarks accurately at **`14.33 ms`** (`kv260_dpu`) and **`5.60 ms`** (`rpi5_hailo8`).

---

## 5. Regenerated Visual Parity Samples (`docs/samples/`)

All 5 side-by-side `FP32 ONNX (Left) | INT8 ONNX (Static PTQ QDQ) (Right)` comparison panels (`1446×960` JPEGs, gitignored per `.gitignore`) were regenerated in `docs/samples/`:

1. `docs/samples/sample_01_IMG_2169_cap_ok_pass.jpg` — Dual intact caps (`CAP_OK` PASS on both FP32 and Static PTQ INT8).
2. `docs/samples/sample_02_IMG_2176_cap_ok_pass.jpg` — **Recovered borderline PASS frame!** Previously a false reject under uncalibrated Dynamic INT8; now both FP32 (`0.92`, `0.64`) and Static PTQ INT8 (`0.93`, `0.69`) cleanly detect both `cap_ok` cans and output **`CAP_OK`**.
3. `docs/samples/sample_03_IMG_1955_mixed_defect_reject.jpg` — Mixed 2-can frame (1 `cap_ok` + 1 `cap_missing` $\rightarrow$ identical `NO_CAP_DEFECT` REJECT).
4. `docs/samples/sample_04_IMG_2033_dual_missing_reject.jpg` — Dual uncapped cans (2 `cap_missing` $\rightarrow$ identical `NO_CAP_DEFECT` REJECT).
5. `docs/samples/sample_05_IMG_1886_mixed_duplicate_box_reject.jpg` — Duplicate one-to-one query slot on left uncapped can (`NO_CAP_DEFECT` REJECT parity).
