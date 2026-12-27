# Real-Time YOLO26n V Cola Cap Inspection Pipeline

Comparative architecture and pipeline optimization study for a real-time **YOLO26n** (`640x640`, INT8, NMS-free) cap-inspection workload across two edge platforms:

1. **AMD Kria KV260 Vision AI Starter Kit** (`kv260_dpu`): 4× ARM Cortex-A53 @ 1.5 GHz + FPGA DPU B4096 over AXI DMA
2. **Raspberry Pi 5 + Hailo-8** (`rpi5_hailo8`): 4× ARM Cortex-A76 @ 2.4 GHz + Hailo-8 NPU (26 TOPS) over PCIe Gen3 x1

**Model:** custom 2-class grayscale V Cola cap detector (`0: cap_missing`, `1: cap_ok`), Ultralytics YOLO26n with the end-to-end (NMS-free) head — input `[1, 3, 640, 640]` float32, output `[1, 300, 6]` = `[x1, y1, x2, y2, conf, class_id]`. Rationale and literature: [docs/MODEL_SHIFT_AND_LITERATURE_BASIS.md](docs/MODEL_SHIFT_AND_LITERATURE_BASIS.md).

---

## Repository Structure

```text
bottle-inspection-pipeline/
├── config/
│   └── hardware_profiles.json        # Calibrated latency & power profiles (single source of truth)
├── data/
│   ├── data.yaml                     # Training dataset descriptor (nc: 2, names: cap_missing, cap_ok)
│   ├── sample_images/                # 62 real V Cola can images (1440x1920, validation split)
│   ├── valid_labels/                 # YOLO-format (normalized cx cy w h) labels for sample_images
│   ├── golden/                       # 9 golden photos + expected_outputs.json (reference model outputs)
│   └── sample_labels.json            # Pixel xyxy ground truth, class ids & expected decision per image
├── docs/
│   ├── 4_WEEK_EXECUTION_GUIDE.md            # Master 4-week timeline & deliverables
│   ├── BENCHMARK_CALIBRATION_DOC.md         # Calibration sources & methodology
│   ├── DECISION_LOG.md                      # Architectural & interface decisions (DEC-001 … DEC-015)
│   ├── MODEL_SHIFT_AND_LITERATURE_BASIS.md  # YOLOv8n -> YOLO26n shift + academic references
│   ├── PROJECT_DECISIONS_AND_EXPLANATIONS.md # Plain-English architecture & thesis guide
│   ├── TEAM_MEMBER_PLAYBOOKS.md             # Step-by-step weekly tasks per member
│   ├── TEAM_ROLES_AND_CONTRIBUTIONS.md      # Role rationale & dependency map
│   ├── quantization_results.md              # Week 2 FP32 vs. INT8 accuracy & CPU timing report
│   ├── reference_preprocess.py              # Reference pre/post-processing recipe from the model handoff
│   ├── thesis_methodology_co_design_rationale_hardware_transition_plan.md # Co-design & physical board transition plan
│   ├── references/                          # Canonical literature index, IEEEtran BibTeX & 9 open-access PDFs
│   │   ├── REFERENCE_INDEX.md               # Paper-to-claim index + Hardware Profile Provenance Table
│   │   ├── references.bib                   # Overleaf-ready IEEEtran BibTeX bibliography
│   │   └── pdfs/                            # Verified open-access arXiv / MDPI / IJERT PDFs (<10 MB each)
│   ├── figures/                             # Generated publication figures (plot_results.py)
│   └── samples/                             # Annotated sample detections
├── models/                           # YOLO26n: cap_best.pt, cap_fp32.onnx, cap_int8.onnx
├── vision/
│   ├── __init__.py                   # Exports BaseAccelerator, preprocess, postprocess, decide
│   ├── base_accelerator.py           # Abstract BaseAccelerator: infer() + infer_async()
│   ├── preprocess.py                 # Gray conversion, letterbox, normalization, 3-channel replicate
│   ├── postprocess.py                # NMS-free [1, 300, 6] confidence filter & coordinate rescale
│   └── decision.py                   # CAP_OK / NO_CAP_DEFECT classification
├── pipelines/
│   ├── __init__.py
│   ├── common.py                     # Shared stage loading, timing, and CLI helpers for Configs 1–4
│   ├── simulated_accelerator.py      # Timing-calibrated ONNX accelerator wrapper (cached replay + live)
│   ├── config1_seq_cpu.py            # Sequential CPU-only baseline
│   ├── config2_seq_accel.py          # Sequential CPU + Accelerator
│   ├── config3_pipelined.py          # 3-stage bounded-queue pipeline
│   └── config4_async_opt.py          # Async double-buffered + multi-worker CPU
├── simulator/
│   ├── __init__.py
│   └── architecture_sim.py           # Deterministic SimPy discrete-event model
├── benchmarks/
│   ├── __init__.py
│   ├── evaluate_quantization.py      # Reproducible FP32 vs. INT8 accuracy, samples & timing
│   ├── quantize_static_int8.py       # Calibrated QDQ Static PTQ generator for cap_int8.onnx
│   ├── metrics_logger.py             # Per-frame timing, RSS memory, CPU & accelerator utilization
│   ├── run_experiments.py            # Automated multi-platform experiment runner
│   ├── plot_results.py               # Publication-ready figure generator
│   └── results/                      # CSV / JSON experiment outputs
├── demo.py                           # 1-command Config 1 vs. Config 4 live comparison demo
├── requirements.txt
├── SESSION_HANDOFF.md                # Agent routing map, completed status & next tasks
└── README.md
```

Acquisition is performed inline inside `pipelines/common.py` (preloading `cv2.imread` + calibrated `acquisition` stage timing). Run `python demo.py` at the repo root for a 20-frame live Config 1 vs. Config 4 comparison across both platforms.

---

## Quickstart Setup (All Team Members)

1. Install **Python 3.11–3.12** (avoid 3.13+ for prebuilt wheel compatibility), **Git**, and **VS Code** (with the Microsoft **Python** extension).
2. Create and activate a virtual environment:
   ```bash
   # Windows PowerShell (explicitly using Python 3.12):
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1
   # macOS / Linux / WSL:
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. **Git workflow rule:** Never push directly to `main`. Create a feature branch (`git checkout -b memberX-feature`), commit often, and open a Pull Request for Member 1 to review and merge.

---

## Locked Stage & Interface Contracts

All components **must** conform to the following exact signatures:

### 1. Vision Stages (`vision/`)

* **`vision/preprocess.py`**
  ```python
  def preprocess(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
  ```
  * **Input:** `frame_bgr` — BGR image (`np.ndarray`, `uint8`, shape `(H, W, 3)`).
  * **Behavior (4 steps):** (1) BGR $\rightarrow$ grayscale (`0.299 R + 0.587 G + 0.114 B`, i.e. `cv2.COLOR_BGR2GRAY`); (2) letterbox to `640x640` with pad value `114`; (3) `float32 / 255.0`; (4) replicate the gray plane into 3 channels.
  * **Returns:** `(input_tensor, ratio, (pad_w, pad_h))` where `input_tensor` has shape `(1, 3, 640, 640)` and dtype `np.float32`.
  * **Reference:** `docs/reference_preprocess.py`; golden outputs in `data/golden/expected_outputs.json`.

* **`vision/postprocess.py`**
  ```python
  def postprocess(
      raw_output: np.ndarray,
      ratio: float,
      pad: tuple[int, int],
      conf_thresh: float = 0.5,
  ) -> list[dict]:
  ```
  * **Input:** `raw_output` of shape `(1, 300, 6)` — rows `[x1, y1, x2, y2, conf, class_id]` in 640x640 letterboxed pixels (NMS-free YOLO26n end-to-end head).
  * **Behavior:** Keep rows with `conf >= conf_thresh`, undo letterbox (`(x - pad_w) / ratio`, `(y - pad_h) / ratio`). **No `cv2.dnn.NMSBoxes`.**
  * **Returns:** List of detection dicts `{"bbox": [x1, y1, x2, y2], "conf": float, "class_id": int}`.

* **`vision/decision.py`**
  ```python
  def decide(detections: list[dict]) -> str:
  ```
  * **Classes:** `0: cap_missing`, `1: cap_ok`.
  * **Returns:** `"NO_CAP_DEFECT"` (REJECT) if any `class_id == 0`; otherwise `"CAP_OK"` (PASS) if any `class_id == 1`; `"NO_CAP_DEFECT"` (REJECT, fail-safe) for empty detections.
  * **Both branches are testable on real data:** of the 62 images, 15 are expected `CAP_OK` and 47 `NO_CAP_DEFECT` (46 with a missing cap + 1 empty-label frame) — see `expected_decision` in `data/sample_labels.json`.

### 2. Accelerator Adapter (`vision/base_accelerator.py`)

* **`BaseAccelerator.infer`** (abstract)
  ```python
  def infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
  ```
  * **Input:** `input_tensor` of shape `(1, 3, 640, 640)` (`np.float32`).
  * **Returns:** `(raw_output, timing_dict)` where `raw_output` is the `(1, 300, 6)` YOLO26n output and:
    ```python
    {"h2d_ms": float, "infer_ms": float, "d2h_ms": float, "total_accel_ms": float}
    ```
* **`BaseAccelerator.infer_async`** (default implementation, overridable)
  ```python
  def infer_async(self, input_tensor: np.ndarray) -> concurrent.futures.Future:
  ```
  * Submits `infer()` to a single per-accelerator worker thread (FIFO, one physical accelerator); `future.result()` returns the same `(raw_output, timing_dict)` tuple. Call `close()` to release the worker. Used by Config 4.
* **Adapter Swapability:** `SimulatedAccelerator` (VS Code laptop simulation), `VartDPUAccelerator` (KV260 deployment), and `HailoAccelerator` (RPi 5 + Hailo-8 deployment) all implement `BaseAccelerator`.

### 3. `SimulatedAccelerator` (`pipelines/simulated_accelerator.py`)

```python
SimulatedAccelerator(profile_name: str, model_path: str = "models/cap_int8.onnx", use_cache: bool = True)
```
* Holds a single `threading.Lock()` (one DPU / one Hailo-8) for the calibrated accelerator time: **~14.3 ms** (`kv260_dpu` = 1.5 + 12.0 + 0.8) and **~5.6 ms** (`rpi5_hailo8` = 1.2 + 3.8 + 0.6).
* `use_cache=True` (benchmarking): the real ONNX output for each distinct tensor is computed once **outside** the timed lock (or up front via `warmup_cache(tensors)`) and replayed; the lock is held for exactly the calibrated time using `_precise_wait()` (coarse sleep + 2 ms `perf_counter` busy-wait, so the 15.6 ms Windows timer tick cannot overshoot a 5.6 ms target).
* `use_cache=False` (parity tests / demos): real inference runs inside the lock every call and is padded up to the calibrated time (laptop CPU inference may exceed it).

### 4. Metrics Logger (`benchmarks/metrics_logger.py`)

```python
def log_frame(
    self,
    frame_id: int,
    t_acq_start: float,
    t_pre_start: float,
    t_pre_end: float,
    t_xfer_ms: float,
    t_infer_start: float,
    t_infer_end: float,
    t_post_start: float,
    t_post_end: float,
    decision: str,
) -> None:

def save(self) -> dict:
```
*(Logs `t_infer_start`/`t_infer_end` per frame and exports `{platform}_{config}_frames.csv` + `{platform}_{config}_summary.json` including `fps`, `avg_e2e_ms`, `p95_e2e_ms`, `avg_infer_ms`, `avg_xfer_ms`, `cpu_util_pct`, `accel_util_pct`, and `peak_mem_mb`.)*

---

## Hardware Profiles (`config/hardware_profiles.json`)

| Parameter | `kv260_dpu` (AMD Kria KV260) | `rpi5_hailo8` (RPi 5 + Hailo-8) |
| :--- | :--- | :--- |
| **CPU** | 4× ARM Cortex-A53 @ 1.5 GHz | 4× ARM Cortex-A76 @ 2.4 GHz |
| **Accelerator** | FPGA DPU B4096 (1 runner) | Hailo-8 26 TOPS (1 runner) |
| **Interconnect** | AXI DMA | PCIe Gen3 x1 |
| **Acquisition** | 2.0 ms | 1.5 ms |
| **Preprocess (1 core)** | 10.5 ms | 3.2 ms |
| **CPU FP32 Inference** | 220.0 ms | 68.0 ms |
| **H2D + Infer + D2H (accelerator stage)** | 1.5 + 12.0 + 0.8 = **14.3 ms** | 1.2 + 3.8 + 0.6 = **5.6 ms** |
| **Postprocess (1 core, NMS-free)** | 1.0 ms | 0.4 ms |
| **Decision** | 0.2 ms | 0.1 ms |
| **Power (Idle / CPU / Accel)** | 4.5 W / +3.0 W / +3.5 W | 3.0 W / +3.2 W / +2.5 W |

See [docs/BENCHMARK_CALIBRATION_DOC.md](docs/BENCHMARK_CALIBRATION_DOC.md) for calibration methodology, [docs/references/REFERENCE_INDEX.md](docs/references/REFERENCE_INDEX.md) for the parameter-by-parameter provenance table, local PDFs, and Overleaf BibTeX ([docs/references/references.bib](docs/references/references.bib)), and [docs/DECISION_LOG.md](docs/DECISION_LOG.md) for architectural decisions.

---

## Dataset & Benchmark Frame Count

* 62 real V Cola can images (within the 50–100 target) in `data/sample_images/`; Configs 1–4 loop them to **100 frames per trial** (3 trials per config per platform).
* Ground truth: 61 `cap_missing` + 61 `cap_ok` boxes; one image has no labeled objects.

---

## Current Status & Next Steps

* **Completed:**
  * Repository scaffolded, Python `3.12.10` `.venv` verified with all `requirements.txt` packages.
  * YOLO26n models in `models/`: `cap_best.pt` (5.2 MB), `cap_fp32.onnx` (9.4 MB, opset 18, static, NMS-free), `cap_int8.onnx` (2.90 MB, calibrated Static PTQ `QuantFormat.QDQ`); both ONNX models verified on `CPUExecutionProvider` with output `[1, 300, 6]`.
  * `data/sample_labels.json` rebuilt from `data/valid_labels/` (both classes represented).
  * **Member 2 (`vision/` + Quantization Study):** `vision/preprocess.py`, `vision/postprocess.py`, and `vision/decision.py` implemented and verified 100% against `data/golden/expected_outputs.json` (`0.05 px` max box diff); `benchmarks/quantize_static_int8.py` + `benchmarks/evaluate_quantization.py` executed across all 62 V Cola images (`98.09%` FP32 vs. `98.72%` Static PTQ INT8 `mAP@50`, `95.16%` frame decision accuracy on both, `96.77%` FP32-vs-INT8 agreement, `0.9713` mean box IoU, `2.72 ms` `preprocess` vs. `0.088 ms` NMS-free `postprocess` = `31.0×` ratio), 5 side-by-side samples saved to `docs/samples/`, and full 3-way report published in [docs/quantization_results.md](docs/quantization_results.md).
  * **Member 3 (`pipelines/`):** `SimulatedAccelerator`, `pipelines/common.py`, and Configs 1–4 (`config1_seq_cpu.py` through `config4_async_opt.py` with `DoubleBufferedAccelerator`) implemented and verified (direct-script and module execution).
  * **Member 4 (`simulator/architecture_sim.py`):** SimPy discrete-event model (`4` ARM cores, `1` bus, `1` accelerator, 4% Gaussian jitter) + `--sweep` over queue depths `{1, 2, 4, 8, 16}` and preprocessing workers `{1, 2, 3, 4}` implemented and validated within **`0.00%–0.74%`** FPS error against the live Python pipelines.
  * **Member 5 (`benchmarks/` & `demo.py`):** `MetricsLogger` (thread-safe CSV/JSON export, `psutil` RSS, `cpu_util_pct`, `accel_util_pct`), `run_experiments.py` (3 trials × 100 frames per config per platform), `plot_results.py` (5 300-DPI figures saved in `docs/figures/`), and `demo.py` (`18.2×` speedup on `kv260_dpu`, `17.4×–17.5×` on `rpi5_hailo8`) executed and verified (`DEC-016`):
    * `kv260_dpu`: Config 1 `4.28 FPS` (`233.75 ms` E2E) → Config 2 `35.62 FPS` (`28.05 ms`) → Config 3 `69.15 FPS` (`77.06 ms`) → Config 4 `81.94 FPS` (`102.73 ms`, `98.33%` accel util, `137.79 mJ/frame`).
    * `rpi5_hailo8`: Config 1 `13.63 FPS` (`73.29 ms` E2E) → Config 2 `92.22 FPS` (`10.83 ms`) → Config 3 `175.37 FPS` (`31.17 ms`) → Config 4 `256.99 FPS` (`32.43 ms`, `97.66%` accel util, `37.81 mJ/frame`).
* **Next (Remaining Deliverables):**
  * Write the formal **Literature Review** using [`docs/references/REFERENCE_INDEX.md`](docs/references/REFERENCE_INDEX.md) and [`docs/references/references.bib`](docs/references/references.bib).
  * Optional: Add the KV260 FPGA-preprocessing What-If sweep (`preprocess_1_core`: `10.5 ms` → `1.5 ms`) to `simulator/architecture_sim.py`.
  * Assemble final IEEE-style paper, slides, and transition to physical KV260 / RPi 5 + Hailo-8 measurements in the follow-on thesis phase.
