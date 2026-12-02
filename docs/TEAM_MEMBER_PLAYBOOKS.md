# Step-by-Step Team Playbooks: CPU-FPGA & Edge NPU Pipeline Optimization

**Project:** Real-Time YOLOv8 Cap Inspection Pipeline (AMD Kria KV260 vs. Raspberry Pi 5 + Hailo-8 26 TOPS)  
**Environment:** VS Code + Python 3.11 or 3.12 (No Vivado, Vitis AI, or Hailo Dataflow Compiler required)  
**Duration:** 4 Weeks | **Team Size:** 5 Members  
**Profile Keys (`config/hardware_profiles.json`):** `kv260_dpu` and `rpi5_hailo8`

---

## Step 0: Shared Setup & Git Workflow (All 5 Members — Day 1)

Every team member must complete these exact steps before writing any code.

### 0.1 Environment Setup
1. **Install Python 3.11 or 3.12:**
   * Avoid Python 3.13+ (including 3.15) because `onnxruntime` and `ultralytics` prebuilt wheels may fail to install.
   * On Windows, check **"Add python.exe to PATH"** during installation.
2. **Install Git and VS Code**, then open VS Code Extensions (`Ctrl+Shift+X`) and install the **Python** extension (by Microsoft).
3. **Clone the repository** in VS Code's integrated terminal (`Ctrl+\``):
   ```bash
   git clone https://github.com/abdullah3ashry/bottle-inspection-pipeline.git
   cd bottle-inspection-pipeline
   ```
4. **Create and activate the virtual environment (`.venv`):**
   ```bash
   # Windows PowerShell (explicitly using Python 3.12):
   py -3.12 -m venv .venv
   .venv\Scripts\Activate.ps1

   # macOS / Linux / WSL:
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
5. **Install dependencies and verify:**
   ```bash
   pip install -r requirements.txt
   python -c "import vision.base_accelerator, simpy, cv2, onnxruntime; print('Setup OK')"
   ```
6. **Select the interpreter in VS Code:** Press `Ctrl+Shift+P` $\rightarrow$ type `Python: Select Interpreter` $\rightarrow$ select `.venv`.

### 0.2 How to Submit Your Work (Git Workflow)
Never push directly to `main`. Every time you start a task:
```bash
# 1. Get the latest main branch
git checkout main
git pull origin main

# 2. Create your feature branch (e.g., member2-vision-stages)
git checkout -b memberX-task-name

# 3. Edit ONLY your assigned files, then stage and commit
git add <your_changed_files>
git commit -m "Clear description of what you implemented"

# 4. Push your branch to GitHub
git push -u origin memberX-task-name
```
Then open the GitHub repository in your browser, click **Compare & pull request**, and assign **Member 1** as the reviewer.

---

## Member 1: Lead, Repo Setup & Hardware Calibration

**Goal:** Maintain the repository, lock down interfaces, review Pull Requests, and keep the thesis documentation (`BENCHMARK_CALIBRATION_DOC.md` and `DECISION_LOG.md`) up to date.

### Week 1: Repo, Contracts & Calibration (Mostly Complete)
* **What to do:**
  1. Ensure `config/hardware_profiles.json` uses the exact keys `kv260_dpu` and `rpi5_hailo8`.
  2. Ensure `vision/base_accelerator.py` defines:
     ```python
     from abc import ABC, abstractmethod
     import numpy as np

     class BaseAccelerator(ABC):
         @abstractmethod
         def infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
             """Takes (1, 3, 640, 640) float32 tensor, returns (raw_output, timing_dict)."""
             pass
     ```
  3. Push `main` to GitHub and invite Members 2–5 under **Settings $\rightarrow$ Collaborators**.
  4. Verify all 6 benchmark links in `docs/BENCHMARK_CALIBRATION_DOC.md`.
* **How to verify:**
  ```bash
  python -c "import json; d=json.load(open('config/hardware_profiles.json')); print(list(d['profiles'].keys()))"
  ```
  Expected output: `['kv260_dpu', 'rpi5_hailo8']`.

### Week 2–3: PR Reviews & Architectural Audit
* **How to review a teammate's PR:**
  1. On GitHub, check **Files changed** to confirm they only modified their assigned files and followed the function signatures in `README.md`.
  2. Pull their branch locally to test: `git fetch origin && git checkout <branch-name>` and run their verification command.
  3. Merge via **Squash and merge** on GitHub, then notify the team in chat to run `git pull origin main`.
* **What to log in `docs/DECISION_LOG.md`:** Record every major design choice (e.g., chosen `queue_depth`, number of CPU worker threads in Config 4, why NMS stays on CPU) with a 2-sentence justification for the thesis.

### Week 4: Final Integration & Paper
* Clone the repo into a fresh folder, create a clean `.venv`, and run `python benchmarks/run_experiments.py` to confirm zero broken imports or hardcoded file paths.
* Write the **Introduction, Target Hardware Architectures (KV260 vs. RPi 5 + Hailo-8), and Calibration Methodology** sections of the paper.

---

## Member 2: Vision & YOLOv8 Engineer

**Goal:** Export the existing cap-detection YOLOv8 model to FP32 and INT8 ONNX, implement `vision/preprocess.py`, `vision/postprocess.py`, and `vision/decision.py`, and measure quantization accuracy. **No new dataset collection or retraining.**

### Week 1: Model Export & Vision Stages
> **Pre-loaded on `main`:** Steps 1–3 below are **already DONE** using the interim `yolov8s.pt` surrogate model (`models/cap_best.pt`, `models/cap_fp32.onnx`, `models/cap_int8.onnx`, 60 COCO `val2017` bottle images in `data/sample_images/`, and ground-truth boxes in `data/sample_labels.json`). **Do not re-export or overwrite these files**—start directly at Step 4!

1. **[DONE] Add files:** Interim `yolov8s.pt` weights are already saved at `models/cap_best.pt` (`21.54 MB`), and 60 real COCO `val2017` bottle images + `data/sample_labels.json` are already in `data/`.
2. **[DONE] Export FP32 ONNX (static $640 \times 640$, no embedded NMS):** `models/cap_fp32.onnx` (`42.79 MB`, output shape `(1, 84, 8400)`) is already exported and verified on `CPUExecutionProvider`.
3. **[DONE] Export INT8 ONNX (to simulate KV260 Vitis AI / Hailo-8 quantization):** `models/cap_int8.onnx` (`10.99 MB`, `quantize_dynamic` with `QuantType.QUInt8`) is already generated and verified on `CPUExecutionProvider`.
4. **How to implement `vision/preprocess.py`:**
   * Signature: `preprocess(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]`
   * Steps inside the function:
     1. Compute `ratio = min(640 / h, 640 / w)` and new unpadded size `(new_w, new_h)`.
     2. Resize with `cv2.resize(frame_bgr, (new_w, new_h))`.
     3. Compute padding `pad_w = (640 - new_w) // 2`, `pad_h = (640 - new_h) // 2` and apply `cv2.copyMakeBorder(..., cv2.BORDER_CONSTANT, value=(114, 114, 114))`.
     4. Convert BGR $\rightarrow$ RGB (`cv2.cvtColor`), divide by `255.0` (`np.float32`), transpose `(2, 0, 1)` (`HWC` $\rightarrow$ `CHW`), and add batch dim `np.expand_dims(..., axis=0)` $\rightarrow$ shape `(1, 3, 640, 640)`.
     5. Return `(tensor, ratio, (pad_w, pad_h))`.
5. **How to implement `vision/postprocess.py`:**
   * Signature: `postprocess(raw_output: np.ndarray, ratio: float, pad: tuple[int, int], conf_thresh: float = 0.25, iou_thresh: float = 0.45) -> list[dict]`
   * Steps inside the function:
     1. Squeeze batch dim and transpose `(4 + num_classes, 8400)` $\rightarrow$ `(8400, 4 + num_classes)`.
     2. Extract class scores `preds[:, 4:]`, find `class_ids = np.argmax(scores, axis=1)` and `confs = np.max(scores, axis=1)`.
     3. Filter rows where `confs >= conf_thresh`.
     4. Convert `[cx, cy, w, h]` to `[x, y, w, h]` (top-left corner) for `cv2.dnn.NMSBoxes(boxes, confs, conf_thresh, iou_thresh)`.
     5. For each surviving index, undo padding (`x - pad_w`, `y - pad_h`), divide by `ratio`, and append `{"bbox": [x1, y1, x2, y2], "conf": float(conf), "class_id": int(cid)}`.
6. **How to implement `vision/decision.py`:**
   * Signature: `decide(detections: list[dict]) -> str`
   * Check if any detection has `class_id == 39` (COCO `"bottle"` for the interim `yolov8s` model). Return `"CAP_OK"` if found, otherwise `"NO_CAP_DEFECT"`. *(Note: When the custom cap model replaces `cap_best.pt` later, only this `class_id` constant changes.)*
* **How to verify Week 1:** Write a 15-line test at the bottom of `decision.py` (`if __name__ == "__main__":`) that loads 1 image from `data/sample_images/`, runs `preprocess` $\rightarrow$ `onnxruntime.InferenceSession("models/cap_fp32.onnx")` $\rightarrow$ `postprocess` $\rightarrow$ `decide`, and prints `"CAP_OK"`. **Negative-case note:** All 60 COCO images in `data/sample_images/` contain bottles, so also test a blank or non-bottle image locally to confirm the `"NO_CAP_DEFECT"` branch works cleanly.

### Week 2: Quantization Accuracy & Local Timing Ratio
1. Run all images in `data/sample_images/` through both `cap_fp32.onnx` and `cap_int8.onnx` (ground-truth `[x1, y1, x2, y2]` boxes for `class_id == 39` are already provided in `data/sample_labels.json`).
2. Draw bounding boxes on 5 sample images using `cv2.rectangle` and save them to `docs/samples/` to visually confirm parity.
3. Save a Markdown table in `docs/quantization_results.md` comparing FP32 vs. INT8 Precision, Recall, F1 (or mAP@50 using `data/sample_labels.json`), and average local `preprocess` / `postprocess` times (ms).

### Week 3–4: Optimization Support & Paper
* If Member 5's profiling shows `postprocess.py` is slow, vectorize the coordinate math in NumPy (avoid Python `for` loops over all 8400 anchors).
* Write the **Inspection Pipeline Stages (5.1–5.5) and Quantization Accuracy Analysis** sections of the paper.

---

## Member 3: Pipeline & Concurrency Engineer

**Goal:** Implement `SimulatedAccelerator` and the 4 runnable Python pipeline configurations (`config1_seq_cpu.py` through `config4_async_opt.py`).

### Week 1: `SimulatedAccelerator` Wrapper
* **File:** `pipelines/simulated_accelerator.py`
* **How to implement:**
  1. Inherit from `BaseAccelerator` (`from vision.base_accelerator import BaseAccelerator`).
  2. In `__init__(self, profile_name: str, model_path: str = "models/cap_int8.onnx")`:
     * Load `config/hardware_profiles.json` and read `profiles[profile_name]["stage_latencies_ms"]`.
     * Store `h2d_ms`, `infer_ms`, and `d2h_ms`.
     * Initialize `self._lock = threading.Lock()` (models 1 physical DPU or Hailo-8 chip).
     * Initialize `self.session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])`.
  3. In `infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]`:
     * Acquire `with self._lock:`:
       * Record `t_start = time.perf_counter()`.
       * Run `raw_output = self.session.run(None, {self.input_name: input_tensor})[0]`.
       * Compute `target_s = (self.h2d_ms + self.infer_ms + self.d2h_ms) / 1000.0`.
       * Compute `elapsed = time.perf_counter() - t_start`.
       * If `elapsed < target_s`: `time.sleep(target_s - elapsed)`.
       * Return `raw_output, {"h2d_ms": self.h2d_ms, "infer_ms": self.infer_ms, "d2h_ms": self.d2h_ms, "total_accel_ms": (time.perf_counter() - t_start) * 1000.0}`.
* **How to verify:** Run a quick test calling `SimulatedAccelerator("kv260_dpu").infer(dummy_tensor)` and confirm `total_accel_ms` is $\approx 35.3\text{ ms}$ (and $\approx 7.3\text{ ms}$ for `"rpi5_hailo8"`).

### Week 2: Baseline Configurations (Configs 1 & 2)
1. **`pipelines/config1_seq_cpu.py` (Sequential CPU-Only):**
   * Loop over `data/sample_images/` (repeating to reach `num_frames=100` if needed).
   * For each frame, record `time.perf_counter()` before and after each stage: `cv2.imread` $\rightarrow$ `preprocess` $\rightarrow$ `CPU FP32 onnxruntime` (paced to `cpu_only_inference_fp32` if simulating target CPU) $\rightarrow$ `postprocess` $\rightarrow$ `decide`.
   * Pass all timestamps to Member 5's `MetricsLogger.log_frame(...)`.
2. **`pipelines/config2_seq_accel.py` (Sequential CPU + Accelerator):**
   * Accept CLI argument `--profile` (`kv260_dpu` or `rpi5_hailo8`).
   * Identical sequential loop to Config 1, but call `SimulatedAccelerator(profile).infer(tensor)` instead of CPU inference.
   * **Verify:** No frame overlaps; `FPS` matches $\frac{1000}{T_{\text{acq}} + T_{\text{pre}} + T_{\text{transfer}} + T_{\text{infer}} + T_{\text{post}}}$.

### Week 3: Optimized Configurations (Configs 3 & 4)
1. **`pipelines/config3_pipelined.py` (3-Stage Synchronous Pipeline):**
   * Create two bounded queues: `q_pre = queue.Queue(maxsize=4)` and `q_post = queue.Queue(maxsize=4)`.
   * Launch 3 `threading.Thread` workers:
     * **Worker 1 (Preprocess):** Loads image, runs `preprocess`, puts `(frame_id, tensor, ratio, pad, timestamps)` into `q_pre`. After last frame, puts `None`.
     * **Worker 2 (Accelerator):** Loops `item = q_pre.get()`. If `item is None`, puts `None` into `q_post` and breaks. Otherwise runs `accel.infer(tensor)` and puts result into `q_post`.
     * **Worker 3 (Postprocess):** Loops `item = q_post.get()`. If `item is None`, breaks. Otherwise runs `postprocess` + `decide` and calls `logger.log_frame(...)`.
   * Call `.join()` on all 3 threads.
2. **`pipelines/config4_async_opt.py` (Asynchronous + Multi-Worker CPU):**
   * Use `concurrent.futures.ThreadPoolExecutor(max_workers=2)` (or `3`, based on Member 5's Week 2 bottleneck chart) for preprocessing/postprocessing so multiple ARM cores work in parallel.
   * Add an `infer_async` / double-buffered path in `SimulatedAccelerator` where H2D transfer of Frame $N+1$ overlaps with inference of Frame $N$ (reducing blocking transfer time to `max(0, h2d_ms - overlap)`).
   * **Verify:** Config 4 achieves higher FPS and higher accelerator utilization than Config 3, and every frame's `decision` matches Config 1.

### Week 4: Stress Testing & Paper
* Run all 4 configs for both `kv260_dpu` and `rpi5_hailo8` over 100 frames and verify zero deadlocks.
* Write the **Pipeline Execution Strategies (Configs 1–4) and Concurrency Design** section of the paper.

---

## Member 4: Architecture Simulator (`SimPy`)

**Goal:** Build `simulator/architecture_sim.py` to deterministically model KV260 and RPi 5 + Hailo-8 latency, FPS, utilization, and energy in virtual time.

### Week 1: Resource Skeleton
* **File:** `simulator/architecture_sim.py`
* **How to implement:**
  1. Load `config/hardware_profiles.json` for a given `profile_name` (`kv260_dpu` or `rpi5_hailo8`).
  2. Create a `simpy.Environment()` and 3 hardware resources:
     ```python
     arm_cpu = simpy.Resource(env, capacity=profile["cpu"]["cores"])       # 4 cores
     bus = simpy.Resource(env, capacity=1)                                 # AXI DMA or PCIe
     accelerator = simpy.Resource(env, capacity=profile["accelerator"]["num_runners"]) # 1
     ```
  3. Write a helper `jitter(mean_ms, pct=0.04)` using `random.seed(42)` and `max(0.05, random.gauss(mean_ms, mean_ms * pct))` so simulations are realistic and reproducible.

### Week 2: Baseline Models (Configs 1 & 2)
* **Config 1 (Sequential CPU):** A single SimPy process loops `for i in range(num_frames):` requesting `arm_cpu` for `acquisition`, `preprocess_1_core`, `cpu_only_inference_fp32`, `postprocess_1_core`, and `decision` one after another.
* **Config 2 (Sequential CPU + Accelerator):** Same single loop, but requests `arm_cpu` (acq + pre) $\rightarrow$ `bus` (H2D) $\rightarrow$ `accelerator` (INT8 infer) $\rightarrow$ `bus` (D2H) $\rightarrow$ `arm_cpu` (post + decision).
* **Track metrics:** Accumulate `cpu_busy_ms`, `bus_busy_ms`, and `accel_busy_ms` around every `yield env.timeout(dt)` call.
* **Formulas to compute at end of simulation (`total_ms = env.now`):**
  * Throughput: $\text{FPS} = \frac{N_{\text{frames}}}{T_{\text{total}} / 1000}$
  * Utilization: $\text{Util}_{\text{CPU}} = \frac{T_{\text{CPU,busy}}}{4 \cdot T_{\text{total}}} \times 100$, $\quad \text{Util}_{\text{accel}} = \frac{T_{\text{accel,busy}}}{T_{\text{total}}} \times 100$
  * Energy per image (Joules):
    $$E_{\text{frame}} = \frac{P_{\text{idle}} \cdot T_{\text{total}} + P_{\text{CPU,inc}} \cdot T_{\text{CPU,busy}} + P_{\text{accel,inc}} \cdot T_{\text{accel,busy}}}{1000 \cdot N_{\text{frames}}}$$

### Week 3: Pipelined, Async & Design-Space Sweeps
1. **Config 3 (Pipelined):** Use `simpy.Store(env, capacity=queue_depth)` between 3 independent `env.process(...)` loops (Preprocess worker, Accelerator worker, Postprocess worker).
2. **Config 4 (Async + Multi-Core + Double-Buffered):**
   * Spawn 2–3 Preprocess/Postprocess SimPy processes sharing `arm_cpu` (4 cores).
   * Separate `bus` (H2D transfer) into its own stage/process before `accelerator` so Frame $N+1$ transfers over AXI/PCIe while Frame $N$ executes on the DPU/Hailo-8.
3. **Add `--sweep` CLI flag:**
   * Sweep `queue_depth` $\in \{1, 2, 4, 8, 16\}$ for both `kv260_dpu` and `rpi5_hailo8`.
   * Run a **KV260 FPGA-Preprocessing What-If** (reduce `preprocess_1_core` from `10.5 ms` to `1.5 ms` to model moving resize/norm to FPGA fabric).
   * Save all outputs to `benchmarks/results/simpy_results.csv`.

### Week 4: Validation & Paper
* Compare `SimPy` FPS and End-to-End Latency against Member 3's live Python runs and compute:
  $$\text{Error (\%)} = \frac{\left| \text{SimPy} - \text{Measured} \right|}{\text{Measured}} \times 100$$
* Write the **Discrete-Event Performance Modeling (`SimPy`) and Design-Space Exploration** section of the paper.

---

## Member 5: Benchmarking, Metrics & Report Lead

**Goal:** Build `metrics_logger.py`, `run_experiments.py`, `plot_results.py`, and `demo.py`, and lead the final results compilation.

### Week 1: `MetricsLogger` Utility
* **File:** `benchmarks/metrics_logger.py`
* **How to implement:**
  1. Class `MetricsLogger(platform: str, config_name: str, output_dir: str = "benchmarks/results")`.
  2. Method `log_frame(frame_id, t_acq_start, t_pre_start, t_pre_end, t_xfer_ms, t_infer_start, t_infer_end, t_post_start, t_post_end, decision)`:
     * Append a dictionary row to `self.records` (protect with a `threading.Lock()` so Configs 3 & 4 are thread-safe).
     * Sample current RAM via `psutil.Process().memory_info().rss / (1024 * 1024)` and track `self.peak_mem_mb`.
  3. Method `save()`:
     * Write per-frame CSV to `benchmarks/results/{platform}_{config_name}_frames.csv` using `pandas.DataFrame(self.records).to_csv(...)`.
     * Compute and write summary JSON (`avg_e2e_ms`, `p95_e2e_ms`, `avg_infer_ms`, `avg_xfer_ms`, `fps`, `accel_util_pct`, `peak_mem_mb`).

### Week 2: Baseline Profiling
* Run Member 3's `config1_seq_cpu.py` and `config2_seq_accel.py` for both `kv260_dpu` and `rpi5_hailo8` (100 frames each).
* Plot a **Stage Breakdown Stacked Bar Chart** (`Acquire`, `Preprocess`, `Transfer`, `Inference`, `Postprocess`) and share it with Member 3 to guide Config 4's thread allocation.

### Week 3: Automated Experiment Runner
* **File:** `benchmarks/run_experiments.py`
* **How to implement:**
  1. Loop over `platforms = ["kv260_dpu", "rpi5_hailo8"]` and `configs = ["config1", "config2", "config3", "config4"]`.
  2. Run each Python pipeline (3 trials per config, 100 frames per trial) and run Member 4's `architecture_sim.py` (including `--sweep`).
  3. Aggregate all averages into `benchmarks/results/master_summary.csv`.

### Week 4: Publication Plots & Live Demo
1. **`benchmarks/plot_results.py`:** Read `master_summary.csv`, `simpy_results.csv`, and `*_frames.csv` to save 5 high-resolution (300 DPI) PNGs in `docs/figures/`:
   * `fig1_latency_comparison.png`: Grouped bar chart of End-to-End Latency vs. Inference Latency (Configs 1–4, both platforms).
   * `fig2_fps_scaling.png`: Throughput (FPS) scaling across Configs 1–4 (KV260 vs. RPi 5 + Hailo-8).
   * `fig3_gantt_overlap.png`: Horizontal bar Gantt chart (`plt.barh`) of 5 consecutive frames in Config 2 vs. Config 4 showing stage overlap.
   * `fig4_util_energy.png`: Dual-panel chart of Accelerator Utilization (%) and Energy per Frame (mJ).
   * `fig5_simpy_validation_sweep.png`: SimPy vs. Measured error bars + Queue-Depth / FPGA-Preprocessing sweep curves.
2. **`demo.py`:** A 1-command script (`python demo.py`) that runs 20 sample can images through Config 1 vs. Config 4 for both platforms and prints a clean live comparison table (FPS, Speedup, Cap Decisions) in the VS Code terminal.
3. Compile the **Experimental Results, Bottleneck Analysis, and Final Slides/Paper** with Members 1–4.

---

## Weekly Sync Checkpoints (15-Minute Team Standup)

* **End of Week 1:** Everyone's `.venv` works on Python 3.11/3.12; `cap_fp32.onnx` & `cap_int8.onnx` exported; `vision/`, `SimulatedAccelerator`, `MetricsLogger`, and `SimPy` skeleton merged to `main`.
* **End of Week 2:** Configs 1 & 2 benchmarked on `kv260_dpu` and `rpi5_hailo8`; bottleneck chart shared; FP32 vs. INT8 accuracy logged in `docs/quantization_results.md`.
* **End of Week 3 (Code Freeze):** Configs 3 & 4 running with verified FPS speedup; `SimPy` sweeps complete; `run_experiments.py` executes cleanly.
* **End of Week 4:** All 5 figures in `docs/figures/`, SimPy validation error computed, final paper assembled, and `demo.py` rehearsed.