# Step-by-Step Team Playbooks: CPU-FPGA & Edge NPU Pipeline Optimization

**Project:** Real-Time YOLO26n V Cola Cap Inspection Pipeline (AMD Kria KV260 vs. Raspberry Pi 5 + Hailo-8 26 TOPS)  
**Model:** Custom 2-class grayscale **YOLO26n** (`0: cap_missing`, `1: cap_ok`), static `640x640`, NMS-free output `[1, 300, 6]`  
**Environment:** VS Code + Python 3.11 or 3.12 (No Vivado, Vitis AI, or Hailo Dataflow Compiler required)  
**Duration:** 4 Weeks | **Team Size:** 5 Members  
**Profile Keys (`config/hardware_profiles.json`):** `kv260_dpu` (`14.3 ms` accel stage) and `rpi5_hailo8` (`5.6 ms` accel stage)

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

**Goal:** Maintain the repository, lock down interfaces, review Pull Requests, and keep the thesis documentation (`BENCHMARK_CALIBRATION_DOC.md`, `MODEL_SHIFT_AND_LITERATURE_BASIS.md`, and `DECISION_LOG.md`) up to date.

### Week 1: Repo, Contracts & Calibration [COMPLETE]
* **Completed on `main`:**
  1. `config/hardware_profiles.json` defines calibrated `kv260_dpu` (`14.3 ms` total accel stage, `1.0 ms` NMS-free postprocess) and `rpi5_hailo8` (`5.6 ms` total accel stage, `0.4 ms` NMS-free postprocess) for **YOLO26n**.
  2. `vision/base_accelerator.py` defines `BaseAccelerator` with abstract `infer(input_tensor) -> tuple[np.ndarray, dict[str, float]]` and a default `infer_async(input_tensor) -> concurrent.futures.Future` (plus `close()`) for Config 4.
  3. Output directories `docs/figures/`, `docs/samples/`, and `benchmarks/results/` are tracked with `.gitkeep`.
  4. Verified vendor and academic citations in `docs/BENCHMARK_CALIBRATION_DOC.md` and `docs/MODEL_SHIFT_AND_LITERATURE_BASIS.md`.
* **How to verify:**
  ```bash
  python -c "import json; d=json.load(open('config/hardware_profiles.json')); print(d['metadata']['model']['name'], list(d['profiles'].keys()))"
  ```
  Expected output: `YOLO26n ['kv260_dpu', 'rpi5_hailo8']`.

### Week 2–3: PR Reviews & Architectural Audit
* **How to review a teammate's PR:**
  1. On GitHub, check **Files changed** to confirm they only modified their assigned files and followed the function signatures in `README.md`.
  2. Pull their branch locally to test: `git fetch origin && git checkout <branch-name>` and run their verification command.
  3. Merge via **Squash and merge** on GitHub, then notify the team in chat to run `git pull origin main`.
* **What to log in `docs/DECISION_LOG.md`:** Record every major design choice (e.g., chosen `queue_depth`, number of CPU worker threads in Config 4, why YOLO26n's NMS-free head shifts CPU bottlenecks to preprocessing) with a 2-sentence justification for the thesis.

### Week 4: Final Integration & Paper
* Clone the repo into a fresh folder, create a clean `.venv`, and run `python benchmarks/run_experiments.py` to confirm zero broken imports or hardcoded file paths.
* Write the **Introduction, Target Hardware Architectures (KV260 vs. RPi 5 + Hailo-8), and Calibration Methodology** sections of the paper.

---

## Member 2: Vision & YOLO26n Engineer

**Goal:** Implement `vision/preprocess.py`, `vision/postprocess.py`, and `vision/decision.py` for our custom 2-class grayscale V Cola **YOLO26n** model, verify parity against `data/golden/expected_outputs.json`, and measure FP32 vs. INT8 quantization accuracy. **No new dataset collection or retraining.**

### Week 1: Model Export & Vision Stages [COMPLETE]
> **Completed on `main` (`DEC-012`):** All Week 1 steps below (Steps 1–6) are **DONE and verified** against all 9 golden reference photos in `data/golden/expected_outputs.json` (`max_score_err = 0.000042`, `max_box_err = 0.0498 px`) and the 3-branch CLI smoke test (`python vision/decision.py`).

1. **[DONE] Add files:** Custom trained YOLO26n weights are saved at `models/cap_best.pt` (`5.19 MB`), and 62 real V Cola validation images (`1440x1920`) + `data/sample_labels.json` (61 `cap_missing` boxes and 61 `cap_ok` boxes; 47 `NO_CAP_DEFECT` frames and 15 `CAP_OK` frames) are in `data/`.
2. **[DONE] Export FP32 ONNX (static $640 \times 640$, NMS-free end-to-end head):** `models/cap_fp32.onnx` (`9.41 MB`, opset 18, output shape `(1, 300, 6)`) is exported and verified on `CPUExecutionProvider`.
3. **[DONE] Export INT8 ONNX (to simulate KV260 Vitis AI / Hailo-8 quantization):** `models/cap_int8.onnx` (`2.90 MB`, calibrated Static PTQ `QuantFormat.QDQ` via `benchmarks/quantize_static_int8.py`, output shape `(1, 300, 6)`) is generated and verified on `CPUExecutionProvider`.
4. **[DONE] How to implement `vision/preprocess.py` (4-Step Grayscale Contract):**
   * Signature: `preprocess(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]`
   * Steps inside the function (must match `docs/reference_preprocess.py`):
     1. Convert BGR $\rightarrow$ single-channel grayscale (`0.299 R + 0.587 G + 0.114 B`) via `cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)`.
     2. Letterbox-resize to `640x640`: compute `ratio = min(640 / h, 640 / w)`, `new_w, new_h = round(w * ratio), round(h * ratio)`, resize with `cv2.resize(..., interpolation=cv2.INTER_LINEAR)`, and pad with gray `114` (`top, bottom = round(dh - 0.1), round(dh + 0.1)` and `left, right = round(dw - 0.1), round(dw + 0.1)` where `dw = (640 - new_w) / 2`, `dh = (640 - new_h) / 2`).
     3. Normalize to `float32` in `[0.0, 1.0]` (`gray640.astype(np.float32) / 255.0`).
     4. Replicate the single gray plane across 3 channels into a contiguous tensor of shape `(1, 3, 640, 640)` (`np.ascontiguousarray(np.broadcast_to(x, (1, 3) + x.shape))`).
     5. Return `(tensor, ratio, (left, top))`.
5. **[DONE] How to implement `vision/postprocess.py` (NMS-Free `[1, 300, 6]` Decoding):**
   * Signature: `postprocess(raw_output: np.ndarray, ratio: float, pad: tuple[int, int], conf_thresh: float = 0.5) -> list[dict]`
   * Steps inside the function:
     1. Extract `rows = raw_output[0]` of shape `(300, 6)`, where each row is `[x1, y1, x2, y2, conf, class_id]` in `640x640` letterboxed coordinates.
     2. Filter rows where `conf >= conf_thresh` (no `cv2.dnn.NMSBoxes` — YOLO26n's one-to-one head is natively NMS-free!).
     3. For each surviving detection, undo letterbox padding and scale: `x1 = (x1 - pad_w) / ratio`, `y1 = (y1 - pad_h) / ratio`, `x2 = (x2 - pad_w) / ratio`, `y2 = (y2 - pad_h) / ratio`.
     4. Append `{"bbox": [float(x1), float(y1), float(x2), float(y2)], "conf": float(conf), "class_id": int(cid)}`.
6. **[DONE] How to implement `vision/decision.py`:**
   * Signature: `decide(detections: list[dict]) -> str`
   * Class mapping: `0 = cap_missing`, `1 = cap_ok`.
   * Rules:
     * If **any** detection has `class_id == 0` (`cap_missing`) $\rightarrow$ return `"NO_CAP_DEFECT"` (REJECT).
     * Else if at least one detection has `class_id == 1` (`cap_ok`) $\rightarrow$ return `"CAP_OK"` (PASS).
     * If `detections` is empty $\rightarrow$ return `"NO_CAP_DEFECT"` (fail-safe REJECT).
* **How to verify Week 1:** Run against `data/golden/` photos and `data/sample_images/` (which includes **both** `CAP_OK` and `NO_CAP_DEFECT` frames) and confirm boxes and decisions match `data/golden/expected_outputs.json` and `data/sample_labels.json`.

### Week 2: Quantization Accuracy & Local Timing Ratio [COMPLETE]
> **Completed on `main` (`DEC-013`, `DEC-014`):** Automated in `benchmarks/quantize_static_int8.py` and `benchmarks/evaluate_quantization.py`, and published in [`docs/quantization_results.md`](quantization_results.md) (`98.09%` FP32 vs. `98.72%` Static PTQ INT8 `mAP@50`, `95.16%` frame decision accuracy on both, `96.77%` verdict agreement, `0.9713` mean box IoU, `2.72 ms` `preprocess` vs. `0.088 ms` NMS-free `postprocess` = `31.0×` ratio, and 5 side-by-side comparison panels in `docs/samples/`).

1. **[DONE]** Run all 62 images in `data/sample_images/` through both `cap_fp32.onnx` and `cap_int8.onnx` (pixel `[x1, y1, x2, y2]` boxes and expected frame decisions are in `data/sample_labels.json`).
2. **[DONE]** Draw bounding boxes on 5 sample images using `cv2.rectangle` and save them to `docs/samples/` to visually confirm parity.
3. **[DONE]** Save a Markdown table in `docs/quantization_results.md` comparing FP32 vs. INT8 Precision, Recall, F1 / mAP@50, frame-level decision accuracy (`CAP_OK` vs. `NO_CAP_DEFECT`), and average local `preprocess` / `postprocess` times (ms).

### Week 3–4: Optimization Support & Paper
* Confirm `postprocess.py` uses vectorized NumPy slicing over the 300 rows and verify Configs 3 & 4 match Config 1 decisions on all frames.
* Write the **YOLO26n Inspection Pipeline Stages (Grayscale Letterbox, NMS-Free Head, Decision Logic) and Quantization Accuracy Analysis** sections of the paper.

---

## Member 3: Pipeline & Concurrency Engineer

**Goal:** Maintain `SimulatedAccelerator` and implement the 4 runnable Python pipeline configurations (`config1_seq_cpu.py` through `config4_async_opt.py`).

### Week 1: `SimulatedAccelerator` Wrapper [COMPLETE]
* **File:** `pipelines/simulated_accelerator.py` (implemented on `main`)
* **How it works:**
  1. Inherits from `BaseAccelerator` (`vision.base_accelerator.BaseAccelerator`), exposing both `infer()` and `infer_async()`.
  2. `__init__(self, profile_name: str, model_path: str = "models/cap_int8.onnx", use_cache: bool = True)` loads `config/hardware_profiles.json` (`h2d_ms`, `infer_ms`, `d2h_ms`), initializes `self._lock = threading.Lock()` (models 1 physical DPU or Hailo-8 chip), and creates an `onnxruntime.InferenceSession` on `CPUExecutionProvider`.
  3. **Cached Replay + Sub-ms Timing (`use_cache=True`, default for benchmarking):** Computes the real `(1, 300, 6)` ONNX output once per unique tensor hash *outside* `self._lock` (or ahead of time via `warmup_cache(tensors)`), then holds `self._lock` for exact `target_s = (h2d_ms + infer_ms + d2h_ms) / 1000.0` using `_precise_wait()` (sleeps `duration - 2 ms`, then busy-waits on `time.perf_counter()` so Windows' 15.6 ms timer tick never overshoots `5.6 ms`).
  4. **Uncached Live Mode (`use_cache=False`):** Runs `self.session.run(...)` inside the lock on every frame for functional parity checks and demos.
* **How to verify:**
  ```bash
  python -c "import numpy as np; from pipelines.simulated_accelerator import SimulatedAccelerator as S; x=np.zeros((1,3,640,640),np.float32); a=S('kv260_dpu'); a.warmup_cache([x]); print('kv260:', a.infer(x)[0].shape, round(a.infer(x)[1]['total_accel_ms'],2)); b=S('rpi5_hailo8'); b.warmup_cache([x]); print('hailo8:', b.infer(x)[0].shape, round(b.infer(x)[1]['total_accel_ms'],2))"
  ```
  Confirm output shape is `(1, 300, 6)` and `total_accel_ms` is **$\approx 14.3\text{ ms}$** for `"kv260_dpu"` (`1.5 + 12.0 + 0.8`) and **$\approx 5.6\text{ ms}$** for `"rpi5_hailo8"` (`1.2 + 3.8 + 0.6`).

### Week 2: Baseline Configurations (Configs 1 & 2) [COMPLETE]
> **Completed on `main` (`DEC-016`):** Implemented in `pipelines/common.py`, `pipelines/config1_seq_cpu.py`, and `pipelines/config2_seq_accel.py`, and verified across 3 trials × 100 frames (`4.28 FPS` / `35.62 FPS` on `kv260_dpu`; `13.63 FPS` / `92.22 FPS` on `rpi5_hailo8`).

1. **[DONE] `pipelines/config1_seq_cpu.py` (Sequential CPU-Only):**
   * Loop over the 62 images in `data/sample_images/` (repeating in order to reach `num_frames=100` per trial).
   * For each frame, record `time.perf_counter()` before and after each stage: `cv2.imread` $\rightarrow$ `preprocess` $\rightarrow$ `CPU FP32 onnxruntime` (paced to `cpu_only_inference_fp32` if simulating target ARM CPU) $\rightarrow$ `postprocess` $\rightarrow$ `decide`.
   * Pass all timestamps to Member 5's `MetricsLogger.log_frame(...)`.
2. **[DONE] `pipelines/config2_seq_accel.py` (Sequential CPU + Accelerator):**
   * Accept CLI argument `--profile` (`kv260_dpu` or `rpi5_hailo8`).
   * Warm up or run `SimulatedAccelerator(profile, use_cache=True).infer(tensor)` in a sequential loop over 100 frames.
   * **Verify:** No frame overlaps; `FPS` matches $\frac{1000}{T_{\text{acq}} + T_{\text{pre}} + T_{\text{transfer}} + T_{\text{infer}} + T_{\text{post}} + T_{\text{dec}}}$.

### Week 3: Optimized Configurations (Configs 3 & 4) [COMPLETE]
> **Completed on `main` (`DEC-016`):** Implemented in `pipelines/config3_pipelined.py` and `pipelines/config4_async_opt.py` (`DoubleBufferedAccelerator`), achieving `69.15 FPS` / `81.94 FPS` on `kv260_dpu` and `175.37 FPS` / `256.99 FPS` on `rpi5_hailo8`. *(Note: Config 4's simultaneous transfer/compute overlap remains a modeled assumption to verify on physical hardware.)*

1. **[DONE] `pipelines/config3_pipelined.py` (3-Stage Synchronous Pipeline):**
   * Create two bounded queues: `q_pre = queue.Queue(maxsize=4)` and `q_post = queue.Queue(maxsize=4)`.
   * Launch 3 `threading.Thread` workers:
     * **Worker 1 (Preprocess):** Loads image (`cv2.imread`), runs `preprocess`, puts `(frame_id, tensor, ratio, pad, timestamps)` into `q_pre`. After frame 100, puts `None`.
     * **Worker 2 (Accelerator):** Loops `item = q_pre.get()`. If `item is None`, puts `None` into `q_post` and breaks. Otherwise runs `accel.infer(tensor)` and puts result into `q_post`.
     * **Worker 3 (Postprocess):** Loops `item = q_post.get()`. If `item is None`, breaks. Otherwise runs `postprocess` + `decide` and calls `logger.log_frame(...)`.
   * Call `.join()` on all 3 threads.
2. **[DONE] `pipelines/config4_async_opt.py` (Asynchronous + Multi-Worker CPU):**
   * Use `concurrent.futures.ThreadPoolExecutor(max_workers=2)` (or `3`, guided by Member 5's Week 2 bottleneck chart — note that with NMS-free YOLO26n, preprocessing is the dominant CPU stage!) for parallel CPU preprocessing so multiple ARM cores keep the accelerator fed.
   * Use `accel.infer_async(tensor)` / double-buffered transfer overlap where H2D transfer of Frame $N+1$ overlaps with inference of Frame $N$ (reducing blocking transfer time to `max(0, h2d_ms - overlap)`).
   * **Verify:** Config 4 achieves higher FPS and higher accelerator utilization than Config 3, and every frame's `decision` matches Config 1.

### Week 4: Stress Testing & Paper
* Run all 4 configs for both `kv260_dpu` and `rpi5_hailo8` over 100 frames and verify zero deadlocks and clean `.close()` shutdown.
* Write the **Pipeline Execution Strategies (Configs 1–4) and Concurrency Design** section of the paper.

---

## Member 4: Architecture Simulator (`SimPy`)

**Goal:** Build `simulator/architecture_sim.py` to deterministically model KV260 and RPi 5 + Hailo-8 latency, FPS, utilization, and energy in virtual time.

### Week 1: Resource Skeleton [COMPLETE]
> **Completed on `main` (`DEC-016`):** `simulator/architecture_sim.py` implements Configs 1–4, `arm_cpu`/`bus`/`acc` resources, 4% Gaussian jitter (`seed=42`), energy calculation, and `--sweep` (`queue_depth` `{1, 2, 4, 8, 16}` + `workers` `{1..4}`), matching live pipeline FPS within `0.00%–0.74%`. *(Optional extension: add the KV260 FPGA-preprocessing What-If sweep `10.5 ms` $\rightarrow$ `1.5 ms`.)*

* **[DONE] File:** `simulator/architecture_sim.py`
* **How to implement:**
  1. Load `config/hardware_profiles.json` for a given `profile_name` (`kv260_dpu` or `rpi5_hailo8`).
  2. Create a `simpy.Environment()` and 3 hardware resources:
     ```python
     arm_cpu = simpy.Resource(env, capacity=profile["cpu"]["cores"])       # 4 cores
     bus = simpy.Resource(env, capacity=1)                                 # AXI DMA or PCIe
     accelerator = simpy.Resource(env, capacity=profile["accelerator"]["num_runners"]) # 1
     ```
  3. Write a helper `jitter(mean_ms, pct=0.04)` using `random.seed(42)` and `max(0.05, random.gauss(mean_ms, mean_ms * pct))` so simulations are realistic and reproducible (supported by *MDPI Computers* 15(2):103, 2026).

### Week 2: Baseline Models (Configs 1 & 2) [COMPLETE]
* **Config 1 (Sequential CPU):** A single SimPy process loops `for i in range(num_frames):` requesting `arm_cpu` for `acquisition`, `preprocess_1_core`, `cpu_only_inference_fp32`, `postprocess_1_core`, and `decision` one after another.
* **Config 2 (Sequential CPU + Accelerator):** Same single loop, but requests `arm_cpu` (acq + pre) $\rightarrow$ `bus` (H2D) $\rightarrow$ `accelerator` (INT8 infer) $\rightarrow$ `bus` (D2H) $\rightarrow$ `arm_cpu` (post + decision).
* **Track metrics:** Accumulate `cpu_busy_ms`, `bus_busy_ms`, and `accel_busy_ms` around every `yield env.timeout(dt)` call.
* **Formulas to compute at end of simulation (`total_ms = env.now`):**
  * Throughput: $\text{FPS} = \frac{N_{\text{frames}}}{T_{\text{total}} / 1000}$
  * Utilization: $\text{Util}_{\text{CPU}} = \frac{T_{\text{CPU,busy}}}{4 \cdot T_{\text{total}}} \times 100$, $\quad \text{Util}_{\text{accel}} = \frac{T_{\text{accel,busy}}}{T_{\text{total}}} \times 100$
  * Energy per image (Joules; $T$ in ms, divided by $1000$ for seconds):
    $$E_{\text{frame}} = \frac{P_{\text{idle}} \cdot T_{\text{total}} + P_{\text{CPU,inc}} \cdot T_{\text{CPU,busy}} + P_{\text{accel,inc}} \cdot T_{\text{accel,busy}}}{1000 \cdot N_{\text{frames}}}$$

### Week 3: Pipelined, Async & Design-Space Sweeps [COMPLETE]
1. **Config 3 (Pipelined):** Use `simpy.Store(env, capacity=queue_depth)` between 3 independent `env.process(...)` loops (Preprocess worker, Accelerator worker, Postprocess worker).
2. **Config 4 (Async + Multi-Core + Double-Buffered):**
   * Spawn 2–3 Preprocess/Postprocess SimPy processes sharing `arm_cpu` (4 cores).
   * Separate `bus` (H2D transfer) into its own stage/process before `accelerator` so Frame $N+1$ transfers over AXI/PCIe while Frame $N$ executes on the DPU/Hailo-8.
3. **Add `--sweep` CLI flag:**
   * Sweep `queue_depth` $\in \{1, 2, 4, 8, 16\}$ for both `kv260_dpu` and `rpi5_hailo8`.
   * Run a **KV260 FPGA-Preprocessing What-If** (reduce `preprocess_1_core` from `10.5 ms` to `1.5 ms` to model moving grayscale/letterbox/norm to FPGA fabric).
   * Save all outputs to `benchmarks/results/simpy_results.csv`.

### Week 4: Validation & Paper
* Compare `SimPy` FPS and End-to-End Latency against Member 3's live Python runs and compute:
  $$\text{Error (\%)} = \frac{\left| \text{SimPy} - \text{Measured} \right|}{\text{Measured}} \times 100$$
* Write the **Discrete-Event Performance Modeling (`SimPy`) and Design-Space Exploration** section of the paper.

---

## Member 5: Benchmarking, Metrics & Report Lead

**Goal:** Build `metrics_logger.py`, `run_experiments.py`, `plot_results.py`, and `demo.py`, and lead the final results compilation.

### Week 1: `MetricsLogger` Utility [COMPLETE]
> **Completed on `main` (`DEC-016`):** `benchmarks/metrics_logger.py`, `benchmarks/run_experiments.py`, `benchmarks/plot_results.py`, and `demo.py` are all implemented and verified (`master_summary.csv`, `simpy_results.csv`, and `docs/figures/fig1`–`fig5`).

* **[DONE] File:** `benchmarks/metrics_logger.py`
* **How to implement:**
  1. Class `MetricsLogger(platform: str, config_name: str, output_dir: str = "benchmarks/results")`.
  2. Method `log_frame(frame_id, t_acq_start, t_pre_start, t_pre_end, t_xfer_ms, t_infer_start, t_infer_end, t_post_start, t_post_end, decision)`:
     * Append a dictionary row to `self.records` (protect with a `threading.Lock()` so Configs 3 & 4 are thread-safe).
     * Sample current RAM via `psutil.Process().memory_info().rss / (1024 * 1024)` and track `self.peak_mem_mb`.
  3. Method `save()`:
     * Write per-frame CSV to `benchmarks/results/{platform}_{config_name}_frames.csv` using `pandas.DataFrame(self.records).to_csv(...)`.
     * Compute and write summary JSON (`avg_e2e_ms`, `p95_e2e_ms`, `avg_infer_ms`, `avg_xfer_ms`, `fps`, `accel_util_pct`, `peak_mem_mb`).

### Week 2: Baseline Profiling [COMPLETE]
* Run Member 3's `config1_seq_cpu.py` and `config2_seq_accel.py` for both `kv260_dpu` and `rpi5_hailo8` (62 images looped to 100 frames each).
* Plot a **Stage Breakdown Stacked Bar Chart** (`Acquire`, `Preprocess`, `Transfer`, `Inference`, `Postprocess`) and share it with Member 3 to guide Config 4's thread allocation.

### Week 3: Automated Experiment Runner [COMPLETE]
* **File:** `benchmarks/run_experiments.py`
* **How to implement:**
  1. Loop over `platforms = ["kv260_dpu", "rpi5_hailo8"]` and `configs = ["config1", "config2", "config3", "config4"]`.
  2. Run each Python pipeline (3 trials per config, 100 frames per trial — looping the 62 V Cola images) and run Member 4's `architecture_sim.py` (including `--sweep` over `{1, 2, 4, 8, 16}`).
  3. Aggregate all averages into `benchmarks/results/master_summary.csv`.

### Week 4: Publication Plots & Live Demo [COMPLETE]
1. **[DONE] `benchmarks/plot_results.py`:** Read `master_summary.csv`, `simpy_results.csv`, and `*_frames.csv` to save 5 high-resolution (300 DPI) PNGs in `docs/figures/`:
   * `fig1_latency_comparison.png`: Grouped bar chart of End-to-End Latency vs. Inference Latency (Configs 1–4, both platforms).
   * `fig2_fps_scaling.png`: Throughput (FPS) scaling across Configs 1–4 (KV260 vs. RPi 5 + Hailo-8).
   * `fig3_gantt_overlap.png`: Horizontal bar Gantt chart (`plt.barh`) of 5 consecutive frames in Config 2 vs. Config 4 showing stage overlap.
   * `fig4_util_energy.png`: Dual-panel chart of Accelerator Utilization (%) and Energy per Frame (mJ).
   * `fig5_simpy_validation_sweep.png`: SimPy vs. Measured error bars + Queue-Depth (`{1, 2, 4, 8, 16}`) / FPGA-Preprocessing sweep curves.
2. **[DONE] `demo.py` (Owned by Member 5):** A 1-command script (`python demo.py`) that runs 20 sample V Cola can images through Config 1 vs. Config 4 for both platforms and prints a clean live comparison table (FPS, Speedup, Latency, Utilization, and sample `CAP_OK` / `NO_CAP_DEFECT` Decisions) in the VS Code terminal.
3. Compile the **Experimental Results, Bottleneck Analysis, and Final Slides/Paper** with Members 1–4.

---

## Weekly Sync Checkpoints (15-Minute Team Standup)

* **End of Week 1:** Everyone's `.venv` works on Python 3.11/3.12; YOLO26n `cap_fp32.onnx` & `cap_int8.onnx` verified; `vision/`, `SimulatedAccelerator`, `MetricsLogger`, and `SimPy` skeleton merged to `main`.
* **End of Week 2:** Configs 1 & 2 benchmarked on `kv260_dpu` and `rpi5_hailo8` (100 frames); bottleneck chart shared; FP32 vs. INT8 accuracy logged in `docs/quantization_results.md`.
* **End of Week 3 (Code Freeze):** Configs 3 & 4 running with verified FPS speedup; `SimPy` sweeps (`{1, 2, 4, 8, 16}`) complete; `run_experiments.py` executes cleanly.
* **End of Week 4:** All 5 figures in `docs/figures/`, SimPy validation error computed, final paper assembled, and `demo.py` rehearsed.
