# 4-Week Execution Guide: CPU-FPGA & Edge NPU Pipeline Optimization (YOLO26n V Cola Cap Inspection)

**Course:** Advanced Computer Architecture  
**Repository:** `bottle-inspection-pipeline/` (canonical copy of this guide: `docs/4_WEEK_EXECUTION_GUIDE.md`)  
**Modeled Target Platforms:**
1. **AMD Kria KV260 Vision AI Starter Kit** (4-core ARM Cortex-A53 + FPGA DPU B4096 over AXI DMA)
2. **Raspberry Pi 5 + Hailo-8** (4-core ARM Cortex-A76 + Hailo-8 NPU over PCIe Gen3 x1)

**Model:** Custom 2-class grayscale V Cola cap-detection **YOLO26n** (`0: cap_missing`, `1: cap_ok`), NMS-free end-to-end head with output `[1, 300, 6]` (`[x1, y1, x2, y2, conf, class_id]`). Already trained and exported (`models/cap_best.pt`, `models/cap_fp32.onnx`, `models/cap_int8.onnx`) — **no new dataset collection or fine-tuning required.** See `docs/MODEL_SHIFT_AND_LITERATURE_BASIS.md`.  
**Development Environment:** VS Code + **Python 3.11–3.12** (avoid 3.13+; no Vivado, Vitis AI, or Hailo Dataflow Compiler installation required on team laptops)  
**Team Size:** 5 Members  
**Total Duration:** 4 Weeks (28 Days)

---

## 1. How the Python Simulation Works (Accuracy & Integration Guide)

### 1.1 Does Python use our laptop's GPU to simulate the DPU or Hailo?
**No.** You do not need a GPU, and Python is not emulating FPGA logic gates or Hailo silicon at the transistor level. Instead, the project uses **two complementary simulation layers** that run on any standard laptop CPU:

1. **Functional + Timing-Calibrated Pipeline (`pipelines/simulated_accelerator.py`):**
   * Runs the real exported YOLO26n ONNX model via `onnxruntime` (on CPU) so that preprocessing, postprocessing, and `CAP_OK` / `NO_CAP_DEFECT` decisions are **100% real**.
   * Wraps the accelerator stage with a single-accelerator hardware lock (`threading.Lock()`) and calibrated timing from `config/hardware_profiles.json` (`kv260_dpu` = 1.5 + 12.0 + 0.8 = **14.3 ms**, `rpi5_hailo8` = 1.2 + 3.8 + 0.6 = **5.6 ms**).
   * In the default cached mode (`use_cache=True`), each input's real model output is computed once *outside* the timed lock and replayed, and the lock is held for exactly the calibrated time using a Windows-accurate `_precise_wait()` (sleep + 2 ms busy-wait). This keeps laptop CPU inference time (~80 ms) out of the hardware measurements. `use_cache=False` runs live inference on every call for parity tests and demos.
2. **Discrete-Event Hardware Simulator (`simulator/architecture_sim.py`):**
   * Uses `SimPy` in **virtual simulation time** (not real wall-clock time) so your laptop's fast x86 CPU and Windows/macOS background processes never distort the measurements.
   * Explicitly models finite hardware resources (`arm_cpu` with 4 cores, `bus` with 1 channel, and `accelerator` with 1 runner) to measure queueing delays, overlap efficiency, utilization, and energy.

### 1.2 How accurate is this compared to real hardware?
* **What IS accurate:** Architectural pipeline behavior—specifically Amdahl's Law bottlenecks, how much faster pipelined/async execution (Configs 3 & 4) is over sequential execution (Configs 1 & 2), queue-depth trade-offs, DMA/PCIe transfer hiding, and accelerator utilization.
* **What is NOT 100% cycle-accurate:** Low-level micro-architectural effects such as L1/L2 cache thrashing, DDR memory bandwidth saturation when all 4 ARM cores + DMA access RAM simultaneously, and Linux kernel scheduling jitter.
* **Why this is valid:** This is standard **calibrated analytical/discrete-event modeling** (matching Phase 5 of the proposal). Once single-stage timings are measured on the real KV260 and RPi 5 + Hailo-8, they are plugged into `config/hardware_profiles.json` without code changes.

### 1.3 How everything plugs into the larger project (Zero Wasted Code)
The accelerator layer uses a clean **Adapter Interface** (`vision/base_accelerator.py`):

```text
Your Pipeline (Unchanged in Larger Project)
  ├── vision/preprocess.py
  ├── pipelines/config3_pipelined.py & config4_async_opt.py
  ├── vision/postprocess.py & decision.py
  └── benchmarks/metrics_logger.py
          │
          ▼  (Calls standard infer() / infer_async() interface)
  BaseAccelerator Interface (vision/base_accelerator.py)
   ├── [Course / VS Code]  SimulatedAccelerator("kv260_dpu" or "rpi5_hailo8")
   ├── [Larger Project #1] VartDPUAccelerator("cap_model.xmodel")   <-- Runs on KV260
   └── [Larger Project #2] HailoAccelerator("cap_model.hef")        <-- Runs on RPi 5 + Hailo
```

`BaseAccelerator` defines `infer(tensor) -> (raw_output, timing_dict)` and a default `infer_async(tensor) -> concurrent.futures.Future` (used by Config 4). When you move to the real boards, **you do not rewrite the pipeline, threading, queues, or metrics logger.** You only add two small adapter classes (`VartDPUAccelerator` using AMD VART and `HailoAccelerator` using HailoRT).

---

## 2. Team Roles & Responsibilities

| Member | Role | Primary Ownership | Key Libraries |
| :--- | :--- | :--- | :--- |
| **Member 1** | **Project Lead & Calibration** | GitHub repo, `BaseAccelerator` interface, `hardware_profiles.json` (`kv260_dpu` & `rpi5_hailo8`), Git merges | Git, JSON, Python |
| **Member 2** | **Vision & YOLO26n Engineer** | Preprocess / postprocess / cap-decision stages, FP32 vs. INT8 accuracy (models already exported) | `opencv-python`, `onnxruntime`, `numpy` |
| **Member 3** | **Pipeline & Concurrency Engineer** | `SimulatedAccelerator` wrapper and live Python implementations of Configurations 1, 2, 3, and 4 | `threading`, `queue`, `concurrent.futures` |
| **Member 4** | **Architecture Simulator (SimPy)** | Discrete-event model for both KV260 and RPi 5 + Hailo-8, buffer-depth sweeps, energy model | `simpy`, `numpy` |
| **Member 5** | **Benchmarking & Report Lead** | `MetricsLogger`, automated multi-platform experiment runner, validation error analysis, plots, `demo.py`, final report & slides | `psutil`, `pandas`, `matplotlib` |

---

## 3. Master 4-Week Timeline & Deadlines

*(Dates assume Day 1 starts **November 28, 2026**.)*

| Week | Dates | Phase | Hard Deadline Deliverable |
| :--- | :--- | :--- | :--- |
| **Week 1** | Nov 28 – Dec 4 | **Setup, Contracts & Core Modules** | Repo live, `hardware_profiles.json` (both platforms), FP32/INT8 YOLO26n ONNX, `MetricsLogger`, and `SimPy` skeleton merged. |
| **Week 2** | Dec 5 – Dec 11 | **Baselines (Configs 1–2) & Profiling** | Working Configs 1 & 2 (Python + SimPy) for both KV260 and RPi 5 + Hailo-8, FP32 vs. INT8 accuracy table, bottleneck report. |
| **Week 3** | Dec 12 – Dec 18 | **Optimization (Configs 3–4) & Code Freeze** | Working Configs 3 & 4 (Pipelined + Async), SimPy design-space sweeps comparing both platforms, **Full Code Freeze on Day 21**. |
| **Week 4** | Dec 19 – Dec 25 | **Experiments, Validation, Report & Demo** | All final metrics & comparison charts generated, SimPy validation error computed, final report and live VS Code demo ready. |

---

## 4. Week 1: Setup, Contracts & Core Modules (Days 1–7)

### Step 1.1 — Repository & VS Code Setup (Days 1–2 | Deadline: Nov 29)
**Must be completed first before feature development begins.**

* **Member 1 (First):**
  1. Create the shared GitHub repository with this layout:
     ```text
     bottle-inspection-pipeline/
     ├── config/
     │   └── hardware_profiles.json        # KV260 DPU & RPi 5 + Hailo-8 profiles (single source of truth)
     ├── models/                           # YOLO26n cap_best.pt, cap_fp32.onnx, cap_int8.onnx
     ├── data/
     │   ├── sample_images/                # 62 real V Cola can images (validation split)
     │   ├── valid_labels/                 # YOLO-format labels for sample_images
     │   ├── golden/                       # Golden reference photos + expected_outputs.json
     │   └── sample_labels.json            # Pixel xyxy ground truth + expected decisions
     ├── docs/
     │   ├── figures/  samples/            # Generated plots / annotated samples
     │   └── *.md                          # Guides, decision log, calibration doc
     ├── vision/
     │   ├── base_accelerator.py           # Abstract BaseAccelerator interface: infer() + infer_async()
     │   ├── preprocess.py                 # Gray conversion, letterbox (640x640), normalize, 3-channel replicate
     │   ├── postprocess.py                # NMS-free [1, 300, 6] confidence filter + coordinate rescale
     │   └── decision.py                   # CAP_OK vs. NO_CAP_DEFECT decision logic
     ├── pipelines/
     │   ├── simulated_accelerator.py      # Timing-calibrated KV260 / Hailo-8 wrapper
     │   ├── config1_seq_cpu.py            # Sequential CPU-only
     │   ├── config2_seq_accel.py          # Sequential CPU + Accelerator
     │   ├── config3_pipelined.py          # Multi-stage queue pipeline
     │   └── config4_async_opt.py          # Async + double-buffered + parallel CPU workers
     ├── simulator/
     │   └── architecture_sim.py           # SimPy model parameterized by hardware_profiles.json
     ├── benchmarks/
     │   ├── results/                      # CSV / JSON outputs
     │   ├── metrics_logger.py             # Per-frame timing, FPS, utilization, memory
     │   ├── run_experiments.py            # Runs Configs 1-4 for both KV260 and RPi 5 + Hailo-8
     │   └── plot_results.py               # Generates charts & Gantt timelines
     ├── requirements.txt
     └── README.md
     ```
     *Acquisition is done inline with `cv2.imread` inside each pipeline config; there is no separate `acquisition.py` module.*
  2. Add `requirements.txt` (`ultralytics`, `opencv-python`, `onnxruntime`, `simpy`, `psutil`, `pandas`, `matplotlib`, `numpy`) and commit `config/hardware_profiles.json`.
  3. Add the YOLO26n weights/ONNX files to `models/` and the 62 labeled V Cola validation images to `data/sample_images/` (+ `data/valid_labels/`). **[DONE]**

* **All 5 Members (Immediately after Member 1 pushes):**
  1. Install **VS Code**, **Python 3.11–3.12**, and the VS Code **Python** extension.
  2. Clone the repo, create a virtual environment, and install dependencies:
     ```bash
     py -3.12 -m venv .venv
     # Windows PowerShell: .venv\Scripts\Activate.ps1
     # macOS/Linux: source .venv/bin/activate
     pip install -r requirements.txt
     ```

### Step 1.2 — Parallel Foundation Work (Days 3–7 | Deadline: Dec 4)
**Once Step 1.1 is done, all 5 members work in parallel.**

* **Member 1 (Interfaces & Profile Verification — Due Day 4):**
  * Maintain `vision/base_accelerator.py` defining `infer(tensor)` and `infer_async(tensor)` so real KV260/Hailo adapters drop in cleanly later. **[DONE]**
  * Document exact stage function signatures in `README.md`. **[DONE]**
* **Member 2 (Vision Stages — Due Day 6):** **[DONE]**
  * **No training, export, or dataset collection:** `cap_fp32.onnx` and calibrated Static PTQ `cap_int8.onnx` (`QuantFormat.QDQ`, `DEC-014`) are already in `models/`.
  * Implemented `preprocess.py`, `postprocess.py`, and `decision.py` (outputs `"CAP_OK"` (PASS) or `"NO_CAP_DEFECT"` (REJECT)), verified 100% against `docs/reference_preprocess.py` and `data/golden/expected_outputs.json`.
* **Member 3 (`SimulatedAccelerator` Wrapper — Due Day 6):** **[DONE]**
  * `pipelines/simulated_accelerator.py` inherits from `BaseAccelerator`, accepts `profile_name` (`"kv260_dpu"` or `"rpi5_hailo8"`) and `use_cache`, reads timings from `hardware_profiles.json`, runs the ONNX model functionally, and enforces the single-accelerator `threading.Lock()` + calibrated DMA/PCIe transfer delays.
* **Member 4 (SimPy Architecture Skeleton — Due Day 6):**
  * Build `simulator/architecture_sim.py` so it reads **any** profile from `hardware_profiles.json` dynamically (`arm_cpu`, `bus`, `accelerator`).
* **Member 5 (`MetricsLogger` Utility — Due Day 6):**
  * Build `benchmarks/metrics_logger.py` to log per-frame stage timestamps and compute End-to-End Latency, Inference Latency, FPS, Transfer Overhead, Memory (`psutil`), and CPU/Accelerator Utilization.

> **Week 1 Integration Checkpoint (Day 7 — Dec 4):**  
> Member 1 merges all branches into `main`. Verify that running a sample V Cola image through `vision/` and `SimulatedAccelerator` works for both `"kv260_dpu"` and `"rpi5_hailo8"` profiles.

---

## 5. Week 2: Baselines (Configs 1–2) & Bottleneck Profiling (Days 8–14)

**Goal:** Establish baseline numbers for both platforms and identify the primary performance bottlenecks.

* **Member 3 (Implement Configs 1 & 2 — Days 8–11 | Due Dec 8):**
  * **`config1_seq_cpu.py`:** Sequential CPU-only baseline (runs one frame completely before starting the next).
  * **`config2_seq_accel.py`:** Sequential CPU + Accelerator (accepts `--profile kv260_dpu` or `--profile rpi5_hailo8`, including Host $\leftrightarrow$ Accelerator transfer overhead).
  * Both loop the 62 images in `data/sample_images/` up to **100 frames per trial**.
* **Member 2 (Quantization Accuracy Check — Days 8–12 | Due Dec 9):** **[DONE]**
  * Evaluated `cap_fp32.onnx` vs. Static PTQ `cap_int8.onnx` (and historical Dynamic INT8) on all 62 labeled images (`benchmarks/quantize_static_int8.py`, `benchmarks/evaluate_quantization.py`) and published Precision, Recall, F1, `mAP@50` (`98.09%` FP32 vs. `98.72%` Static PTQ INT8), `95.16%` frame decision accuracy (`96.77%` agreement), 5 annotated parity samples (`docs/samples/`), and local `preprocess` (`2.72 ms`) vs. `postprocess` (`0.088 ms`) timings in `docs/quantization_results.md`.
* **Member 4 (SimPy Models for Configs 1 & 2 — Days 9–12 | Due Dec 9):**
  * Implement sequential CPU and sequential CPU+Accelerator flows in `SimPy` for both `kv260_dpu` and `rpi5_hailo8`.
* **Member 5 (Baseline Profiling & Bottleneck Report — Days 12–14 | Due Dec 11):**
  * Run Configs 1 & 2 over 100 looped frames on both profiles.
  * Generate a **Stage Breakdown Chart** comparing where time goes on KV260 (Cortex-A53 preprocessing `10.5 ms` vs. `14.3 ms` accelerator stage) vs. RPi 5 + Hailo-8 (PCIe + Python overhead vs. the `3.8 ms` NPU). With NMS-free YOLO26n, postprocessing is only `1.0 ms` / `0.4 ms`, so preprocessing is now the dominant CPU stage.

> **Week 2 Integration Checkpoint (Day 14 — Dec 11):**  
> Review the Bottleneck Report as a team and finalize the worker-thread allocation strategy for Configuration 4.

---

## 6. Week 3: Pipeline & Async Optimization (Days 15–21)

**Goal:** Implement Configurations 3 and 4, run SimPy design-space sweeps, and freeze the codebase.

* **Member 3 (Implement Configs 3 & 4 — Days 15–19 | Due Dec 16):**
  * **`config3_pipelined.py` (Pipelined Execution):** Bounded `queue.Queue` stages overlapping Acquisition/Preprocess (Frame $N+1$), Accelerator Inference (Frame $N$), and Postprocess/Decision (Frame $N-1$).
  * **`config4_async_opt.py` (Optimized Async & Workload Allocation):** Asynchronous accelerator submission (`infer_async`) with double-buffered transfers and multi-threaded CPU workers allocated to preprocessing so the DPU/Hailo stays continuously fed.
* **Member 4 (SimPy Configs 3 & 4 + Design-Space Exploration — Days 15–19 | Due Dec 16):**
  * Implement pipelined and async double-buffered models in `SimPy`.
  * Run sweeps across both `kv260_dpu` and `rpi5_hailo8`:
    * Queue depth ($1, 2, 4, 8, 16$) vs. End-to-End Latency and FPS.
    * Preprocessing CPU threads ($1, 2, 3, 4$) vs. Accelerator Utilization.
    * Estimated Energy per Image (Joules; $T$ values in ms):
      $$E_{\text{frame}} = \frac{P_{\text{idle}} \cdot T_{\text{total}} + P_{\text{CPU,inc}} \cdot T_{\text{CPU,busy}} + P_{\text{accel,inc}} \cdot T_{\text{accel,busy}}}{1000 \cdot N_{\text{frames}}}$$
* **Member 1 (Architectural Audit — Days 17–20 | Due Dec 17):**
  * Review Configs 3 & 4 and SimPy resource limits to confirm realistic core counts and bus contention for both KV260 and RPi 5 + Hailo-8.
* **Member 2 (Functional Verification — Days 15–20 | Due Dec 17):**
  * Confirm Configs 3 & 4 produce identical `CAP_OK` / `NO_CAP_DEFECT` outputs and frame ordering as Config 1 (zero race conditions), using `SimulatedAccelerator(..., use_cache=False)` for a live parity run.
* **Member 5 (Automated Experiment Runner — Days 16–20 | Due Dec 17):**
  * Finalize `benchmarks/run_experiments.py` to execute all 4 configs across both platforms with one command and export CSV logs.

> **Week 3 Milestone — CODE FREEZE (Day 21 — Dec 18):**  
> All code is merged to `main` and frozen. No new features after Day 21.

---

## 7. Week 4: Evaluation, Validation, Report & Demo (Days 22–28)

### Step 7.1 — Final Experiments & Validation (Days 22–24 | Deadline: Dec 21)
* **Member 5:** Run `run_experiments.py` (3 trials × 100 frames per config per platform) and export summary tables.
* **Member 4 & Member 5:** Compare `SimPy` predictions vs. live Python pipeline runs and compute validation error:
  $$\text{Error (\%)} = \frac{\left| \text{Measured} - \text{Simulated} \right|}{\text{Measured}} \times 100$$
* **Member 5:** Generate all final charts via `plot_results.py`:
  1. **End-to-End Latency vs. Inference Latency** (Configs 1–4, KV260 & RPi 5 + Hailo-8).
  2. **Throughput (FPS) & Speedup** across Configs 1–4 (highlighting KV260 vs. RPi 5 + Hailo-8 scaling).
  3. **Execution Gantt Chart** showing idle gaps in Config 2 vs. full stage overlap in Configs 3 & 4.
  4. **CPU & Accelerator Utilization (%)** and **Estimated Energy per Image (J/frame)**.
  5. **SimPy Model Validation** (Simulated vs. Measured).

### Step 7.2 — Parallel Report Writing (Days 24–26 | Deadline: Dec 23)

| Report Section | Assigned Member |
| :--- | :--- |
| Abstract, Introduction, KV260 & RPi 5 + Hailo-8 Architectures, Calibration | **Member 1** |
| YOLO26n Cap-Detection Stages & FP32 vs. INT8 Quantization Accuracy | **Member 2** |
| Pipeline Configurations (Configs 1–4), Adapter Pattern & Concurrency Design | **Member 3** |
| SimPy Performance Model, Design-Space Sweeps & Energy Analysis | **Member 4** |
| Experimental Results, KV260 vs. Hailo-8 Bottleneck Analysis & Conclusion | **Member 5** |

### Step 7.3 — Assembly, Demo & Rehearsal (Days 27–28 | Deadline: Dec 25)
* **Member 1 & Member 5 (Day 27):** Merge report sections, format citations, and finalize presentation slides.
* **Member 5 (Day 27):** Create a 1-command VS Code demo (`python demo.py`) comparing Config 1 vs. Config 4 on sample V Cola images for both KV260 and RPi 5 + Hailo-8 profiles.
* **All 5 Members (Day 28):** Full 10-minute presentation rehearsal and live demo check.

---

## 8. Final Proposal Alignment Checklist
* [ ] **End-to-End Latency vs. Inference Latency** clearly separated across Configs 1–4.
* [ ] **Throughput (FPS)** measured for all 4 configurations (KV260 primary + RPi 5 + Hailo-8 comparative profile).
* [ ] **CPU & Accelerator Utilization (%)** logged and plotted.
* [ ] **Data-Transfer Overhead (AXI DMA / PCIe)** explicitly quantified.
* [ ] **Memory Consumption (MB)** and **Estimated Energy (J/image)** reported.
* [x] **Detection Accuracy (FP32 vs. INT8)** measured on the YOLO26n cap-detection model (`docs/quantization_results.md`).
* [ ] **Validated SimPy Model** checked against measured pipeline execution.
* [x] **Clean `BaseAccelerator` Interface** (`infer()` + `infer_async()`) ready for drop-in VART (KV260) and HailoRT (RPi 5) deployment in the larger project.
