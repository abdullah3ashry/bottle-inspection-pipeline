# Project Decisions, FPGA Architecture & Plain-English Technical Guide

**Project:** CPU-FPGA & Edge NPU Pipeline Optimization for Real-Time **YOLO26n** V Cola Cap Inspection

**Purpose:** This document serves two roles:

1. **Thesis Reference Log:** Records *why* every architectural and software decision was made, with direct references to the Research Proposal, vendor documentation, and peer-reviewed literature (see [MODEL_SHIFT_AND_LITERATURE_BASIS.md](MODEL_SHIFT_AND_LITERATURE_BASIS.md) for full citations).
2. **Plain-English Deep Dive:** Explains every technical concept in our simulation, software architecture, model choices, and paper framing so anyone on the team can understand *what* it means and *why* it was done.

---

## 1. Which FPGA Architecture Did We Choose, and Why?

### 1.1 The Hardware Platform: AMD Kria KV260 Vision AI Starter Kit

* **Chip:** AMD/Xilinx Zynq UltraScale+ MPSoC (**XCK26**).
* **Processing System (PS — the CPU side):** Quad-core **ARM Cortex-A53** running at $1.5\text{ GHz}$. This runs Linux and handles general-purpose software tasks (reading frames, grayscale conversion + letterbox resizing, lightweight NMS-free box rescaling, and final `CAP_OK` / `NO_CAP_DEFECT` pass/fail logic).
* **Programmable Logic (PL — the FPGA fabric):** Reconfigurable hardware gates, DSP slices, and Block RAM where we load our AI accelerator.
* **Interconnect:** High-performance **AXI DMA** bus connecting the ARM CPU, DDR4 memory, and the FPGA fabric.

### 1.2 The Accelerator Architecture: `DPUCZDX8G B4096`

Inside the FPGA fabric, we do **not** write custom Verilog/VHDL hardware from scratch. Instead, we use AMD's pre-built Deep Learning Processing Unit (**DPU**), specifically the **B4096** configuration.

* **What "B4096" means:** The `4096` indicates peak parallelism—it can perform **4,096 INT8 operations per clock cycle** (e.g., at $275\text{–}300\text{ MHz}$, $\approx 1.13\text{–}1.23\text{ TOPS}$ peak).
* **Why we chose B4096:**
  1. **Proposal Scope Alignment:** Section 11 of our Research Proposal explicitly states: *"The research will not require designing a new FPGA processor or implementing a custom DPU architecture. Instead, it will utilize the existing AMD DPU infrastructure and investigate how the surrounding application pipeline can be organized and optimized."*
  2. **Maximum Performance on KV260:** Among AMD's standard `DPUCZDX8G` sizes (`B512` up to `B4096`), **B4096** is the largest single-core configuration that fits comfortably inside the KV260's XCK26 FPGA fabric while leaving room for DMA/video interfaces.
  3. **Proven YOLO26n & Industrial Defect Compatibility (`arXiv:2607.13106`):** While standard YOLO26n includes spatial-attention (`C2PSA`) and `SiLU` operators that cause ARM CPU fallbacks if compiled unmodified on Vitis AI, Karki et al. (`arXiv:2607.13106`, July 2026) prove that three DPU-aware adaptations (`SiLU` $\rightarrow$ `ReLU`, `1×1`-convolution attention mapping, and `Softmax` $\rightarrow$ `Hard-Sigmoid`) enable 100% single-subgraph execution across all eight `DPUCZDX8G` sizes (`B512`–`B4096`)—achieving **`34.05 FPS` (`29.37 ms` latency)**, the highest end-to-end throughput among YOLOv8, YOLOv11, and YOLOv26. Combined with *MDPI Applied Sciences* 16(21):10965 (Nov 2026) and Al Amin et al. (*IEEE Access*, 2024), this gives us verified KV260 `B4096` stage timings and power benchmarks.

---

## 2. Master Decision Log (With Verified References)

| # | Decision | Why It Was Made | Based On / Reference |
| :--- | :--- | :--- | :--- |
| **D1** | **Use VS Code + Python instead of Vivado / Vitis AI on team laptops** | Our research focuses on *software-level pipeline optimization* rather than custom FPGA RTL. Keeping development in Python lets all 5 teammates work immediately without installing 50+ GB vendor toolchains. | Research Proposal, Sec. 4 (Obj. 6), Sec. 6 (Phase 5), & Sec. 11 (Scope). |
| **D2** | **Dual-layer simulation (Live Python + `SimPy`)** | Live Python proves our concurrency logic works on real V Cola images; `SimPy` runs in virtual time with Gaussian jitter to give clean, repeatable latency, utilization, and energy numbers free from laptop OS jitter. | Research Proposal, Sec. 6 (Phase 5); Pliatsios & Dossis, *Sem4EDA*, *MDPI Computers* 15(2):103 (2026). |
| **D3** | **Model `rpi5_hailo8` (26 TOPS AI HAT+) alongside `kv260_dpu`** | Both are heterogeneous Host-CPU + Accelerator platforms. Parameterizing both (`14.3 ms` KV260 stage vs. `5.6 ms` RPi 5 + Hailo-8 stage) lets us simulate our larger thesis comparison now. | P. Ghoniya et al., *IJERT* Vol. 15, Issue 03 (Mar 2026); *TRIAC Journal* (2025/2026) RPi 5 + Hailo-8L conveyor cap inspection. |
| **D4** | **Pin Python to 3.11 or 3.12 (avoid 3.13+/3.15)** | Bleeding-edge Python versions lack prebuilt binary wheels for `onnxruntime` and `ultralytics`, which would break `pip install` on Day 1. | Runtime verification check on global Python 3.15.1. |
| **D5** | **`BaseAccelerator` with `infer() -> (raw_output, timing_dict)` + `infer_async()`** | Decouples the pipeline from the hardware backend, keeps per-frame timing **thread-safe**, and provides an async `Future` interface for Config 4 double-buffering. | Research Proposal, Sec. 6 (Phase 4); `DEC-001` & `DEC-010`. |
| **D6** | **Shift from `YOLOv8n` (`[1, 6, 8400]`) to `YOLO26n` (`[1, 300, 6]` NMS-free, DFL-free) + DPU-aware KV260 assumption** | Eliminates host-CPU Non-Maximum Suppression (NMS), removes Distribution Focal Loss (DFL) for direct box regression and cleaner INT8 quantization, shifts the #1 host-CPU bottleneck from postprocessing to **preprocessing**, and assumes the `arXiv:2607.13106` DPU-aware adaptation on KV260. | Jocher et al., `arXiv:2606.03748` (June 2026); Hidayatullah & Tubagus, `arXiv:2602.14582` (Feb 2026); Karki et al., `arXiv:2607.13106` (July 2026). |
| **D7** | **Cached-replay + `_precise_wait` in `SimulatedAccelerator` (`threading.Lock()`)** | Laptop CPU ONNX inference (~80 ms) is much slower than target hardware (`14.3 ms` / `5.6 ms`), and Windows' 15.6 ms sleep tick overshoots `5.6 ms`. Computing real outputs outside the timed lock + 2 ms spin-wait yields exact hardware pacing (`14.31 ms` / `5.60 ms`). | Audit Discrepancy #3 fix; `DEC-010`. |
| **D8** | **62 real V Cola images (both `cap_missing` & `cap_ok`), looped to 100 frames/trial** | Provides real positive (`CAP_OK`, 15 frames) and negative (`NO_CAP_DEFECT`, 47 frames) test cases while amortizing startup warmup across 100 frames per benchmark trial. | `data/sample_labels.json`; `DEC-009`. |
| **D9** | **Frame final deliverable as a Research Paper (not just a Literature Review)** | We generate original architectural data across 4 pipeline configs and 2 platforms, directly answering our proposal and building reusable thesis chapters. | Research Proposal, Sec. 9 & Sec. 10. |

---

## 3. Deep-Dive Explanations of Every Architectural & Design Choice

### 3.1 Simulation & Hardware Modeling

#### 1. Dual-Layer Simulation (Live Python + `SimPy`)
* **What it means:** We build **two** complementary layers:
  1. **Live Python Pipeline (`pipelines/`):** Loads real V Cola can images, converts to grayscale + letterboxes, runs real YOLO26n ONNX outputs, and uses real Python `threading.Lock()`, `queue.Queue`, and `ThreadPoolExecutor` to pass frames between stages.
  2. **`SimPy` Discrete-Event Simulator (`simulator/architecture_sim.py`):** A mathematical discrete-event model of the hardware (`4 ARM cores`, `1 bus`, `1 accelerator`) running in **virtual milliseconds** (`env.now`) with reproducible Gaussian timing jitter (`4%`), following established Python/SimPy EDA modeling practice (*Sem4EDA*, *MDPI Computers* 15(2):103, 2026).
* **Why we need BOTH:**
  * Laptop background tasks (**OS jitter**) can randomly add 5–20 ms to a Python thread, and a laptop x86 CPU has very different single-thread speed from an ARM Cortex-A53 or Cortex-A76. `SimPy` runs 100-frame trials and `{1, 2, 4, 8, 16}` queue-depth sweeps in virtual time with **zero OS jitter**.
  * Conversely, a pure `SimPy` model cannot prove our multi-threaded Python queues, futures, and frame ordering are free of deadlocks or race conditions on real images. Running both layers—and computing validation error between them—gives us both functional proof and clean architectural curves.

#### 2. Why `SimulatedAccelerator` Uses Cached Replay + `_precise_wait()`
* **What happened before (The 80 ms Bug):** Running `cap_int8.onnx` on `CPUExecutionProvider` on an x86 laptop takes ~80 ms per frame. When `session.run(...)` was placed *inside* the timed `with self._lock:` block, `elapsed` (~80 ms) was already much larger than `target_s` (`14.3 ms` for KV260 or `5.6 ms` for Hailo-8). Thus `time.sleep()` never ran, and Configs 2–4 would have measured ~81–85 ms laptop CPU speed instead of the modeled edge accelerators!
* **The second trap (Windows 15.6 ms Timer Tick):** Even without ONNX inside the lock, calling `time.sleep(0.0056)` on Windows typically sleeps for a full OS scheduling quantum (~15.6 ms), nearly tripling Hailo-8's `5.6 ms` target.
* **How we solved both (`use_cache=True` + `_precise_wait`):**
  1. Each unique preprocessed tensor is hashed (`blake2b`) and evaluated through ONNX Runtime **once outside the timed accelerator lock** (or pre-populated via `warmup_cache()`). Every detection box and confidence score is still 100% real YOLO26n output.
  2. Inside `with self._lock:`, `_precise_wait(target_s)` sleeps coarsely for `target_s - 2 ms` and busy-waits on `time.perf_counter()` for the final `2 ms`, achieving **`14.31 ms`** (`kv260_dpu`) and **`5.60 ms`** (`rpi5_hailo8`).
  3. Passing `use_cache=False` runs live uncached ONNX inference on every call whenever pure functional verification is desired.

#### 3. Adding `rpi5_hailo8` Alongside `kv260_dpu`
* Both platforms share the exact **Heterogeneous Host-CPU + Interconnect + Accelerator** blueprint:
  * **KV260:** 4× ARM Cortex-A53 @ 1.5 GHz $\leftrightarrow$ **AXI DMA** (`1.5 ms` H2D + `0.8 ms` D2H) $\leftrightarrow$ FPGA `DPUCZDX8G B4096` (`12.0 ms` INT8 inference = `14.3 ms` total).
  * **RPi 5 + Hailo-8:** 4× ARM Cortex-A76 @ 2.4 GHz $\leftrightarrow$ **PCIe Gen3 x1** (`1.2 ms` H2D + `0.6 ms` D2H) $\leftrightarrow$ Hailo-8 26 TOPS NPU (`3.8 ms` INT8 inference = `5.6 ms` total).
* Recent comparative edge benchmarks (Ghoniya et al., *IJERT* 2026; *TRIAC Journal* 2025/2026 RPi 5 + Hailo-8L bottle-cap conveyor system achieving a 13.1× FPS speedup) highlight how NPU pipelines shift bottlenecks to host PCIe transfers and CPU scheduling—making RPi 5 + Hailo-8 the ideal architectural contrast to KV260's slower Cortex-A53 + tighter AXI DMA coupling.

#### 4. Calibrated Timings & Energy Formula (in Joules)
* Bus transfer times and per-frame energy are modeled analytically from published latencies, bandwidths, and board power measurements. Because stage durations $T$ are tracked in **milliseconds** while power $P$ is in **Watts** ($\text{J} = \text{W} \cdot \text{s}$), we divide by $1000 \cdot N_{\text{frames}}$:
  $$E_{\text{frame}} = \frac{P_{\text{idle}} \cdot T_{\text{total}} + P_{\text{CPU,inc}} \cdot T_{\text{CPU,busy}} + P_{\text{accel,inc}} \cdot T_{\text{accel,busy}}}{1000 \cdot N_{\text{frames}}}$$

---

### 3.2 Software Architecture & Interfaces

#### 1. `BaseAccelerator` (`infer()` + `infer_async()`)
* `BaseAccelerator` (`vision/base_accelerator.py`) acts as a hardware-agnostic adapter ("USB-C port"):
  * `infer(input_tensor) -> (raw_output, timing_dict)` binds each frame's `h2d_ms`, `infer_ms`, `d2h_ms`, and `total_accel_ms` directly to its returned `(1, 300, 6)` tensor, preventing multi-threaded race conditions in Configs 3 & 4.
  * `infer_async(input_tensor) -> Future` submits work to a single FIFO background worker thread (matching 1 physical accelerator runner) so Config 4 can overlap CPU work and double-buffered transfers with accelerator execution, mirroring AMD VART `execute_async` and HailoRT async streams.

---

### 3.3 Model & Dataset: Why Shifting from `YOLOv8n` to `YOLO26n` Changed the Architecture Story

*(See [MODEL_SHIFT_AND_LITERATURE_BASIS.md](MODEL_SHIFT_AND_LITERATURE_BASIS.md) for the complete before-and-after impact table and plain-english glossary of every term below.)*

#### 1. Elimination of Host-CPU NMS & The Bottleneck Shift to Preprocessing
* **Why `YOLOv8n` Bottlenecked the Host CPU (`[1, 6, 8400]` + NMS):** For a 2-class cap detector, `YOLOv8n` outputs `8,400` overlapping candidate anchor predictions (`[1, 6, 8400]`), forcing the embedded ARM CPU to transpose the tensor, decode `[cx, cy, w, h]` coordinates, and run **Non-Maximum Suppression (NMS, `cv2.dnn.NMSBoxes`)**—a sequential sorting and duplicate-removal loop that matrix-multiplication accelerators cannot run efficiently. On AMD Kria KV260 (`DPUCZDX8G B4096`), *MDPI Applied Sciences* 16(21):10965 (Nov 2026) showed that host-CPU postprocessing + NMS consumed **53.0% of total frame latency** (versus only 18.0% on the DPU!).
* **How `YOLO26n` Eliminates CPU NMS (`[1, 300, 6]` One-to-One Head):** Ultralytics **YOLO26n** (Jocher et al., `arXiv:2606.03748`, June 2026; Hidayatullah & Tubagus, `arXiv:2602.14582`, Feb 2026) uses a native **one-to-one end-to-end detection head** that outputs at most 300 already-decoded boxes formatted as **`[1, 300, 6]` (`[x1, y1, x2, y2, conf, class_id]`)** with **zero NMS required**.
* **How This Shifts Our Pipeline Bottleneck:** `vision/postprocess.py` now performs only a fast confidence filter (`conf >= 0.5`) and undoes letterbox padding/ratio, cutting `postprocess_1_core` in `config/hardware_profiles.json` from `5.5 ms` $\rightarrow$ **`1.0 ms`** on KV260 and `2.1 ms` $\rightarrow$ **`0.4 ms`** on RPi 5 (`< 1 ms`). Instead of postprocessing being the #1 CPU bottleneck, **the primary host-CPU bottleneck shifts cleanly to image preprocessing (`10.5 ms` on Cortex-A53, `3.2 ms` on Cortex-A76)** and **AXI DMA / PCIe bus-transfer overlap**—empirically confirmed in [`docs/quantization_results.md`](quantization_results.md), where local `preprocess` (`3.17 ms`) took **`33.5×` longer** than vectorized NMS-free `postprocess` (`0.095 ms`, `97.1%` vs. `2.9%` of vision CPU time). This is exactly what Config 3 (pipelining), Config 4 (multi-core preprocessing workers + `infer_async()` double-buffering), and Member 4's KV260 FPGA-preprocessing What-If sweep (`10.5 ms` $\rightarrow$ `1.5 ms`) optimize.

#### 2. Removal of Distribution Focal Loss (DFL)
* **What DFL did in `YOLOv8n`:** YOLOv8n predicted a 16-bin probability distribution for each of the 4 box edges and applied a **Softmax** weighted average (**Distribution Focal Loss, DFL**) to compute box coordinates—adding extra head compute and sensitivity when quantizing weights/activations from 32-bit float (**FP32**) to 8-bit integer (**INT8**).
* **Why `YOLO26n` is faster & cleaner on accelerators:** YOLO26n removes DFL entirely (`reg_max = 1`), predicting bounding-box coordinates **directly** (`arXiv:2606.03748`; `arXiv:2602.14582`). This reduces compute overhead and streamlines static **Open Neural Network Exchange (ONNX)** export and INT8 edge quantization.

#### 3. KV260 DPU (`DPUCZDX8G`) Compatibility & Our DPU-Aware Adaptation Assumption
* **The Out-of-the-Box Caveat (Graph Splits & CPU Fallback):** Standard YOLO26n includes a **Cross-Stage Partial with Spatial Attention (`C2PSA`)** block—which uses **Query-Key-Value (`QKV`)** attention projections and exponential **`Softmax`** normalization—alongside smooth **`SiLU`** (Sigmoid Linear Unit) activations. Because Vitis AI's `DPUCZDX8G` hardware engine does not natively execute raw QKV attention, Softmax, or SiLU operators out of the box, compiling an unmodified graph partitions the network and forces **CPU Fallback** back onto the slow ARM Cortex-A53 CPU mid-inference.
* **The Verified Fix (`arXiv:2607.13106`, July 2026):** Karki et al. (*"DPU-Aware Attention Approximation in Modern YOLO on FPGA"*, `arXiv:2607.13106`) proved three DPU-aware modifications that restore **100% single-subgraph DPU execution** across all eight `DPUCZDX8G` core sizes (`B512`–`B4096`):
  1. Replacing `SiLU` activations with hardware-native **`ReLU`** (Rectified Linear Unit, $\max(0, x)$).
  2. Mapping spatial-attention operations onto standard **`1×1` convolutions**.
  3. Approximating `Softmax` attention normalization with piecewise-linear **`Hard-Sigmoid`**.
* **Benchmark & Modeling Transparency:** With DFL removed and full DPU execution restored, YOLOv26n achieved **`34.05 FPS` (`29.37 ms` end-to-end latency)**—the **highest end-to-end throughput among YOLOv8, YOLOv11, and YOLOv26**. Our `kv260_dpu` profile in `config/hardware_profiles.json` transparently assumes this DPU-aware adapted deployment.

#### 4. What Stays Unchanged: Grayscale Letterbox Preprocessing & Pass/Fail Decision Mapping
* **4-Step Grayscale Preprocessing (`vision/preprocess.py`):** Unchanged between `YOLOv8n` and `YOLO26n`—converts BGR $\rightarrow$ grayscale (`0.299 R + 0.587 G + 0.114 B`), applies aspect-ratio-preserving **letterboxing** to `640×640` with gray `114` padding, normalizes `/ 255.0`, and stacks the gray plane across 3 channels (`[1, 3, 640, 640]` `float32`).
* **Pass/Fail Decision Mapping (`vision/decision.py`) & 62-Image Dataset:** Unchanged—`0: cap_missing` or empty detections $\rightarrow$ `"NO_CAP_DEFECT"` (REJECT), while `1: cap_ok` (with no missing caps) $\rightarrow$ `"CAP_OK"` (PASS). All 62 real V Cola images (`61 cap_missing` + `61 cap_ok` boxes $\rightarrow$ `47 NO_CAP_DEFECT` and `15 CAP_OK` frames in `data/sample_labels.json`) are looped to **100 frames per trial** to amortize startup warmup.

---

### 3.4 Deliverable Framing

#### Research Paper Instead of a Standalone Literature Review
* Rather than summarizing prior work alone, we frame our final report as an **IEEE-style Hardware-Calibrated Architectural Simulation and Pipeline Optimization Paper** backed by verified 2024–2026 literature (`docs/MODEL_SHIFT_AND_LITERATURE_BASIS.md`), 4 runnable concurrency configurations, a validated `SimPy` discrete-event simulator, and reusable `BaseAccelerator` code ready for physical KV260 and RPi 5 + Hailo-8 deployment.
