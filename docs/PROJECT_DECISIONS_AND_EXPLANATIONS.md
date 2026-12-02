# Project Decisions, FPGA Architecture & Plain-English Technical Guide

**Project:** CPU-FPGA & Edge NPU Pipeline Optimization for Real-Time YOLOv8 Inspection

**Purpose:** This document serves two roles:

1. **Thesis Reference Log:** Records *why* every architectural and software decision was made, with direct references to the Research Proposal, vendor documentation, and benchmarks.

2. **Plain-English Deep Dive:** Explains every technical concept in our simulation, software architecture, model choices, and paper framing so anyone on the team can understand *what* it means and *why* it was done.

---

## 1. Which FPGA Architecture Did We Choose, and Why?

### 1.1 The Hardware Platform: AMD Kria KV260 Vision AI Starter Kit

* **Chip:** AMD/Xilinx Zynq UltraScale+ MPSoC (**XCK26**).
* **Processing System (PS — the CPU side):** Quad-core **ARM Cortex-A53** running at $1.5\text{ GHz}$. This runs Linux and handles general-purpose software tasks (reading images, resizing, Non-Maximum Suppression, and final pass/fail logic).
* **Programmable Logic (PL — the FPGA fabric):** Reconfigurable hardware gates, DSP slices, and Block RAM where we load our AI accelerator.
* **Interconnect:** High-performance **AXI DMA** bus connecting the ARM CPU, DDR4 memory, and the FPGA fabric.

### 1.2 The Accelerator Architecture: `DPUCZDX8G B4096`

Inside the FPGA fabric, we do **not** write custom Verilog/VHDL hardware from scratch. Instead, we use AMD's pre-built Deep Learning Processing Unit (**DPU**), specifically the **B4096** configuration.

* **What "B4096" means:** The `4096` indicates peak parallelism—it can perform **4,096 INT8 operations per clock cycle** (e.g., at $300\text{ MHz}$, that is $\approx 1.23\text{ TOPS}$ peak).
* **Why we chose B4096:**
  1. **Proposal Scope Alignment:** Section 11 of our Research Proposal explicitly states: *"The research will not require designing a new FPGA processor or implementing a custom DPU architecture. Instead, it will utilize the existing AMD DPU infrastructure and investigate how the surrounding application pipeline can be organized and optimized."*
  2. **Maximum Performance on KV260:** Among AMD's eight standard DPUCZDX8G sizes (B512 up to B4096), **B4096** is the largest single-core configuration that fits comfortably inside the KV260's XCK26 FPGA fabric while leaving room for DMA/video interfaces.
  3. **Benchmark Availability:** AMD's official Kria Smart Camera apps, Vitis AI Model Zoo, and published KV260 YOLOv8 papers all benchmark against **B4096**, giving us verified latency and power numbers to calibrate our `SimPy` simulator.

---

## 2. Master Decision Log (With References)

| # | Decision | Why It Was Made | Based On / Reference |
| :--- | :--- | :--- | :--- |
| **D1** | **Use VS Code + Python instead of Vivado / Vitis AI on team laptops** | Our research focuses on *software-level pipeline optimization* rather than custom FPGA RTL. Keeping development in Python lets all 5 teammates work immediately without installing 50+ GB vendor toolchains. | Research Proposal, Sec. 4 (Obj. 6), Sec. 6 (Phase 5), & Sec. 11 (Scope). |
| **D2** | **Dual-layer simulation (Live Python + `SimPy`)** | Live Python proves our concurrency logic works on real images; `SimPy` runs in virtual time to give clean, repeatable latency, utilization, and energy numbers free from laptop OS jitter. | Research Proposal, Sec. 6 (Phase 5: Software Performance Modeling). |
| **D3** | **Model `rpi5_hailo8` (26 TOPS AI HAT+) alongside `kv260_dpu`** | Both are heterogeneous Host-CPU + Accelerator platforms. Parameterizing both in `hardware_profiles.json` lets us simulate our larger thesis comparison now. | Larger Thesis Goal; Hailo Model Zoo (`HAILO8`) & Sixfab AI HAT+ Benchmarks. |
| **D4** | **Pin Python to 3.11 or 3.12 (avoid 3.15)** | Bleeding-edge Python versions lack prebuilt binary wheels for `onnxruntime` and `ultralytics`, which would break `pip install` on Day 1. | Runtime verification check on global Python 3.15.1. |
| **D5** | **Abstract `BaseAccelerator` class returning `(raw_output, timing_dict)`** | Decouples the pipeline from the hardware backend and keeps timing **thread-safe** in pipelined/async configs (Configs 3 & 4). | Research Proposal, Sec. 6 (Phase 4) & Larger Project integration. |
| **D6** | **Keep NMS (Non-Maximum Suppression) on the Host CPU** | On real KV260 and RPi 5 + Hailo-8 boards, the ARM CPU handles NMS—often the #1 bottleneck. Keeping it in `postprocess.py` ensures we measure this real bottleneck. | MDPI *Applied Sciences* 16(21):10965 (2026) KV260 YOLOv8 profiling. |
| **D7** | **Start with pretrained YOLOv8 (`cap_best.pt`), static ONNX, dynamic INT8** | Same compute/memory workload as a custom cap model, detects bottles out of the box (`class_id == 39`), mirrors static hardware graphs, and unblocks Member 3 immediately. | Ultralytics YOLOv8 Docs; arXiv:2507.04842v1. |
| **D8** | **Frame final deliverable as a Research Paper (not just a Literature Review)** | We are generating original architectural data across 4 pipeline configs and 2 platforms, directly answering our proposal and building reusable thesis chapters. | Research Proposal, Sec. 9 & Sec. 10. |

---

## 3. Deep-Dive Explanations of Every Architectural & Design Choice

### 3.1 Simulation & Hardware Modeling

#### 1. Dual-Layer Simulation (Live Python + `SimPy`)
* **What it means:** We are not relying on just one script. We are building **two** things:
  1. **Live Python Pipeline (`pipelines/`):** Actually loads real bottle images, resizes them, runs YOLOv8, and uses real Python `threading` and `queue.Queue` to pass images between stages.
  2. **`SimPy` Discrete-Event Simulator (`simulator/`):** A pure mathematical simulation of the hardware (4 ARM cores, 1 bus, 1 accelerator) that runs in **virtual time** (simulated milliseconds) instead of real wall-clock time.
* **Why we need BOTH (and what "OS jitter" is):**
  * Your laptop's Windows/macOS operating system is constantly running background tasks (Chrome, antivirus, Windows Update). Those random interruptions are called **OS jitter**—they can randomly add 5 ms or 20 ms to a Python thread, making your timing graphs noisy and inconsistent. Plus, your laptop has a fast x86 CPU, not an embedded ARM CPU.
  * **`SimPy` solves this** because it uses a virtual clock (`env.now`)—a 1,000-frame simulation finishes in 0.1 seconds with **zero OS jitter** and 100% repeatable results.
  * **Live Python solves the other half:** A pure `SimPy` simulation could have bugs in your actual concurrency logic (like deadlocks or corrupted images). Running the real Python pipeline proves your multi-threaded code actually works on real images and produces real bounding boxes.

#### 2. Adding `rpi5_hailo8` Alongside `kv260_dpu`
* **What it means:** Both the **AMD Kria KV260** and the **Raspberry Pi 5 + Hailo-8** follow the exact same computer architecture pattern: a **Heterogeneous Host-CPU + Accelerator** system.
  * **KV260:** 4× ARM Cortex-A53 CPU $\leftrightarrow$ **AXI DMA bus** $\leftrightarrow$ FPGA DPU B4096.
  * **RPi 5 + Hailo-8:** 4× ARM Cortex-A76 CPU $\leftrightarrow$ **PCIe Gen3 x1 bus** $\leftrightarrow$ Hailo-8 NPU (26 TOPS).
* **Why we did this:** Because both platforms share the same structural blueprint (CPU $\rightarrow$ Bus $\rightarrow$ Accelerator $\rightarrow$ Bus $\rightarrow$ CPU), our `SimPy` simulator and Python pipelines don't need separate codebases for them. By simply putting both platforms' timing and power numbers into `config/hardware_profiles.json`, we can run the exact same experiments on both platforms today—giving us a massive head start on our larger thesis comparison before even touching the physical boards.

#### 3. Calibrating with Published Benchmarks + Analytical Formulas
* **What it means:** We get our baseline numbers (like `33.0 ms` DPU inference or `6.53 W` active power) from peer-reviewed papers and official vendor benchmarks, and we use standard computer architecture math formulas to calculate the missing pieces (like bus transfer time $T_{\text{transfer}}$ and Energy per Image $E_{\text{frame}}$).
* **Why we did this:** Vendor marketing tables almost always brag about **raw accelerator FPS** (e.g., "200 FPS on Hailo-8!") and sometimes report **end-to-end FPS**, but they almost never isolate how many milliseconds were spent copying the image over PCIe/AXI DMA or how many millijoules each frame consumed. Using the bandwidth formula:
  $$T_{\text{transfer}} = \frac{\text{Tensor Size (MB)}}{\text{Effective Bus Bandwidth (MB/s)}} + T_{\text{driver\_overhead}}$$
  is standard, defensible engineering practice in computer architecture. It gives us a scientifically grounded baseline for our course paper, and later in our thesis we will simply overwrite those JSON numbers with our own real board measurements.

---

### 3.2 Software Architecture & Interfaces

#### 1. `BaseAccelerator` Abstract Class (The "USB Plug" Design Pattern)
* **What it means:** An **abstract class** is a blueprint that defines *what* functions an accelerator must have (`infer(...)`), without saying *how* it runs them.
* **Why we did this (The USB Analogy):** Think of `BaseAccelerator` like a USB-C port on a laptop. The laptop (our pipeline: preprocessing, queues, threads, postprocessing, `MetricsLogger`) doesn't care what is plugged into the port, as long as it speaks USB-C.
  * **Right now (in VS Code):** We plug in `SimulatedAccelerator`.
  * **Later on KV260:** We plug in `VartDPUAccelerator` (using AMD's VART library).
  * **Later on RPi 5:** We plug in `HailoAccelerator` (using Hailo's HailoRT library).
  * **The payoff:** Zero wasted code. When we move to the real boards in our larger project, 90% of our codebase transfers untouched.

#### 2. `infer()` Returning `(raw_output, timing_dict)` + Optional `infer_async()`
* **What it means:** Whenever a pipeline calls `accel.infer(tensor)`, the function returns **two things packed together**: the neural network's raw detections (`raw_output`) AND a dictionary of how long that specific frame took (`timing_dict`, e.g., H2D transfer ms, inference ms, D2H transfer ms).
* **Why we did this (Thread Safety & Race Conditions):**
  * Imagine the bad alternative: `infer()` only returns `raw_output`, and stores the timing inside the accelerator object as `self.last_timing`.
  * In **Config 3 (Pipelined)** and **Config 4 (Async)**, multiple threads are running simultaneously. Thread A finishes **Frame 1**, and right before it reads `self.last_timing`, Thread B finishes **Frame 2** and overwrites `self.last_timing` with Frame 2's numbers! Now your metrics are silently corrupted. That bug is called a **race condition**.
  * Returning `(raw_output, timing_dict)` directly binds each frame's timestamps to its own output, making it 100% **thread-safe**.
  * Adding an optional `infer_async()` hook prepares the interface for Config 4 (overlapping transfers with inference) and matches how real VART and HailoRT async APIs work.

#### 3. Keeping NMS Outside the ONNX Graph (On the Host CPU)
* **What it means:** When YOLOv8 scans an image, it proposes thousands of overlapping candidate boxes around the same bottle. **NMS (Non-Maximum Suppression)** is the cleanup algorithm that sorts those boxes by confidence and deletes duplicates. We deliberately keep NMS in `vision/postprocess.py` (running on the CPU) rather than baking it inside the `.onnx` model file.
* **Why we did this:** AI accelerators (FPGA DPUs and Hailo-8 NPUs) are built for massive parallel **matrix multiplication** (convolutions). They are terrible at sequential `if/else` branching and sorting—which is what NMS does. Therefore, on real KV260 and RPi 5 + Hailo-8 deployments, the **ARM CPU** runs NMS. In fact, published KV260 YOLOv8 benchmarks show that ARM CPU preprocessing and NMS postprocessing can take **over 80% of total frame time**. Keeping NMS on the CPU ensures our profiler exposes this exact real-world bottleneck.

---

### 3.3 Model & Dataset

#### 1. Using Pretrained `yolov8s.pt` / `yolov8n.pt` (Named `cap_best.pt`)
* **What it means:** Instead of pausing the whole team to collect images and train a custom cap-defect model from scratch, we download Ultralytics' official pretrained YOLOv8 weights (trained on the 80-class COCO dataset, where `class_id == 39` is `bottle`) and save it as `models/cap_best.pt`.
* **Why we did this:**
  * **Identical compute workload:** From a computer architecture perspective, a YOLOv8 model detecting 2 classes (`cap` / `no_cap`) and a YOLOv8 model detecting 80 COCO classes execute the exact same backbone and neck layers—changing the class count only tweaks the tiny final detection head ($<1\%$ difference in MACs, memory, and latency).
  * **Zero code changes later:** Naming it `cap_best.pt` is a clean placeholder. When your custom cap-defect model is ready later, you just overwrite `models/cap_best.pt` and change `class_id == 39` in `decision.py`—nothing else in the repo changes.

#### 2. Static ONNX Export (`imgsz=640, dynamic=False`)
* **What it means:** Exporting the PyTorch model to **ONNX** (Open Neural Network Exchange) with `dynamic=False` locks the input dimensions to a rigid, unchanging shape of `(1, 3, 640, 640)` (1 image, 3 RGB channels, 640×640 pixels).
* **Why we did this:** Unlike a desktop GPU running PyTorch, edge hardware compilers (AMD Vitis AI and the Hailo Dataflow Compiler) have to pre-allocate fixed on-chip SRAM buffers and route fixed hardware dataflows **at compile time**. They require static, fixed-shape graphs. Exporting a static ONNX graph mirrors real edge-deployment constraints.

#### 3. Dynamic INT8 Quantization (`quantize_dynamic`)
* **What it means:** Converting the neural network's weights from **FP32** (32-bit floating-point decimals, 4 bytes each) down to **INT8** (8-bit integers, 1 byte each).
* **Why we did this:**
  * Both the KV260 DPU and Hailo-8 **only** execute INT8 math because 8-bit operations are 4× smaller, much faster, and drastically more power-efficient.
  * *Static* INT8 quantization requires a labeled calibration dataset (`data.yaml`) to measure activation ranges—which we don't have set up yet. *Dynamic* quantization (`quantize_dynamic`) converts the weights to INT8 immediately with zero dataset required, unblocking Member 3 right away while still letting Member 2 measure how INT8 affects detection accuracy vs. FP32.

#### 4. 50–100 Sample Images
* **What it means:** Running our benchmarks over a batch of 50–100 bottle images rather than just 1 or 5 images.
* **Why we did this (Amortizing Startup Warmup):** The very first time Python loads an ONNX model, it spends extra time allocating RAM, initializing thread pools, and warming up CPU caches. If you only time 1–5 frames, that one-time startup spike ruins your average FPS. Running 50–100 frames spreads out ("amortizes") that startup cost so Member 3 and Member 5 measure true **steady-state throughput**.

---

### 3.4 Deliverable Framing

#### Research Paper Instead of a Standalone Literature Review
* **What it means:** Instead of writing a paper that only summarizes other researchers' work (a literature review), we frame our final report as an original **Research Paper**—specifically a *Hardware-Calibrated Architectural Simulation and Pipeline Optimization Study* (which includes a concise "Related Work" section).
* **Why we did this:**
  * You are not just reading papers—you are building 4 distinct execution pipelines (Sequential CPU, Sequential Accelerator, Pipelined, and Asynchronous), building a `SimPy` discrete-event hardware model, and generating original comparative data across two major edge-AI platforms (KV260 vs. RPi 5 + Hailo-8).
  * In computer architecture, hardware-calibrated simulation (like gem5 or SimPy) is a standard, publishable methodology—as long as you are transparent about your calibration sources and limitations.
  * **Thesis payoff:** Writing this in standard IEEE research-paper structure now gives you ready-made Introduction, Related Work, Methodology, and Pipeline Architecture chapters for your larger thesis.