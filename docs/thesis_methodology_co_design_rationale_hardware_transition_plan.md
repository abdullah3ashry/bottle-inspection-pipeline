# Thesis Methodology, Hardware/Software Co-Design Rationale & Physical Hardware Transition Plan

**Project:** Real-Time YOLO26n Bottle-Cap Inspection on Heterogeneous Edge Platforms (AMD Kria KV260 vs. Raspberry Pi 5 + Hailo-8)  
**Purpose:** This document serves two roles for your graduation thesis:
1. **Methodological Defense & Co-Design Rationale:** Explains why our calibrated `SimPy` simulation is scientifically valid and bias-free, why RPi 5 + Hailo-8 and KV260 behave differently, and why specific pipeline stages belong on the ARM CPU vs. the FPGA fabric.
2. **Physical Hardware Transition Playbook:** Provides a step-by-step plan—and the engineering *why* behind each step—for migrating this exact codebase onto the physical KV260 and Raspberry Pi 5 + Hailo-8 boards when they arrive.

---

## 1. Methodological Defense: Why Hardware-Calibrated Simulation Is Valid (and Bias-Free)

A common thesis-defense question is: *"If `config/hardware_profiles.json` already specifies `14.3 ms` for KV260 and `5.6 ms` for Hailo-8, aren't you just constraining the simulator to made-up numbers?"*

### 1.1 Cycle-Accurate Simulation vs. Calibrated System Modeling
In computer architecture, there are two distinct levels of simulation:
* **Cycle-accurate RTL/microarchitecture simulation** (e.g., Vivado RTL simulation, gem5): Predicts how fast a chip executes instructions from gate-level or register-level behavior. We are **not** performing this.
* **Calibrated discrete-event system modeling** (`SimPy`): Takes **known, published component timings** as *input parameters* and simulates **emergent system-level behavior** as *outputs*—specifically queueing delays, resource contention across 4 ARM cores + 1 bus + 1 accelerator, pipeline bubbles, buffer starvation, and the speedup from sequential (Config 1–2) to pipelined/asynchronous execution (Config 3–4).

### 1.2 Input Assumptions vs. Research Findings
To keep the thesis 100% transparent and bias-free, always separate **inputs** from **outputs**:
* **Inputs (Calibrated Assumptions):** Single-stage durations and power draw in `config/hardware_profiles.json`, anchored to published vendor benchmarks and peer-reviewed papers.
* **Outputs (Original Architectural Findings):**
  1. End-to-end throughput (FPS) scaling and latency reduction across Configs 1–4.
  2. Accelerator utilization (%) and host-CPU bottleneck identification.
  3. Queue-depth saturation curves (`{1, 2, 4, 8, 16}`) and energy-per-frame ($E_{\text{frame}}$) trade-offs.
  4. Quantitative sensitivity to offloading preprocessing from the ARM CPU to the KV260 FPGA fabric.

### 1.3 Provenance of the Calibration Numbers
Because no single vendor datasheet reports every pipeline stage (`acquisition`, `preprocess`, `H2D`, `infer`, `D2H`, `postprocess`, and `power`) in one table, `config/hardware_profiles.json` combines verified external sources with standard analytical equations:
* **Raspberry Pi 5 + Hailo-8 (`infer_ms`, power):** Calibrated from the Hailo Model Zoo (`HAILO8` benchmarks), HailoRT single-stream tests, and Sixfab RPi 5 AI HAT+ power measurements ($\approx 3.6\text{–}3.9\text{ W}$ idle, $\approx 6.53\text{ W}$ active).
* **AMD Kria KV260 `DPUCZDX8G B4096` (`infer_ms`, power):** Calibrated from AMD Vitis AI Model Zoo / Kria Smart Camera documentation and peer-reviewed KV260 YOLO papers (including `arXiv:2607.13106` for DPU-aware YOLO26n and *MDPI Applied Sciences* 16(21):10965 for KV260 stage profiling).
* **Bus Transfers (`h2d_ms`, `d2h_ms`) & Energy:** Derived analytically from tensor size divided by effective bus bandwidth plus driver overhead:
  $$T_{\text{transfer}} = \frac{\text{Tensor Size (MB)}}{\text{Effective Bandwidth (MB/s)}} + T_{\text{driver\_overhead}}$$
  and integrated power-over-time ($E_{\text{frame}} = \frac{P \cdot T}{1000 \cdot N_{\text{frames}}}$ in Joules).
* **Postprocessing (`postprocess_1_core`):** Set to $1.0\text{ ms}$ (KV260) and $0.4\text{ ms}$ (RPi 5) to reflect YOLO26n's native NMS-free `[1, 300, 6]` output.

---

## 2. Architectural Comparison & Hardware/Software Co-Design Rationale

### 2.1 Why Raspberry Pi 5 + Hailo-8 Has Lower Raw Latency Than KV260 + DPU
| Architectural Factor | Raspberry Pi 5 + Hailo-8 | AMD Kria KV260 (`DPUCZDX8G B4096`) | Impact on Latency |
| :--- | :--- | :--- | :--- |
| **Accelerator Silicon** | Dedicated AI **ASIC** (fixed-function dataflow NPU) | Soft-core **DPU** mapped onto general-purpose FPGA fabric | ASICs pack far more MAC units at higher clock speeds than FPGA LUTs/DSPs. |
| **Peak INT8 Compute** | **26 TOPS** with integrated on-chip SRAM | **$\approx 1.23\text{ TOPS}$** (4,096 ops/cycle @ $300\text{ MHz}$) | Hailo-8 has $\approx 20\times$ higher peak INT8 throughput, cutting raw inference to a few ms. |
| **Host ARM CPU** | Quad-core **Cortex-A76 @ $2.4\text{ GHz}$** (out-of-order) | Quad-core **Cortex-A53 @ $1.5\text{ GHz}$** (in-order) | RPi 5 runs OpenCV grayscale/letterbox preprocessing and postprocessing $\approx 2\text{–}3\times$ faster. |
| **Interconnect** | **PCIe Gen3 x1** ($\approx 1\text{ GB/s}$ theoretical) | On-chip **AXI DMA** to shared DDR4 | Both transfer a $640\times640$ tensor in $\approx 1\text{–}2\text{ ms}$. |

**Why KV260 Remains Compelling for the Thesis:** A Raspberry Pi 5 + Hailo-8 is a fixed-function system—you cannot add custom hardware blocks to it. On the KV260, you can implement custom hardware preprocessing directly inside the FPGA fabric, bypassing the slow ARM Cortex-A53 CPU.

### 2.2 Why Grayscale Conversion & Resizing Stay on the CPU Initially (and Why Offloading Them Matters)
* **Why CPU first:** Standard Vitis AI / Kria Smart Camera pipelines run OpenCV preprocessing on the ARM Cortex-A53. Modeling this baseline first proves *quantitatively* that the ARM CPU starves the DPU. Furthermore, `DPUCZDX8G B4096` already consumes a large share of the KV260's DSPs, LUTs, and BRAM; adding hardware preprocessing requires rebuilding the Vivado hardware platform (`.xsa`/`.xclbin`), which belongs in the hardware phase of the thesis.
* **Quantifying the payoff now:** Our `SimPy` `--sweep` includes a **KV260 FPGA-Preprocessing What-If** (dropping `preprocess_1_core` from $10.5\text{ ms}$ to $1.5\text{ ms}$). This predicts the exact FPS and utilization gain before investing weeks into RTL/HLS implementation.

### 2.3 Why YOLO26n Postprocessing Should Stay on the ARM CPU (Amdahl's Law Verdict)
* **Old models (YOLOv8n):** Decoding 8,400 anchors and running branch-heavy Non-Maximum Suppression (NMS) sorting was a major CPU bottleneck, yet awkward and area-expensive to implement in FPGA logic.
* **New model (YOLO26n, NMS-free `[1, 300, 6]`):** Postprocessing only scans at most 300 rows, filters `conf >= 0.5`, and rescales 4 coordinates—taking **$\approx 1.0\text{ ms}$ on KV260** and **$\approx 0.4\text{ ms}$ on RPi 5**.
* **Conclusion:** By Amdahl's Law, moving a $\le 1\text{ ms}$ task to the FPGA fabric would waste LUTs/BRAM, DMA synchronization overhead, and verification time for negligible speedup. The optimal hardware/software split is: **FPGA Fabric = DPU + (optional) Preprocessing; ARM CPU = YOLO26n Postprocessing + Pass/Fail Decision + Pipeline Control.**

---

## 3. Step-by-Step Transition Plan When Physical Hardware Arrives

Because our software architecture isolates all hardware calls behind `vision/base_accelerator.py` (`BaseAccelerator`), **90% of our repository (`vision/`, `config2`–`config4`, threading, queues, and `MetricsLogger`) transfers to the physical boards unchanged.**

### Phase 1: Board Bring-Up & Model Compilation
1. **AMD Kria KV260:**
   * **What to do:** Flash Ubuntu/PetaLinux with the `DPUCZDX8G B4096` overlay (`xmutil loadapp`). Apply the DPU-aware modifications from `arXiv:2607.13106` (SiLU $\rightarrow$ ReLU, $1\times1$ convolution attention mapping, Softmax $\rightarrow$ Hard-Sigmoid) if Vitis AI reports CPU subgraphs, quantize `models/cap_fp32.onnx` using Vitis AI static INT8 calibration on `dataset_gray/train/`, and compile to `models/cap_kv260.xmodel`.
   * **Why:** Ensures the entire YOLO26n graph executes on the DPU without slow ARM Cortex-A53 fallbacks, and replaces our interim dynamic INT8 quantization with true hardware static INT8.
2. **Raspberry Pi 5 + Hailo-8:**
   * **What to do:** Install HailoRT (`hailo-all` on Raspberry Pi OS 64-bit) and verify PCIe Gen3 x1 link speed (`dtparam=pciex1_gen=3`). Compile `models/cap_fp32.onnx` with the Hailo Dataflow Compiler using `dataset_gray/train/` for calibration to produce `models/cap_hailo8.hef`.
   * **Why:** Produces the native INT8 binary required by the Hailo-8 NPU and ensures the PCIe bus is not bottlenecked at Gen2 speeds.

### Phase 2: Implement Hardware `BaseAccelerator` Subclasses (1-Line Pipeline Swap)
1. **Create `pipelines/vart_dpu_accelerator.py` (`VartDPUAccelerator(BaseAccelerator)`):**
   * **What to do:** Load `cap_kv260.xmodel` using AMD's `xir` and `vart.Runner`. Implement `infer()` and `infer_async()` using `runner.execute_async()` and `runner.wait()`, returning `(raw_output, timing_dict)` with measured `h2d_ms`, `infer_ms`, `d2h_ms`, and `total_accel_ms`.
   * **Why:** Plugs directly into Configs 2, 3, and 4 without modifying a single line of preprocessing, queue management, or logging.
2. **Create `pipelines/hailo_accelerator.py` (`HailoAccelerator(BaseAccelerator)`):**
   * **What to do:** Load `cap_hailo8.hef` using `hailo_platform` (`VDevice`, `ConfigureParams`, `InferVStreams` / async inference API) and implement `infer()` and `infer_async()` returning `(raw_output, timing_dict)`.
   * **Why:** Guarantees an apples-to-apples software comparison—both boards run the exact same Python concurrency code.

### Phase 3: On-Board Micro-Benchmarking & Power Measurement
1. **Measure real per-stage latencies:**
   * **What to do:** Run `config1` through `config4` on both boards over 100+ frames (plus live camera feed) using `MetricsLogger`. Record actual `acquisition`, `preprocess_1_core`, `h2d_ms`, `infer_ms`, `d2h_ms`, `postprocess_1_core`, and `decision` times.
   * **Why:** Replaces every literature/analytical estimate in `config/hardware_profiles.json` with first-hand empirical measurements from your exact V Cola YOLO26n model.
2. **Measure real power & energy:**
   * **What to do:** Measure board power at idle and during steady-state Config 1–4 execution (using KV260's onboard INA260 sensor via `xmutil platformstats` and a USB-C inline power meter on the RPi 5 + Hailo-8). Compute real Joules per frame: $E_{\text{frame}} = \frac{P_{\text{avg}} \cdot T_{\text{total}}}{N_{\text{frames}}}$.
   * **Why:** Validates our analytical power model and lets you report true **FPS/Watt** efficiency in your thesis.

### Phase 4: Close the `SimPy` Validation Loop (Thesis Core Result)
* **What to do:** Update `config/hardware_profiles.json` with your Phase 3 measured stage latencies and power numbers, re-run `simulator/architecture_sim.py` for Configs 1–4, and compute the prediction error between `SimPy` and the physical boards:
  $$\text{Error (\%)} = \frac{\left| \text{SimPy}_{\text{predicted}} - \text{Hardware}_{\text{measured}} \right|}{\text{Hardware}_{\text{measured}}} \times 100$$
* **Why:** Proves that your `SimPy` discrete-event model accurately predicts real heterogeneous hardware behavior (typically within 5–10%), turning your simulation framework into a validated architectural design-space exploration tool.

### Phase 5: KV260 FPGA Fabric Preprocessing Offload (Hardware Co-Design Extension)
* **What to do:** Implement grayscale conversion (`0.299 R + 0.587 G + 0.114 B`) and $640\times640$ letterbox resizing in the KV260 FPGA fabric (via Vitis Vision HLS or a custom SystemVerilog AXI-Stream IP core) feeding directly into DDR/DPU memory, then re-run Config 4 on the KV260.
* **Why:** Directly tests the `SimPy` FPGA-preprocessing what-if prediction from Phase 4, demonstrating how FPGA reconfigurability can overcome the KV260's slower Cortex-A53 host CPU and narrow the end-to-end latency gap against the Raspberry Pi 5 + Hailo-8.