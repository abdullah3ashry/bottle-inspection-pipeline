# Hardware Benchmark & Calibration Documentation

**Project:** Real-Time YOLOv8 Cap Inspection Pipeline (`YOLOv8n`, `640x640`, INT8 / FP32)  
**Config File:** [`config/hardware_profiles.json`](../config/hardware_profiles.json)  
**Calibration Status:** `literature_defaults_replace_with_board_measurements_in_larger_project`

---

## 1. Purpose & Modeling Methodology

Because development and simulation run on team laptops in VS Code without local Vivado, Vitis AI, or Hailo Dataflow Compiler toolchains, hardware execution is modeled using **calibrated analytical / discrete-event profiles** stored in `config/hardware_profiles.json`:

1. **Functional + Timing-Calibrated Layer (`pipelines/simulated_accelerator.py`):** Executes the actual exported YOLOv8 ONNX model via `onnxruntime` while enforcing single-accelerator locking (`threading.Lock`) and calibrated Host $\leftrightarrow$ Accelerator transfer + inference delays.
2. **Discrete-Event Model (`simulator/architecture_sim.py`):** Uses `SimPy` virtual simulation time with explicit `arm_cpu` (4 cores), `bus` (1 interconnect channel), and `accelerator` (1 runner) resources to isolate architectural pipeline scaling from host OS jitter.

Once physical KV260 and Raspberry Pi 5 + Hailo-8 hardware boards are available in the larger follow-on project, single-stage wall-clock measurements can be plugged directly into `config/hardware_profiles.json` without changing pipeline or simulator code.

---

## 2. Modeled Hardware Profiles

### 2.1 Platform A — AMD Kria KV260 Vision AI Starter Kit (`kv260_dpu`)

* **Compute Subsystem:** Quad-core ARM Cortex-A53 @ 1.5 GHz (`cores: 4`)
* **Accelerator:** FPGA DPUCZDX8G (`B4096`, `num_runners: 1`, typically clocked at ~275 MHz DPU / ~550 MHz subsystem clock)
* **Host–Accelerator Interconnect:** AXI DMA (`supports_async: true`)

| Stage / Parameter | Configured Value | Modeling Basis |
| :--- | :---: | :--- |
| `acquisition` | `2.0 ms` | Frame decode / buffer ingest on Cortex-A53 |
| `preprocess_1_core` | `10.5 ms` | Single-core Cortex-A53 letterbox resize (`640x640`), BGR$\rightarrow$RGB, normalization |
| `cpu_only_inference_fp32` | `220.0 ms` | YOLOv8n FP32 CPU baseline on ARM Cortex-A53 (Config 1) |
| `host_to_accel_transfer` | `1.5 ms` | AXI DMA host-to-DPU buffer transfer (`640x640x3` input) |
| `accel_inference_int8` | `12.0 ms` | INT8 DPU B4096 inference (~83 raw DPU FPS for lightweight Nano-scale detection) |
| `accel_to_host_transfer` | `0.8 ms` | AXI DMA output tensor readback |
| `postprocess_1_core` | `5.5 ms` | Single-core Cortex-A53 box decoding + OpenCV NMS |
| `decision` | `0.2 ms` | Threshold / class check (`CAP_OK` vs. `NO_CAP_DEFECT`) |
| `power_watts` (`idle` / `cpu_inc` / `accel_inc`) | `4.5 W` / `+3.0 W` / `+3.5 W` | Aligns with KV260 ~3.5–4.5 W idle and ~7.9–9.6 W active DPU board power |

**Architectural Insight:** On KV260, single-core ARM Cortex-A53 preprocessing (`10.5 ms`) + postprocessing (`5.5 ms`) = `16.0 ms`, which exceeds DPU execution (`12.0 ms`). Consequently, sequential execution (Config 2) leaves the DPU idle more than half the time unless CPU stages are pipelined or parallelized across the 4 Cortex-A53 cores (Configs 3 & 4).

---

### 2.2 Platform B — Raspberry Pi 5 + Hailo-8 (`rpi5_hailo8`)

* **Compute Subsystem:** Quad-core ARM Cortex-A76 @ 2.4 GHz (`cores: 4`)
* **Accelerator:** Hailo-8 NPU (26 TOPS INT8 peak, `num_runners: 1`)
* **Host–Accelerator Interconnect:** PCIe Gen3 x1 (`dtparam=pciex1_gen=3`, `supports_async: true`)

| Stage / Parameter | Configured Value | Modeling Basis |
| :--- | :---: | :--- |
| `acquisition` | `1.5 ms` | Frame decode / buffer ingest on Cortex-A76 |
| `preprocess_1_core` | `3.2 ms` | Single-core Cortex-A76 letterbox resize (`640x640`), BGR$\rightarrow$RGB, normalization |
| `cpu_only_inference_fp32` | `68.0 ms` | YOLOv8n FP32 CPU baseline on ARM Cortex-A76 (Config 1) |
| `host_to_accel_transfer` | `1.2 ms` | PCIe Gen3 x1 host-to-NPU tensor DMA |
| `accel_inference_int8` | `3.8 ms` | INT8 Hailo-8 NPU inference (accounts for single-stream RPi 5 host scheduling vs. synthetic `hailortcli` peak) |
| `accel_to_host_transfer` | `0.6 ms` | PCIe Gen3 x1 output tensor readback |
| `postprocess_1_core` | `2.1 ms` | Single-core Cortex-A76 box decoding + OpenCV NMS |
| `decision` | `0.1 ms` | Threshold / class check (`CAP_OK` vs. `NO_CAP_DEFECT`) |
| `power_watts` (`idle` / `cpu_inc` / `accel_inc`) | `3.0 W` / `+3.2 W` / `+2.5 W` | Aligns with RPi 5 idle ~3 W, Hailo-8 active ~2.5–4.5 W, and ~6–9 W total system draw |

**Architectural Insight:** Hailo-8 executes YOLOv8n INT8 in only `3.8 ms`, making host PCIe transfer (`1.8 ms` round-trip) plus Python CPU preprocessing/postprocessing (`5.3 ms` combined) larger than the NPU execution itself—making async double-buffering and multi-core CPU overlap critical to approaching NPU saturation.

---

## 3. Energy Estimation Formula

Both `SimPy` and benchmark summaries estimate per-frame energy (in Joules) using:

$$E_{\text{frame}} = \frac{P_{\text{idle}} \cdot T_{\text{total}} + P_{\text{CPU,inc}} \cdot T_{\text{CPU,busy}} + P_{\text{accel,inc}} \cdot T_{\text{accel,busy}}}{N_{\text{frames}}}$$

Where $P_{\text{idle}}$, $P_{\text{CPU,inc}}$, and $P_{\text{accel,inc}}$ map directly to `power_watts.system_idle`, `power_watts.cpu_active_incremental`, and `power_watts.accel_active_incremental` in `config/hardware_profiles.json`.

---

## 4. Verified Reference Links

1. **AMD / Xilinx Vitis AI & Model Zoo (UG1414):**  
   - Repository: https://github.com/Xilinx/Vitis-AI  
   - Model Zoo Performance & Quantization Docs: https://github.com/Xilinx/Vitis-AI/tree/master/model_zoo
2. **AMD Kria KV260 Hardware & B4096 DPU Overlays:**  
   - Kria Vitis Platforms (`kv260-benchmark-b4096` overlay sources): https://github.com/Xilinx/kria-vitis-platforms  
   - AMD Adaptive Support Portal (KV260 B4096 DPU tutorials & UG1089 / PG338 DPUCZDX8G docs): https://adaptivesupport.amd.com and https://www.amd.com/
3. **Raspberry Pi 5 + Hailo-8 Official Documentation:**  
   - Raspberry Pi AI Kit / AI HAT+ Hardware Documentation: https://www.raspberrypi.com/documentation/accessories/ai-kit.html  
   - Raspberry Pi AI Software & PCIe Gen 3 Configuration (`dtparam=pciex1_gen=3`): https://www.raspberrypi.com/documentation/computers/ai-software.html
4. **Hailo-8 YOLOv8 Benchmark Context:**  
   - Official Hailo Model Zoo reports up to `1,036 FPS` (YOLOv8n, `640x640x3`, INT8) and `491 FPS` (YOLOv8s, `640x640x3`, INT8) under synthetic `hailortcli` execution on 26 TOPS Hailo-8 (PCIe Gen3 reference host), while end-to-end Raspberry Pi 5 Python/OpenCV pipelines over PCIe Gen3 x1 are bounded by host transfer and CPU pre/postprocessing overhead.
