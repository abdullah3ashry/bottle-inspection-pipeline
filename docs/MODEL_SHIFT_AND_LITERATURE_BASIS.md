# Architectural Shift to YOLO26n & Verified Literature Basis

**Course:** Advanced Computer Architecture  
**Project:** Real-Time V Cola Cap Inspection Pipeline (`AMD Kria KV260` vs. `Raspberry Pi 5 + Hailo-8`)  
**Related Decisions:** [`DEC-009`](DECISION_LOG.md) (YOLO26n Upgrade) and [`DEC-010`](DECISION_LOG.md) (Cached-Replay Accelerator Timing + `infer_async`)

---

## 1. What Changed & Why

During initial Week 1 scaffolding, the repository used an interim pretrained 80-class COCO **`YOLOv8s`** surrogate (`class_id == 39` `"bottle"`, output tensor `[1, 84, 8400]` requiring host-CPU Non-Maximum Suppression) and 60 positive-only COCO bottle images so team interfaces could be drafted immediately.

In Week 2, we replaced the surrogate with our actual custom-trained **2-class grayscale V Cola cap-detection `YOLO26n`** model and synchronized the entire pipeline, hardware calibration profile, and simulator contract around it:

| Dimension | Previous Placeholder (`YOLOv8s` Surrogate) | Upgraded Production Workload (`YOLO26n` V Cola) |
| :--- | :--- | :--- |
| **Model Architecture** | Ultralytics `YOLOv8s` (anchor-free + DFL + external NMS) | Ultralytics **`YOLO26n`** (NMS-free end-to-end one-to-one head, DFL-free `reg_max=1`) |
| **Weights / ONNX Footprint** | `cap_best.pt` (`21.54 MB`), `cap_fp32.onnx` (`42.79 MB`), `cap_int8.onnx` (`10.99 MB`) | `cap_best.pt` (`5.19 MB`), `cap_fp32.onnx` (`9.41 MB`, opset 18), `cap_int8.onnx` (`2.75 MB`, dynamic `QUInt8`) |
| **Target Classes** | 80 COCO classes (`class_id == 39` `"bottle"` proxy) | **2 industrial classes:** `0: cap_missing` (REJECT), `1: cap_ok` (PASS) |
| **Preprocessing Contract** | 3-channel BGR $\rightarrow$ RGB letterbox (`640x640`) | **4-step grayscale contract:** BGR $\rightarrow$ luminance gray (`0.299R + 0.587G + 0.114B`) $\rightarrow$ letterbox `640x640` (pad `114`) $\rightarrow$ `/255.0` $\rightarrow$ replicate across 3 channels `[1, 3, 640, 640]` |
| **Output Tensor & Postprocessing** | `[1, 84, 8400]` $\rightarrow$ transpose + score max + `cv2.dnn.NMSBoxes` (`5.5 ms` KV260 / `2.1 ms` RPi 5) | **`[1, 300, 6]`** (`[x1, y1, x2, y2, conf, class_id]`) $\rightarrow$ **NMS-free** confidence mask (`conf >= 0.5`) + letterbox unpad (`1.0 ms` KV260 / `0.4 ms` RPi 5) |
| **Validation Dataset** | 60 COCO `val2017` bottle images (100% positive `CAP_OK` only) | **62 real V Cola can photos** (`1440x1920`, `61 cap_missing` + `61 cap_ok` boxes $\rightarrow$ **`47 NO_CAP_DEFECT`** & **`15 CAP_OK`** frames), looped to **100 frames/trial** |
| **Accelerator Timing Simulation** | Live laptop ONNX inference inside timed lock (~`81–85 ms` wall-clock bug) | **Cached real-output replay + `_precise_wait()`** outside laptop CPU bottleneck (**`14.31 ms`** `kv260_dpu` / **`5.60 ms`** `rpi5_hailo8`) + `BaseAccelerator.infer_async()` |

---

## 2. What Became Better (Architectural & Experimental Improvements)

### 2.1 Eliminates Host-CPU NMS Latency & Clarifies the Heterogeneous Bottleneck
In prior YOLO generations (`YOLOv8`), decoding 8,400 candidate anchors and executing sequential, branch-heavy Non-Maximum Suppression (`NMS`) on an embedded ARM CPU frequently dominated total frame time. Published KV260 (`DPUCZDX8G B4096`) defect-detection profiling shows host postprocessing + NMS taking **53.0% of end-to-end latency** (*MDPI Applied Sciences* 16(21):10965, Nov 2026 [4]).

By adopting **YOLO26n's native one-to-one end-to-end head** (`[1, 300, 6]`), NMS is eliminated completely [1, 2]. Single-core ARM postprocessing drops from `5.5 ms` $\rightarrow$ **`1.0 ms`** on KV260 (Cortex-A53) and from `2.1 ms` $\rightarrow$ **`0.4 ms`** on Raspberry Pi 5 (Cortex-A76). Architecturally, this isolates the remaining host-side bottleneck cleanly onto **image preprocessing** (`10.5 ms` on KV260, `3.2 ms` on RPi 5) and **AXI DMA / PCIe Gen3 x1 data-transfer overlap**—making pipeline parallelism (Config 3), multi-core CPU worker allocation + `infer_async()` double-buffering (Config 4), and Member 4's FPGA-preprocessing What-If sweep (`10.5 ms` $\rightarrow$ `1.5 ms`) far sharper and more instructive.

### 2.2 Removes Distribution Focal Loss (DFL) for Hardware Export & INT8 Quantization Stability
`YOLO26n` removes Distribution Focal Loss (`reg_max = 1`), replacing softmax-over-discrete-bins bounding-box regression with direct regression [1, 2]. Removing DFL reduces head FLOPs/memory traffic, shrinks the exported static ONNX graph by **>4.5×** (`42.79 MB` $\rightarrow$ `9.41 MB` FP32; `10.99 MB` $\rightarrow$ `2.75 MB` INT8), eliminates DFL quantization sensitivity during INT8 deployment, and reduces device-to-host (`D2H`) output payload by **392×** (`84 × 8,400 = 705,600` floats $\rightarrow$ `300 × 6 = 1,800` floats).

### 2.3 Enables True Pass/Reject Defect Testing on Real Industrial V Cola Data
Because all 60 placeholder COCO images contained bottles, the `"NO_CAP_DEFECT"` branch could previously only be exercised with synthetic blank images. Our 62 real V Cola validation images contain multi-can frames with **both** intact caps (`class_id = 1`, 61 instances) and missing caps (`class_id = 0`, 61 instances), producing **15 `CAP_OK` (PASS)** frames and **47 `NO_CAP_DEFECT` (REJECT)** frames in `data/sample_labels.json` alongside 9 golden reference checks in `data/golden/expected_outputs.json`.

### 2.4 Restores True Hardware-Calibrated Pacing in `SimulatedAccelerator`
Running ONNX Runtime on a laptop CPU inside the timed accelerator lock previously inflated `total_accel_ms` to ~`81–85 ms`, masking the modeled `14.3 ms` (`kv260_dpu`) and `5.6 ms` (`rpi5_hailo8`) hardware profiles. In addition, Windows' default ~`15.6 ms` OS timer tick causes plain `time.sleep(0.0056)` to overshoot short NPU intervals. Separating real ONNX evaluation into a thread-safe content-addressed cache (`use_cache=True`, `warmup_cache()`) *outside* `self._lock` and pacing the lock with `_precise_wait()` (coarse sleep + final `2 ms` `perf_counter` spin) achieves **`14.31 ms`** on `kv260_dpu` and **`5.60 ms`** on `rpi5_hailo8` while preserving 100% real YOLO26n predictions (and keeping `use_cache=False` for uncached parity tests).

---

## 3. Verified Academic Literature Supporting Every Project Pillar

Every modeling assumption, hardware choice, and architectural claim in this repository is grounded in peer-reviewed papers and primary technical preprints:

### Pillar 1 — YOLO26 Architecture, NMS-Free One-to-One Head & DFL Removal
1. **G. Jocher et al.**, *"Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models"*, `arXiv:2606.03748` (June 2026).  
   * **Relevance:** Primary architectural specification of YOLO26, introducing native one-to-one NMS-free end-to-end inference, complete removal of Distribution Focal Loss (DFL) for streamlined edge export and INT8 quantization, Progressive Loss (`ProgLoss`), Small-Target-Aware Label Assignment (`STAL`—directly beneficial for small bottle/can caps), and `MuSGD` optimization.
2. **P. Hidayatullah & R. Tubagus**, *"YOLO26: A Comprehensive Architecture Overview and Key Improvements"*, `arXiv:2602.14582` (Feb 2026).  
   * **Relevance:** Code-level structural verification of YOLO26 (`C3k2` backbone, shortcut-enhanced `SPPF` and `C2PSA` spatial attention neck, `reg_max = 1` DFL-free head, and dual one-to-many / one-to-one training-to-inference head design), documenting up to a 43% CPU-mode inference speedup from DFL/NMS elimination.

### Pillar 2 — Deploying YOLO26n on AMD FPGA `DPUCZDX8G` (`B512`–`B4096`)
3. **S. Karki, Q. A. Ahmed, & T. Jungeblut**, *"No Attention, No Problem: DPU-Aware Attention Approximation in Modern YOLO on FPGA"* (*DPU-Aware Attention Approximation in Modern YOLO on FPGA*), `arXiv:2607.13106` (July 2026).  
   * **Relevance:** Directly addresses deploying attention-equipped **YOLOv26n** onto AMD/Xilinx `DPUCZDX8G` (`B512`–`B4096`) cores via Vitis AI INT8 Post-Training Quantization. Proves that replacing unsupported `SiLU`/split/attention ops with DPU-native `ReLU`, binary-matrix $1\times 1$ convolutions, and scaled element-wise Query-Key `HardSigmoid` approximations enables 100% DPU execution without CPU subgraph fallbacks—achieving top end-to-end throughput (~34.05 FPS on Zynq UltraScale+ MPSoC) at ~3× lower power than competing edge implementations.

### Pillar 3 — AMD Kria KV260 `DPUCZDX8G B4096` Industrial Defect Detection & Stage Profiling
4. *"INT8-Quantized YOLOv8m for PCB Defect Detection on AMD Kria KV260: Accuracy and Deployment Performance Evaluation"*, *MDPI Applied Sciences* 16(21):10965 (Nov 2026).  
   * **Relevance:** Empirical deployment benchmark on our exact primary target platform (**AMD Kria KV260** with a single `DPUCZDX8G B4096` core via Vitis AI INT8 PTQ). Demonstrates near-zero INT8 accuracy degradation (93.5% FP32 $\rightarrow$ 93.2% INT8 mAP@50) while proving that host ARM Cortex-A53 preprocessing (29.0%) and NMS-heavy postprocessing (53.0%) overwhelm DPU execution (18.0%)—motivating both our shift to NMS-free YOLO26n and our multi-core pipelined/async designs (Configs 3 & 4).
5. **R. Al Amin, M. Hasan, V. Wiese, & R. Obermaisser**, *"FPGA-Based Real-Time Object Detection and Classification System Using YOLO for Edge Computing"*, *IEEE Access*, Vol. 12, pp. 71439–71452 (2024), `doi:10.1109/ACCESS.2024.3404623`.  
   * **Relevance:** Hardware-software co-design validation on the Xilinx Kria KV260 using Vitis AI quantization, confirming real-time edge throughput within a low ~3.5–4.5 W board power envelope consistent with `config/hardware_profiles.json`.

### Pillar 4 — Raspberry Pi 5 + Hailo-8 Edge Benchmarking & Conveyor Cap Inspection
6. **P. Ghoniya et al.**, *"Comparative Benchmarking of CPU, GPU, and NPU Architectures for Real-Time YOLOv8n Inference on Embedded Edge Platforms"*, *IJERT*, Vol. 15, Issue 03 (Mar 2026).  
   * **Relevance:** Benchmarks an identical `640x640` nano-scale YOLO workload across Raspberry Pi 5 CPU-only, Jetson Nano GPU, and **Raspberry Pi 5 + Hailo-8 AI HAT (HailoRT INT8)**, analyzing latency determinism, host CPU headroom, power efficiency, Roofline bounds, and Amdahl's Law—directly supporting our Config 1 vs. Configs 2–4 analysis on `rpi5_hailo8`.
7. *"Implementation of YOLOv8s Computer Vision for Conveyor"*, *TRIAC Journal* (2025/2026).  
   * **Relevance:** Industrial bottle-cap conveyor inspection case study on **Raspberry Pi 5 + Hailo-8L**, demonstrating a **13.1× FPS speedup** over CPU-only execution and validating the practical factory-conveyor framing of our V Cola cap-inspection workload.

### Pillar 5 — Python `SimPy` Discrete-Event Modeling for Heterogeneous ARM/FPGA Systems
8. **A. Pliatsios & M. Dossis**, *"Sem4EDA: A Knowledge-Graph and Rule-Based Framework for Automated Fault Detection and Energy Optimization in EDA-IoT Systems"*, *MDPI Computers* 15(2):103 (2026).  
   * **Relevance:** Validates using Python **`SimPy`** discrete-event simulation with Gaussian statistical timing distributions to generate realistic hardware timing, FPGA timing-constraint, and energy telemetry across heterogeneous embedded systems—supporting Member 4's `simulator/architecture_sim.py` virtual-time resource model and `jitter(mean_ms, pct=0.04)` methodology.
