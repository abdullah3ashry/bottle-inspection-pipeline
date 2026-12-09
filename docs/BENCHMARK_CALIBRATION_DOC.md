# Hardware Benchmark & Calibration Documentation

**Project:** Real-Time V Cola Cap Inspection Pipeline (`YOLO26n`, 2 classes, grayscale, `640x640`, INT8 / FP32, NMS-free `[1, 300, 6]` output)  
**Config File:** [`config/hardware_profiles.json`](../config/hardware_profiles.json)  
**Canonical PDFs, BibTeX & Parameter Provenance:** [`docs/references/REFERENCE_INDEX.md`](references/REFERENCE_INDEX.md) · [`docs/references/references.bib`](references/references.bib) · [`docs/references/pdfs/`](references/pdfs/)  
**Calibration Status:** `literature_defaults_replace_with_board_measurements_in_larger_project`

---

## 1. Purpose & Modeling Methodology

Because development and simulation run on team laptops in VS Code without local Vivado, Vitis AI, or Hailo Dataflow Compiler toolchains, hardware execution is modeled using **calibrated analytical / discrete-event profiles** stored in `config/hardware_profiles.json`:

1. **Functional + Timing-Calibrated Layer (`pipelines/simulated_accelerator.py`):** Executes the real exported YOLO26n ONNX model via `onnxruntime` while enforcing single-accelerator locking (`threading.Lock()`) and calibrated Host $\leftrightarrow$ Accelerator transfer + inference delays. In the default cached mode the real model output is computed once outside the timed lock and replayed, and the lock is held for exactly the calibrated time via `_precise_wait()` (coarse `time.sleep` + 2 ms `perf_counter` busy-wait, immune to the 15.6 ms Windows timer tick). Measured on the team laptop: **14.31 ms** (`kv260_dpu`) and **5.60 ms** (`rpi5_hailo8`), versus ~80 ms when laptop CPU inference was (incorrectly) inside the timed region.
2. **Discrete-Event Model (`simulator/architecture_sim.py`):** Uses `SimPy` virtual simulation time with explicit `arm_cpu` (4 cores), `bus` (1 interconnect channel), and `accelerator` (1 runner) resources to isolate architectural pipeline scaling from host OS jitter. Python/SimPy discrete-event simulation with Gaussian-distributed timing is an established approach for system-level timing/power evaluation (Sem4EDA, *MDPI Computers* 15(2):103, 2026 — see §5 [R8]); we apply it with `jitter(mean_ms, pct=0.04)`.

Once physical KV260 and Raspberry Pi 5 + Hailo-8 boards are available in the larger follow-on project, single-stage wall-clock measurements can be plugged directly into `config/hardware_profiles.json` without changing pipeline or simulator code.

---

## 2. Modeled Hardware Profiles

### 2.1 Platform A — AMD Kria KV260 Vision AI Starter Kit (`kv260_dpu`)

* **Compute Subsystem:** Quad-core ARM Cortex-A53 @ 1.5 GHz (`cores: 4`)
* **Accelerator:** FPGA DPUCZDX8G (`B4096`, `num_runners: 1`, typically clocked at ~275 MHz; the same B4096 @ 275 MHz configuration is used in [R4])
* **Host–Accelerator Interconnect:** AXI DMA (`supports_async: true`)

| Stage / Parameter | Configured Value | Modeling Basis |
| :--- | :---: | :--- |
| `acquisition` | `2.0 ms` | Frame decode / buffer ingest on Cortex-A53 |
| `preprocess_1_core` | `10.5 ms` | Single-core Cortex-A53 gray conversion + letterbox (`640x640`) + normalization + channel replicate |
| `cpu_only_inference_fp32` | `220.0 ms` | Nano-scale YOLO FP32 CPU baseline on ARM Cortex-A53 (Config 1); recalibrate with YOLO26n board measurement |
| `host_to_accel_transfer` | `1.5 ms` | AXI DMA host-to-DPU buffer transfer (`640x640x3` input) |
| `accel_inference_int8` | `12.0 ms` | INT8 DPU B4096 inference of a nano-scale detector (~83 raw DPU FPS), assuming the DPU-aware adapted YOLO26n graph from [R3] (`arXiv:2607.13106`) with zero CPU fallback |
| `accel_to_host_transfer` | `0.8 ms` | AXI DMA output tensor readback (`300×6` decoded floats vs. `6×8400` in 2-class YOLOv8n) |
| `postprocess_1_core` | `1.0 ms` | **NMS-free** confidence filter (`conf >= 0.5`) over 300 decoded boxes + letterbox unpad/rescale (lowered from `5.5 ms` required by YOLOv8n `[1, 6, 8400]` anchor decode + OpenCV Non-Maximum Suppression [NMS]) |
| `decision` | `0.2 ms` | Class check (`CAP_OK` vs. `NO_CAP_DEFECT`) |
| `power_watts` (`idle` / `cpu_inc` / `accel_inc`) | `4.5 W` / `+3.0 W` / `+3.5 W` | Aligns with KV260 ~3.5–4.5 W idle and ~7.9–9.6 W active DPU board power; [R5] reports a 3.5 W KV260 YOLO system |

**Accelerator stage total:** `1.5 + 12.0 + 0.8 = 14.3 ms`.

**KV260 `DPUCZDX8G` Hardware Caveat & DPU-Aware Adaptation Assumption (`arXiv:2607.13106`):**  
Out of the box, YOLO26n contains a Cross-Stage Partial Spatial Attention (`C2PSA`) block (Query-Key-Value projections + `Softmax` normalization) and `SiLU` activation functions that AMD Vitis AI's `DPUCZDX8G` does not natively accelerate; compiling an unmodified graph causes subgraph splits and slow **CPU Fallback** onto the `1.5 GHz` ARM Cortex-A53. As proven by Karki et al. (*"DPU-Aware Attention Approximation in Modern YOLO on FPGA"*, `arXiv:2607.13106`, July 2026 [R3]), applying three DPU-aware modifications—(1) replacing `SiLU` activations with hardware-native `ReLU`, (2) mapping attention operations onto `1×1` convolutions, and (3) approximating `Softmax` attention with `Hard-Sigmoid`—restores 100% single-subgraph execution across all eight `DPUCZDX8G` configurations (`B512`–`B4096`). Combined with YOLO26n's removal of Distribution Focal Loss (DFL), the adapted YOLOv26n achieved **`34.05 FPS` (`29.37 ms` end-to-end latency)**, the highest end-to-end throughput among YOLOv8, YOLOv11, and YOLOv26. **Our `kv260_dpu` calibration profile explicitly assumes this DPU-aware adapted deployment** (see [MODEL_SHIFT_AND_LITERATURE_BASIS.md](MODEL_SHIFT_AND_LITERATURE_BASIS.md) for full details and glossary).

**Architectural Insight (Bottleneck Shift from Postprocessing to Preprocessing):** With YOLO26n's native NMS-free `[1, 300, 6]` head cutting `postprocess_1_core` from `5.5 ms` down to **`1.0 ms`**, single-core CPU work per frame is `2.0 + 10.5 + 1.0 + 0.2 = 13.7 ms`, close to the `14.3 ms` accelerator stage. Sequential execution (Config 2, ≈ `28.0 ms`/frame ≈ 36 FPS) therefore leaves the DPU idle roughly half the time; pipelining (Config 3) bounds throughput by the slowest stage (≈ `14.3 ms` → ≈ 70 FPS), and Config 4 (parallel preprocessing + overlapped transfers) pushes toward the `12.0 ms` DPU compute limit (≈ 83 FPS). Crucially, eliminating host-CPU NMS (which consumed 53% of frame time for YOLOv8m on KV260 in [R4]) shifts the #1 host-CPU bottleneck cleanly to **image preprocessing (`10.5 ms`) and AXI DMA transfer overlap**—empirically corroborated by Member 2's local Week 2 profiling ([`docs/quantization_results.md`](quantization_results.md)), where `vision.preprocess` (`3.17 ms`) is **`33.5×` heavier** than NMS-free `vision.postprocess` (`0.095 ms`).

---

### 2.2 Platform B — Raspberry Pi 5 + Hailo-8 (`rpi5_hailo8`)

* **Compute Subsystem:** Quad-core ARM Cortex-A76 @ 2.4 GHz (`cores: 4`)
* **Accelerator:** Hailo-8 NPU (26 TOPS INT8 peak, `num_runners: 1`)
* **Host–Accelerator Interconnect:** PCIe Gen3 x1 (`dtparam=pciex1_gen=3`, `supports_async: true`)

| Stage / Parameter | Configured Value | Modeling Basis |
| :--- | :---: | :--- |
| `acquisition` | `1.5 ms` | Frame decode / buffer ingest on Cortex-A76 |
| `preprocess_1_core` | `3.2 ms` | Single-core Cortex-A76 gray conversion + letterbox (`640x640`) + normalization + channel replicate |
| `cpu_only_inference_fp32` | `68.0 ms` | Nano-scale YOLO FP32 CPU baseline on ARM Cortex-A76 (Config 1); recalibrate with YOLO26n board measurement |
| `host_to_accel_transfer` | `1.2 ms` | PCIe Gen3 x1 host-to-NPU tensor DMA |
| `accel_inference_int8` | `3.8 ms` | INT8 Hailo-8 NPU inference (single-stream RPi 5 host scheduling vs. synthetic `hailortcli` peak); RPi 5 + Hailo-8 YOLOv8n benchmarking in [R6] |
| `accel_to_host_transfer` | `0.6 ms` | PCIe Gen3 x1 output tensor readback |
| `postprocess_1_core` | `0.4 ms` | **NMS-free** confidence filter (`conf >= 0.5`) over 300 decoded boxes + letterbox unpad/rescale (lowered from `2.1 ms` required by YOLOv8n `[1, 6, 8400]` decode + OpenCV NMS) |
| `decision` | `0.1 ms` | Class check (`CAP_OK` vs. `NO_CAP_DEFECT`) |
| `power_watts` (`idle` / `cpu_inc` / `accel_inc`) | `3.0 W` / `+3.2 W` / `+2.5 W` | Aligns with RPi 5 idle ~3 W, Hailo-8 active ~2.5–4.5 W, and ~6–9 W total system draw |

**Accelerator stage total:** `1.2 + 3.8 + 0.6 = 5.6 ms`.

**Architectural Insight:** Hailo-8 executes the INT8 model in only `3.8 ms`, so PCIe transfer (`1.8 ms` round-trip) plus CPU acquisition/preprocessing (`4.7 ms`) dominate. Sequential Config 2 costs ≈ `10.8 ms`/frame (≈ 93 FPS); pipelining is bounded by the `5.6 ms` accelerator stage (≈ 179 FPS) and async double-buffering with ≥2 preprocessing workers approaches NPU saturation (`3.8 ms` → ≈ 263 FPS). Async double-buffering and multi-core CPU overlap are therefore critical.

---

## 3. Energy Estimation Formula

Both `SimPy` and benchmark summaries estimate per-frame energy in **Joules**. All $T$ terms are in **milliseconds**, so the `1000` converts ms → s (W·s = J):

$$E_{\text{frame}} = \frac{P_{\text{idle}} \cdot T_{\text{total}} + P_{\text{CPU,inc}} \cdot T_{\text{CPU,busy}} + P_{\text{accel,inc}} \cdot T_{\text{accel,busy}}}{1000 \cdot N_{\text{frames}}}$$

Where $P_{\text{idle}}$, $P_{\text{CPU,inc}}$, and $P_{\text{accel,inc}}$ map directly to `power_watts.system_idle`, `power_watts.cpu_active_incremental`, and `power_watts.accel_active_incremental` in `config/hardware_profiles.json`. (Multiply by 1000 for mJ/frame in `fig4_util_energy.png`.)

---

## 4. Verified Reference Links (Vendor Documentation)

1. **AMD / Xilinx Vitis AI & Model Zoo (UG1414):**  
   - Repository: https://github.com/Xilinx/Vitis-AI  
   - Model Zoo Performance & Quantization Docs: https://github.com/Xilinx/Vitis-AI/tree/master/model_zoo
2. **AMD Kria KV260 Hardware & B4096 DPU Overlays:**  
   - Kria Vitis Platforms (`kv260-benchmark-b4096` overlay sources): https://github.com/Xilinx/kria-vitis-platforms  
   - AMD Adaptive Support Portal (KV260 B4096 DPU tutorials & UG1089 / PG338 DPUCZDX8G docs): https://adaptivesupport.amd.com and https://www.amd.com/
3. **Raspberry Pi 5 + Hailo-8 Official Documentation:**  
   - Raspberry Pi AI Kit / AI HAT+ Hardware Documentation: https://www.raspberrypi.com/documentation/accessories/ai-kit.html  
   - Raspberry Pi AI Software & PCIe Gen 3 Configuration (`dtparam=pciex1_gen=3`): https://www.raspberrypi.com/documentation/computers/ai-software.html
4. **Hailo-8 YOLO Benchmark Context:**  
   - The Hailo Model Zoo reports up to `1,036 FPS` (YOLOv8n) and `491 FPS` (YOLOv8s) at `640x640x3` INT8 under synthetic `hailortcli` execution on Hailo-8 (PCIe Gen3 reference host), while end-to-end Raspberry Pi 5 Python/OpenCV pipelines over PCIe Gen3 x1 are bounded by host transfer and CPU pre/postprocessing overhead.

---

## 5. Academic Literature Supporting the Calibration

Full architectural discussion in [MODEL_SHIFT_AND_LITERATURE_BASIS.md](MODEL_SHIFT_AND_LITERATURE_BASIS.md). Local open-access PDFs (`docs/references/pdfs/`), Overleaf-ready `IEEEtran` BibTeX entries ([`references/references.bib`](references/references.bib)), and a parameter-by-parameter **Hardware Profile Provenance Table** are indexed in [`references/REFERENCE_INDEX.md`](references/REFERENCE_INDEX.md).

* **[R1]** G. Jocher et al., "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models," arXiv:2606.03748, June 2026 (`jocher2026yolo26`, [local PDF](references/pdfs/Jocher_2026_Ultralytics_YOLO26_arXiv2606.03748.pdf)); see also R. Sapkota et al., "YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection," arXiv:2509.25164, Mar. 2026 (`sapkota2026yolo26`, [local PDF](references/pdfs/Sapkota_2026_YOLO26_Enhancements_arXiv2509.25164.pdf)). — NMS-free end-to-end head, DFL removal, and up to 43% faster CPU inference.
* **[R2]** P. Hidayatullah and R. Tubagus, "YOLO26: A Comprehensive Architecture Overview and Key Improvements," arXiv:2602.14582, Feb. 2026 (`hidayatullah2026yolo26`, [local PDF](references/pdfs/Hidayatullah_2026_YOLO26_Architecture_arXiv2602.14582.pdf)). — Code-level analysis of the dual (one-to-many / one-to-one) head, `Top-K` score selection, and `reg_max = 1`.
* **[R3]** S. Karki, Q. A. Ahmed, and T. Jungeblut, "No Attention, No Problem: DPU-Aware Attention Approximation in Modern YOLO on FPGA," arXiv:2607.13106, July 2026 (`karki2026dpu`, [local PDF](references/pdfs/Karki_2026_DPU_Aware_YOLO26_FPGA_arXiv2607.13106.pdf)). — Proves YOLOv26n deploys across all eight AMD `DPUCZDX8G` cores (`B512`–`B4096`) via `SiLU` → `ReLU`, `1×1`-conv attention mapping, and `Softmax` → `Hard-Sigmoid` approximation (INT8 PTQ), achieving `34.05 FPS` (`29.37 ms` E2E latency) and `8.760 W` on-chip power at `B4096`.
* **[R4]** İ. Budak, S. Bal, and H. Korkmaz, "INT8-Quantized YOLOv8m for PCB Defect Detection on AMD Kria KV260: Accuracy and Deployment Performance Evaluation," *MDPI Applied Sciences* 16(21):10965, Nov. 2026 (`budak2026yolov8m`, [local PDF](references/pdfs/Budak_2026_YOLOv8m_PCB_KV260_MDPI_AppSci.pdf)). — KV260 DPUCZDX8G B4096 @ 275 MHz; stage profile: preprocessing 29%, DPU 18%, postprocessing incl. NMS 53%.
* **[R5]** R. Al Amin, M. Hasan, V. Wiese, and R. Obermaisser, "FPGA-Based Real-Time Object Detection and Classification System Using YOLO for Edge Computing," *IEEE Access*, vol. 12, pp. 73268–73278, May 2024, doi:10.1109/ACCESS.2024.3404623 (`amin2024ieeeaccess`), and R. Al Amin and R. Obermaisser, "Real-Time Object Detection and Classification using YOLO for Edge FPGAs," arXiv:2507.18174 / *ELMAR 2025* (`amin2025edgefpga`, [local PDF](references/pdfs/Amin_2025_YOLO_Edge_FPGAs_KV260_arXiv2507.18174.pdf)). — Vitis AI INT8 YOLO on KV260 at 3.5 W (comparative KV260 table: 3.5–8.0 W).
* **[R6]** P. Ghoniya et al., "Comparative Benchmarking of CPU, GPU, and NPU Architectures for Real-Time YOLOv8n Inference on Embedded Edge Platforms," *IJERT*, vol. 15, no. 03, pp. 1–6, Mar. 2026, doi:10.5281/zenodo.18924065 (`ghoniya2026benchmarking`, [local PDF](references/pdfs/Ghoniya_2026_CPU_GPU_NPU_YOLOv8n_RPi5_Hailo8_IJERT.pdf)). — RPi 5 CPU vs. Jetson Nano vs. RPi 5 + Hailo-8 (HailoRT INT8: ~3 ms preprocess, ~2 ms PCIe DMA, ~5 ms host NMS, 60.8 FPS), validated with Roofline and Amdahl's Law; complemented by Sixfab's RPi 5 AI HAT+ Hailo-8 (26 TOPS, ~10.4 TOPS/W) benchmark (`sixfab2026aihat`).
* **[R7]** "Implementation of YOLOv8s Computer Vision for Conveyor," *TRIAC Journal*, 2025/2026. — Bottle-cap conveyor inspection on RPi 5 + Hailo-8L (reported 13.1× FPS speedup). *Team note: bibliographic details still to be confirmed against the published PDF before the final paper.*
* **[R8]** A. Pliatsios and M. Dossis, "Sem4EDA: A Knowledge-Graph and Rule-Based Framework for Automated Fault Detection and Energy Optimization in EDA-IoT Systems," *MDPI Computers* 15(2):103, Feb. 2026 (`pliatsios2026sem4eda`, [local PDF](references/pdfs/Pliatsios_2026_Sem4EDA_SimPy_MDPI_Computers.pdf)). — Uses Python `SimPy` discrete-event simulation with Gaussian-distributed telemetry to evaluate timing/energy behavior of heterogeneous hardware (incl. Xilinx Vivado FPGA timing/power models).
* **[R9]** X. Ji, S. Hu, H. Wang, W. Hao, and X. Li, "C2fDeploy: Function-Preserving Graph Rewriting to Eliminate Runtime Split Overhead on FPGA Deep Learning Processing Units," *MDPI Electronics* 15(19):4431, Sep. 2026 (`ji2026c2fdeploy`, [local PDF](references/pdfs/Ji_2026_C2fDeploy_KV260_MDPI_Electronics.pdf)). — Direct KV260 `DPUCZDX8G B4096` profiling with 1-ch grayscale replicated across 3 channels: consolidates 9 DPU / 19 CPU subgraphs into 1 DPU subgraph (`95.2×` speedup, `7.857 ms` / `127.28 FPS` @ `8.050 W` SOM power on nano-scale `deploy-n-512`, `+3.65 W` active DPU power delta, and `3,250.56 MB/s` AXI APM bandwidth).
