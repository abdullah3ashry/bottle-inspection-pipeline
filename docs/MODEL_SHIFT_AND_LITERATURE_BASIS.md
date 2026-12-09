# Architectural Shift from YOLOv8n to YOLO26n & Verified Literature Basis

**Course:** Advanced Computer Architecture  
**Project:** Real-Time V Cola Cap Inspection Pipeline (`AMD Kria KV260` vs. `Raspberry Pi 5 + Hailo-8`)  
**Related Decisions:** [`DEC-009`](DECISION_LOG.md) (YOLO26n Upgrade & DPU-Aware Assumption) and [`DEC-010`](DECISION_LOG.md) (Cached-Replay Accelerator Timing + `infer_async`)

> **Reader Note:** Every technical abbreviation and architectural concept in this document is defined in plain English on first use, and summarized at the end in **Section 4 (Plain-English Glossary of Key Terms)** so any teammate or reviewer can follow the hardware/software trade-offs without prior FPGA or YOLO internals background.

---

## 1. Why We Shifted from YOLOv8n to YOLO26n (Architectural Advantages)

Our V Cola cap-inspection handoff originally trained two 2-class (`0: cap_missing`, `1: cap_ok`) grayscale nano-scale detectors in **Open Neural Network Exchange (ONNX)** format—an open file standard that represents a trained neural network as a fixed computational graph so different runtimes and hardware compilers can execute it:
* **Baseline fallback (`YOLOv8n`):** Ultralytics' 2023 nano-scale detector (`[1, 6, 8400]` raw output).
* **Primary production model (`YOLO26n`):** Ultralytics' 2026 end-to-end nano-scale detector (`[1, 300, 6]` decoded output; Jocher et al., `arXiv:2606.03748`, June 2026; Hidayatullah & Tubagus, `arXiv:2602.14582`, Feb 2026).

*(Note: During Day-1 repository scaffolding, an 80-class COCO `YOLOv8s` file with output `[1, 84, 8400]` briefly served as a placeholder until our trained 2-class V Cola models arrived. Architecturally, our real design comparison is **2-class `YOLOv8n` (`[1, 6, 8400]`) vs. 2-class `YOLO26n` (`[1, 300, 6]`)**.)*

Shifting our primary workload from **YOLOv8n** to **YOLO26n** delivers two major computer-architecture advantages on heterogeneous **Central Processing Unit (CPU) + Hardware Accelerator** edge platforms:

### 1.1 Removal of Distribution Focal Loss (DFL)
* **How YOLOv8n works (with DFL):** Instead of predicting a bounding box's four edge offsets (`left`, `top`, `right`, `bottom`) as four single numbers, YOLOv8n uses **Distribution Focal Loss (DFL)**—a regression technique where the network predicts a discrete probability distribution (typically 16 bins per edge, 64 values per box) over possible edge locations, applies a **Softmax** normalization (an exponential math function that turns raw scores into probabilities summing to `1.0`), and computes a weighted average to obtain the final box coordinates.
* **Why DFL hurts edge accelerators:** Softmax layers and wide 64-channel box-regression heads add extra memory traffic, extra floating-point/lookup operations, and quantization sensitivity when compressing 32-bit floating-point (**FP32**) weights and activations down to 8-bit integers (**INT8**, the compact 1-byte number format required by edge FPGA and NPU engines).
* **What YOLO26n improves (DFL-free direct regression):** YOLO26n removes DFL completely (`reg_max = 1`) and predicts the four bounding-box coordinates **directly** (`arXiv:2606.03748`; `arXiv:2602.14582`). Eliminating DFL shrinks the detection head's compute footprint, simplifies static ONNX graph compilation, and improves INT8 quantization stability and hardware accelerator throughput.

### 1.2 Native NMS-Free One-to-One Detection Head
* **How YOLOv8n works (8,400 raw anchors + CPU NMS):** Across a `640×640` input image, YOLOv8n evaluates a grid of 8,400 spatial candidate locations ("anchors") and emits a raw tensor of shape **`[1, 6, 8400]`** (1 image, `4` box values + `2` class scores = `6` channels, across `8,400` anchors). Many neighboring anchors fire on the exact same bottle cap, producing dozens of overlapping duplicate boxes. Cleaning up those duplicates requires **Non-Maximum Suppression (NMS)**—a sequential postprocessing algorithm that sorts candidate boxes by confidence score, computes pairwise overlap (Intersection-over-Union), and deletes redundant boxes.
* **Why NMS is a severe CPU bottleneck:** Edge AI accelerators are massive matrix-multiplication engines; they excel at parallel convolutions, not sequential sorting and `if/else` branching. Consequently, NMS is forced onto the embedded host **ARM CPU** (such as the quad-core Cortex-A53 on the AMD Kria KV260). Empirical KV260 profiling (*MDPI Applied Sciences* 16(21):10965, Nov 2026) shows that host-CPU postprocessing + NMS can consume **over half (53.0%) of total end-to-end frame latency**, starving the accelerator.
* **What YOLO26n improves (NMS-free `[1, 300, 6]` output):** YOLO26n uses a dual-head training scheme with a **native one-to-one inference head** that learns to emit **one single best prediction per object** directly inside the neural network (`arXiv:2606.03748`; `arXiv:2602.14582`). Its exported ONNX graph outputs **`[1, 300, 6]`**—at most 300 already-decoded candidate boxes formatted as **`[x1, y1, x2, y2, conf, class_id]`**—requiring **zero NMS on the host CPU**. Host postprocessing shrinks to a sub-millisecond confidence check (`conf >= 0.5`) and coordinate rescale, shifting the primary host-CPU optimization target cleanly to **image preprocessing** and **bus-transfer overlap**.

---

## 2. KV260 DPU (`DPUCZDX8G`) Compatibility & The Hardware Caveat

Our primary modeled FPGA platform—the **AMD Kria KV260 Vision AI Starter Kit**—accelerates neural networks inside its Programmable Logic fabric using AMD's **Deep Learning Processing Unit (`DPU`, specifically `DPUCZDX8G B4096`)**, a pre-built programmable INT8 convolution engine compiled via the **AMD Vitis AI** toolchain.

To keep our computer-architecture study scientifically rigorous, we explicitly account for an important hardware deployment caveat when mapping modern attention-based YOLO architectures like **YOLO26n** onto `DPUCZDX8G`.

### 2.1 The Out-of-the-Box Hardware Limitation (Graph Splits & CPU Fallback)
Unlike older purely convolutional detectors (such as YOLOv3-Tiny or standard convolutional backbones), **YOLO26n** incorporates modern building blocks that are **not natively accelerated out of the box** by Vitis AI's `DPUCZDX8G` instruction set:
1. **`C2PSA` Spatial Attention Block (Query-Key-Value + Softmax):** Inside its feature-fusion neck, YOLO26n uses a **Cross-Stage Partial with Spatial Attention (`C2PSA`)** module (`arXiv:2602.14582`). Self-attention computes dynamic spatial importance weights using **Query-Key-Value (`QKV`)** tensor projections (multi-dimensional tensor reshapes, transposes, and dynamic matrix-matrix multiplications between *Query* and *Key* feature maps) normalized by a **Softmax** exponential operator.
2. **`SiLU` Activations:** Standard YOLO26n layers use **Sigmoid Linear Unit (`SiLU`)** activation functions ($x \cdot \sigma(x)$, a smooth non-linear curve requiring sigmoid multiplication) rather than piecewise-linear activations.

When an unmodified PyTorch/ONNX graph containing unsupported attention matrix multiplications, Softmax, or unmapped activation subgraphs is fed directly into the Vitis AI compiler for `DPUCZDX8G`, the compiler **splits (partitions) the neural network graph into multiple subgraphs**. Every unsupported operator triggers a **CPU Fallback**—meaning execution halts on the FPGA DPU, intermediate feature tensors are copied back over memory to the slow `1.5 GHz` ARM Cortex-A53 CPU, computed in software, and copied back to the DPU. That ping-pong serialization destroys end-to-end throughput.

### 2.2 The Verified DPU-Aware Solution (`arXiv:2607.13106`, July 2026)
A dedicated July 2026 FPGA deployment study—S. Karki, Q. A. Ahmed, and T. Jungeblut, *"No Attention, No Problem: DPU-Aware Attention Approximation in Modern YOLO on FPGA"* (*DPU-Aware Attention Approximation in Modern YOLO on FPGA*), **`arXiv:2607.13106`** (July 2026)—solved this exact problem for **YOLOv26n** across AMD's `DPUCZDX8G` IP family.

The authors demonstrate **three DPU-aware architectural modifications** (followed by INT8 Post-Training Quantization) that eliminate graph partitioning and restore **100% single-subgraph DPU execution** across all eight `DPUCZDX8G` core configurations (**`B512` through `B4096`**):

1. **Replacing `SiLU` Activations with Hardware-Native `ReLU`:** Substitutes smooth `SiLU` activations with **Rectified Linear Unit (`ReLU`)** ($\max(0, x)$), which `DPUCZDX8G` fuses directly inside its hardware MAC (multiply-accumulate) pipeline at zero extra cycle cost.
2. **Mapping Attention Operations onto `1×1` Convolutions:** Reformulates unsupported tensor-split and QKV spatial-attention projections into standard **`1×1` 2D convolutions** (including binary selection weights where splits are needed) and element-wise operations that map natively onto the DPU's convolution engines.
3. **Approximating `Softmax` Attention with `Hard-Sigmoid`:** Replaces the non-DPU exponential `Softmax` attention normalization with a piecewise-linear **`Hard-Sigmoid`** approximation ($\text{clip}(a \cdot x + b, 0, 1)$), keeping the entire `C2PSA` attention block inside INT8 DPU hardware without a single ARM CPU fallback.

### 2.3 Published Benchmark Result & Our Simulation Assumption
* **Published FPGA Throughput (`arXiv:2607.13106`):** With DFL removed and 100% DPU execution restored via the three adaptations above, **YOLOv26n achieved the highest end-to-end throughput among YOLOv8, YOLOv11, and YOLOv26** on Zynq UltraScale+ MPSoC hardware—reaching **`34.05 FPS` (`29.37 ms` end-to-end latency)** while reducing power consumption by up to ~3× compared to competing edge baselines.
* **Transparent Modeling Assumption in Our Repository:** Our `kv260_dpu` profile in [`config/hardware_profiles.json`](../config/hardware_profiles.json) (`DPUCZDX8G B4096`, `accel_inference_int8 = 12.0 ms` raw DPU kernel time, `14.3 ms` total H2D + DPU + D2H accelerator stage, zero mid-network CPU fallback) **explicitly assumes this `arXiv:2607.13106` DPU-aware adapted YOLO26n deployment** when targeting physical KV260 hardware in our larger follow-on thesis project. Meanwhile, in our VS Code laptop simulation (`pipelines/simulated_accelerator.py`), ONNX Runtime executes our standard trained `YOLO26n` graph functionally so 2-class V Cola bounding boxes and `CAP_OK` / `NO_CAP_DEFECT` decisions are 100% real.

---

## 3. Before-and-After Impact Table (`YOLOv8n` vs. `YOLO26n`)

The table below summarizes exactly what changed across our codebase and hardware profiles—and what remained untouched—when moving from `YOLOv8n` to `YOLO26n`:

| Pipeline / Config Component | Before (`YOLOv8n` 2-Class Baseline) | After (`YOLO26n` 2-Class Production Workload) | Architectural Impact on Our Study |
| :--- | :--- | :--- | :--- |
| **ONNX Output Shape** | **`[1, 6, 8400]`** — 8,400 raw overlapping anchor predictions (`[cx, cy, w, h, score_cls0, score_cls1]`) + DFL regression head. | **`[1, 300, 6]`** — at most 300 already-decoded final boxes (`[x1, y1, x2, y2, conf, class_id]`) from the DFL-free, NMS-free one-to-one head. | Shrinks D2H output tensor elements by **28×** (`50,400` $\rightarrow$ `1,800` floats; and **392×** vs. 80-class COCO `[1, 84, 8400]`) and eliminates duplicate-box decoding. |
| **`vision/postprocess.py`** | Transpose `(6, 8400)` $\rightarrow$ `(8400, 6)`, extract max class scores, decode `[cx, cy, w, h]` $\rightarrow$ top-left boxes, run **`cv2.dnn.NMSBoxes`**, then undo letterbox padding/ratio. | Vectorized confidence filter (**`conf >= 0.5`**) over 300 rows + **undo letterbox padding/ratio only** (`(x - pad) / ratio`). **No `cv2.dnn.NMSBoxes`.** | Cuts host-CPU postprocessing from several milliseconds down to **`<= 1.0 ms`** (`< 1 ms` on RPi 5 / x86), **shifting the primary host-CPU bottleneck to `preprocess.py`**. |
| **`config/hardware_profiles.json`** | `postprocess_1_core`: **`5.5 ms`** (`kv260_dpu`) and **`2.1 ms`** (`rpi5_hailo8`), modeling expensive ARM CPU anchor decode + OpenCV NMS. | `postprocess_1_core` lowered to **`1.0 ms`** (`kv260_dpu`) and **`0.4 ms`** (`rpi5_hailo8`); metadata updated to `YOLO26n` (`14.3 ms` KV260 / `5.6 ms` Hailo-8 accel totals preserved). | Both `SimulatedAccelerator` pipelines and `SimPy` (`simulator/architecture_sim.py`) reflect the NMS-free speedup and focus Config 4 multi-core scaling on **preprocessing + DMA/PCIe overlap**. |
| **`vision/preprocess.py` *(Unchanged)*** | 4-step grayscale contract: BGR $\rightarrow$ luminance gray (`0.299 R + 0.587 G + 0.114 B`), **letterbox** `640×640` (pad `114`), `/ 255.0`, stacked into 3 channels `[1, 3, 640, 640]` `float32`. | **Unchanged** — identical 4-step grayscale `640×640` `[1, 3, 640, 640]` `float32` tensor contract (`docs/reference_preprocess.py`). | Zero changes to camera/image ingestion; `preprocess_1_core` (`10.5 ms` KV260 / `3.2 ms` RPi 5) is now clearly isolated as the #1 ARM CPU stage. |
| **`vision/decision.py` *(Unchanged)*** | `0: cap_missing` or empty detections $\rightarrow$ `"NO_CAP_DEFECT"` (REJECT); `1: cap_ok` (with zero missing caps) $\rightarrow$ `"CAP_OK"` (PASS). | **Unchanged** — identical pass/fail inspection rule tested across all 62 real V Cola images (`47 NO_CAP_DEFECT`, `15 CAP_OK`). | Downstream factory pass/reject logic and `MetricsLogger` schemas remain 100% compatible. |

---

## 4. Plain-English Glossary of Key Terms

* **C2PSA (Cross-Stage Partial with Spatial Attention):** A feature-extraction block in YOLO26's neck that splits feature channels and uses spatial self-attention so the network focuses on important image regions (such as small bottle/can rims and caps) while ignoring background clutter.
* **CPU Fallback (Graph Partitioning):** What happens when an AI hardware compiler encounters a math layer the accelerator chip does not support—forcing the accelerator to pause, copy data back to the slower general-purpose CPU to run that layer in software, and copy the result back.
* **DFL (Distribution Focal Loss):** A bounding-box prediction method (used in YOLOv8) that predicts a 16-bin probability distribution for each box edge and averages them, rather than predicting the four edge coordinates directly as YOLO26n does.
* **DPU (Deep Learning Processing Unit — `DPUCZDX8G`):** AMD/Xilinx's programmable neural-network accelerator core loaded onto the KV260's FPGA fabric; the `B4096` configuration executes up to 4,096 INT8 multiply-accumulate operations per clock cycle.
* **Letterboxing:** Resizing an image to fit a square target (such as `640×640`) while preserving its original aspect ratio, filling any leftover border bars with neutral gray pixels (`114`) so objects do not look stretched or squashed.
* **NMS (Non-Maximum Suppression):** A postprocessing cleanup step required by older detectors (like YOLOv8n) that sorts thousands of overlapping candidate boxes and deletes duplicates; YOLO26n's one-to-one head eliminates NMS entirely.
* **ONNX (Open Neural Network Exchange):** A universal, framework-independent file format (`.onnx`) that freezes a trained neural network's layers and weights into a static graph for deployment across different CPUs and edge accelerators.
* **QKV (Query, Key, Value):** The three feature projections inside an attention layer—*Queries* and *Keys* are compared to score how strongly two image locations relate to each other, and those scores weight the *Values* to highlight key visual details.
* **ReLU (Rectified Linear Unit):** The simplest neural activation function, $\max(0, x)$ (keep positive numbers, turn negatives into zero), which executes natively at full speed inside FPGA DPU hardware.
* **SiLU (Sigmoid Linear Unit):** A smooth curved activation function, $x / (1 + e^{-x})$, used in standard PyTorch YOLO models; it slightly helps desktop training accuracy but lacks direct native hardware support on standard FPGA DPUs, where replacing it with `ReLU` avoids CPU fallbacks.
* **Softmax (vs. Hard-Sigmoid):** Softmax uses exponentials ($e^{x_i} / \sum e^{x_j}$) to convert raw attention scores into smooth probabilities summing to `1.0`; because exponentials and divisions are expensive in FPGA logic, DPU-aware models approximate it with **Hard-Sigmoid**, a fast straight-line ramp clipped between `0` and `1`.

---

## 5. Verified Academic Literature Supporting Every Project Pillar

1. **G. Jocher et al.**, *"Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models"*, `arXiv:2606.03748` (June 2026). — Official YOLO26 specification: native one-to-one NMS-free inference head, complete DFL removal, `ProgLoss`, `STAL` small-target label assignment, and `MuSGD`.
2. **P. Hidayatullah & R. Tubagus**, *"YOLO26: A Comprehensive Architecture Overview and Key Improvements"*, `arXiv:2602.14582` (Feb 2026). — Code-level architectural verification of YOLO26 (`C3k2`, `SPPF`, `C2PSA` spatial attention, `reg_max = 1` DFL removal, and dual one-to-many / one-to-one heads).
3. **S. Karki, Q. A. Ahmed, & T. Jungeblut**, *"No Attention, No Problem: DPU-Aware Attention Approximation in Modern YOLO on FPGA"* (*DPU-Aware Attention Approximation in Modern YOLO on FPGA*), `arXiv:2607.13106` (July 2026). — Proves YOLOv26n deploys with 100% DPU execution across all eight `DPUCZDX8G` configurations (`B512`–`B4096`) via `SiLU` $\rightarrow$ `ReLU`, `1×1`-convolution attention mapping, and `Softmax` $\rightarrow$ `Hard-Sigmoid` approximation, achieving the highest E2E throughput (**`34.05 FPS` / `29.37 ms`**) across YOLOv8, YOLOv11, and YOLOv26.
4. *"INT8-Quantized YOLOv8m for PCB Defect Detection on AMD Kria KV260: Accuracy and Deployment Performance Evaluation"*, *MDPI Applied Sciences* 16(21):10965 (Nov 2026). — Empirical KV260 `DPUCZDX8G B4096` industrial defect study showing near-lossless INT8 PTQ (`93.5%` $\rightarrow$ `93.2%` mAP@50) and proving that host-CPU NMS postprocessing (`53.0%`) + preprocessing (`29.0%`) dominate DPU time (`18.0%`) when NMS is not eliminated.
5. **R. Al Amin, M. Hasan, V. Wiese, & R. Obermaisser**, *"FPGA-Based Real-Time Object Detection and Classification System Using YOLO for Edge Computing"*, *IEEE Access*, Vol. 12, pp. 71439–71452 (2024), `doi:10.1109/ACCESS.2024.3404623`. — Vitis AI YOLO deployment on Kria KV260 validating real-time throughput within a ~3.5–4.5 W board power envelope.
6. **P. Ghoniya et al.**, *"Comparative Benchmarking of CPU, GPU, and NPU Architectures for Real-Time YOLOv8n Inference on Embedded Edge Platforms"*, *IJERT*, Vol. 15, Issue 03 (Mar 2026). — Benchmarks `640×640` nano-scale YOLO across RPi 5 CPU, Jetson Nano GPU, and RPi 5 + Hailo-8 NPU (`HailoRT` INT8) under Roofline and Amdahl's Law models.
7. *"Implementation of YOLOv8s Computer Vision for Conveyor"*, *TRIAC Journal* (2025/2026). — Industrial bottle-cap conveyor inspection on Raspberry Pi 5 + Hailo-8L demonstrating a `13.1×` FPS speedup over CPU-only execution.
8. **A. Pliatsios & M. Dossis**, *"Sem4EDA: A Knowledge-Graph and Rule-Based Framework for Automated Fault Detection and Energy Optimization in EDA-IoT Systems"*, *MDPI Computers* 15(2):103 (2026). — Validates Python `SimPy` discrete-event simulation with Gaussian timing distributions for heterogeneous embedded/FPGA timing and energy analysis.
