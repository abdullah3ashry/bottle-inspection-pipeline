# Team Roles, Rationale & Project Contributions

**Course:** Advanced Computer Architecture  
**Project Goal:** Answer one core computer architecture question: *How can we optimize the end-to-end execution pipeline of a real-time **YOLO26n** industrial cap-inspection system across a heterogeneous CPU + Accelerator architecture to maximize throughput (FPS), reduce latency, and eliminate hardware idle time?*

This document explains **why** each of the 5 team members has their specific tasks and **how** their work directly enables the rest of the team to finish this 4-week project.

---

## How the 5 Roles Fit Together (The Big Picture)

Think of this project as a 5-piece assembly line:

```text
  [Member 1: Blueprint & Hardware Specs]
        │
        ├──► Gives exact hardware timing/power specs to ──► [Member 4: SimPy Hardware Simulator]
        │                                                            │
        └──► Gives clean interfaces & repo setup to ──┐              │ (Predicts ideal FPS,
                                                      ▼              │  utilization & energy)
  [Member 2: Real YOLO26n Vision Stages] ─► [Member 3: 4 Pipeline Configs] ──┐
     (Gray Letterbox, NMS-Free Decode,        (Seq, Accel, Pipelined, Async) │
      CAP_OK / NO_CAP_DEFECT Decision)                                       ▼
                                                            [Member 5: Benchmarks, Plots & Demo]
                                                             (Proves what worked & validates SimPy)
```

If any single piece is missing, the final research paper cannot answer the project's objectives. Here is why each role matters.

---

## Member 1: Project Lead, Repo Setup & Hardware Calibration

### Why You Do What You Do
* **Locking down the folder structure and function signatures (`README.md` & stubs):** When 5 people write Python code in parallel, the #1 cause of wasted time is mismatched filenames, wrong function arguments, or broken imports. Setting up the exact file tree and stub functions (`infer()`, `infer_async()`, vision contracts, `MetricsLogger`) ensures everyone's code plugs together cleanly without merge conflicts.
* **Building `config/hardware_profiles.json`, `BENCHMARK_CALIBRATION_DOC.md`, and `MODEL_SHIFT_AND_LITERATURE_BASIS.md`:** Because we are running this project in VS Code without physical boards on every desk, our simulations are only as credible as the numbers we feed them. Gathering verified latency and power benchmarks (`14.3 ms` KV260 DPU stage, `5.6 ms` RPi 5 + Hailo-8 stage, NMS-free `1.0 ms` / `0.4 ms` postprocessing) and documenting peer-reviewed sources turns our project into a scientifically defensible computer architecture study.
* **Reviewing Pull Requests & maintaining `DECISION_LOG.md`:** Acting as the gatekeeper for `main` prevents broken code from blocking teammates, and logging *why* we made each design choice (`DEC-001` through `DEC-011`) gives the team ready-made material for the final paper.

### How You Contribute to the Overall Project
You provide the **foundation and ground truth**. Without your hardware profiles, Member 3's `SimulatedAccelerator` and Member 4's `SimPy` model have no realistic numbers to simulate. Without your interfaces and PR merges, the other 4 members cannot integrate their code.

---

## Member 2: Vision & YOLO26n Engineer

> **Current Status (Weeks 1 & 2 COMPLETE):** `vision/preprocess.py`, `vision/postprocess.py`, and `vision/decision.py` are implemented and verified 100% against `data/golden/expected_outputs.json` (`DEC-012`), and the full 62-image FP32 vs. Static PTQ INT8 accuracy & timing study (`98.09%` vs. `98.72%` `mAP@50`, `95.16%` frame decision accuracy, `2.72 ms` `preprocess` vs. `0.088 ms` NMS-free `postprocess`) is published in [`docs/quantization_results.md`](quantization_results.md) via `benchmarks/quantize_static_int8.py` and `benchmarks/evaluate_quantization.py` (`DEC-013`, `DEC-014`). Member 3 is fully unblocked on `vision/`!

### Why You Do What You Do
* **Evaluating static FP32 & INT8 ONNX models (`cap_fp32.onnx`, `cap_int8.onnx`):** Real embedded accelerators (like FPGA DPUs and edge NPUs) only run fixed-shape, INT8-quantized neural networks. Having both FP32 and INT8 versions of our NMS-free, DFL-free YOLO26n model lets us run real inference in Python and measure whether compressing weights to INT8 causes any drop in detection or pass/reject decision accuracy—one of the core evaluation metrics in our proposal.
* **Separating `preprocess.py`, `postprocess.py`, and `decision.py`:** In computer architecture, you cannot optimize a pipeline if everything is hidden inside one giant black-box function. Splitting the vision workload into distinct stages (4-step grayscale letterbox resize, neural inference, NMS-free `[1, 300, 6]` confidence filtering + rescaling, and `CAP_OK` / `NO_CAP_DEFECT` pass/fail decision) allows us to time each stage individually and expose how YOLO26n eliminates the traditional host-CPU NMS bottleneck, shifting CPU pressure squarely onto preprocessing.

### How You Contribute to the Overall Project
You provide the **real industrial computational workload**. Instead of testing our pipelines on fake dummy loops or generic COCO surrogates, Member 3 runs your actual V Cola grayscale preprocessing, YOLO26n inference, NMS-free decoding, and defect decisions across images containing both intact and missing caps. Your local timing breakdown and FP32 vs. INT8 accuracy table directly fulfill the *Detection Accuracy* and *Workload Characterization* requirements of the proposal.

---

## Member 3: Pipeline & Concurrency Engineer

> **Current Status (COMPLETE — `DEC-016`):** `pipelines/simulated_accelerator.py`, `pipelines/common.py`, and Configs 1–4 (`config1_seq_cpu.py` through `config4_async_opt.py` with `DoubleBufferedAccelerator`) are **implemented and verified on `main`** (`4.28 → 81.94 FPS` on `kv260_dpu`; `13.63 → 256.99 FPS` on `rpi5_hailo8`). Note that Config 4's simultaneous transfer/compute overlap remains a modeled assumption pending physical hardware verification.

### Why You Do What You Do
* **Building `SimulatedAccelerator`:** This wrapper enforces real hardware constraints (a single physical accelerator `threading.Lock()` + exact calibrated H2D/inference/D2H delays free from laptop CPU inference inflation and Windows 15.6 ms timer overshoot) inside standard Python, allowing the whole team to test heterogeneous execution on ordinary laptops.
* **Implementing Configurations 1–4 (`config1` through `config4`, looping the 62 images to 100 frames per trial):** This is the **heart of the computer architecture experiment**:
  * **Config 1 (Sequential CPU):** Establishes the "before" baseline—how slow the system is without hardware acceleration.
  * **Config 2 (Sequential CPU + Accelerator):** Proves that simply adding a fast accelerator isn't enough if the CPU and accelerator take turns waiting on each other.
  * **Config 3 (Pipelined with `queue.Queue`):** Demonstrates **pipeline parallelism**—overlapping Frame $N+1$ preprocessing with Frame $N$ inference and Frame $N-1$ postprocessing.
  * **Config 4 (Async + Multi-Worker CPU via `infer_async()`):** Demonstrates **asynchronous execution and workload allocation**—using multiple CPU threads for the preprocessing bottleneck stage and hiding DMA/PCIe transfer overhead so the accelerator stays busy.

### How You Contribute to the Overall Project
You build the **actual architectural optimizations** that the project is testing. Your 4 runnable pipelines prove that our concurrency and scheduling strategies work in real code on real V Cola inspection images, generating the live execution data that Member 5 benchmarks and Member 4 validates against.

---

## Member 4: Architecture Simulator (`SimPy`)

> **Current Status (COMPLETE — `DEC-016`):** `simulator/architecture_sim.py` is **implemented and validated on `main`**, modeling Configs 1–4 and `--sweep` (`queue_depth` `{1, 2, 4, 8, 16}` + `workers` `{1..4}`) within **`0.00%–0.74%`** FPS error against the live Python pipelines. *(Optional extension: add the KV260 FPGA-preprocessing What-If sweep `10.5 ms` $\rightarrow$ `1.5 ms`.)*

### Why You Do What You Do
* **Modeling the hardware in virtual time (`architecture_sim.py`):** Running Python on a Windows or macOS laptop introduces random background interruptions (**OS jitter**) and runs on an x86 CPU rather than an embedded ARM chip. `SimPy` eliminates host noise by simulating exact hardware resources (`4 ARM cores`, `1 bus`, `1 accelerator`) in deterministic virtual milliseconds with controlled Gaussian jitter (`4%`).
* **Running Design-Space Sweeps (`--sweep`):** Testing 5 different queue depths ($1, 2, 4, 8, 16$) or testing a "what-if" scenario (moving grayscale + letterbox preprocessing from the ARM Cortex-A53 onto the KV260 FPGA fabric, cutting `10.5 ms` down to `1.5 ms`) takes seconds in `SimPy` and computes **CPU/Accelerator Utilization (%)** and **Estimated Energy per Frame (Joules)**.

### How You Contribute to the Overall Project
You fulfill **Phase 5 (Software Performance Modeling)** of the research proposal. Your simulator provides clean, jitter-free architectural insights (bottleneck limits, optimal buffer sizes, and energy efficiency) and lets the team compare *theoretical hardware performance* against Member 3's *live Python pipeline* to calculate model validation error.

---

## Member 5: Benchmarking, Metrics & Report Lead

> **Current Status (Code, Benchmarks, Plots & Demo COMPLETE — `DEC-016`):** `benchmarks/metrics_logger.py`, `benchmarks/run_experiments.py`, `benchmarks/plot_results.py` (`docs/figures/fig1`–`fig5`), and `demo.py` are **implemented and verified on `main`**. Remaining deliverable: formal Literature Review (`docs/references/`) + final paper/slide assembly.

### Why You Do What You Do
* **Building `MetricsLogger` (`metrics_logger.py`):** Good computer architecture research requires disciplined, consistent measurement. By providing one shared thread-safe logging class, you guarantee that Configs 1–4 all record timestamps, RAM usage (`psutil`), and transfer overhead in the exact same format.
* **Building `run_experiments.py` & `plot_results.py`:** Raw numbers in a terminal don't prove an architectural claim—reproducible experiments (3 trials × 100 frames per config per platform) and clear visuals do. Generating the 5 publication-ready charts in `docs/figures/` (especially **End-to-End vs. Inference Latency** and the **Gantt Overlap Diagram**) visually proves *why* pipelining and async execution beat sequential execution.
* **Building `demo.py` & compiling the final report:** Member 5 owns `demo.py` at the repository root—tying everyone's results into a 1-command live VS Code comparison (`CAP_OK` / `NO_CAP_DEFECT`, FPS, speedup) and a cohesive research paper.

### How You Contribute to the Overall Project
You turn the team's code into **verifiable research results**. You provide the Week 2 bottleneck chart that guides Config 4's worker allocation, compute the SimPy validation error with Member 4, and deliver the final evidence (metrics, figures, paper, and `demo.py`) that answers the project's research question.

---

## Quick Dependency Summary: Who Needs Whom?

| Member | Depends On | Unblocks / Status |
| :--- | :--- | :--- |
| **Member 1** | Nobody | **Complete** (Repo, `hardware_profiles.json`, `BaseAccelerator`, `docs/references/`, PR #1 merged) |
| **Member 2** | Member 1 (repo & contracts) | **Complete** (`vision/` stages + Static PTQ + `docs/quantization_results.md`) |
| **Member 3** | Member 1, Member 2, Member 5 (`MetricsLogger`) | **Complete** (`pipelines/common.py` + `SimulatedAccelerator` + Configs 1–4) |
| **Member 4** | Member 1 (`hardware_profiles.json`) | **Complete** (`simulator/architecture_sim.py` + `--sweep` validated within `0.74%` FPS error) |
| **Member 5** | Members 1–4 | **Code/Experiments/Plots/Demo Complete** (`metrics_logger.py`, `run_experiments.py`, `fig1`–`fig5`, `demo.py`); final Literature Review & paper assembly next |
