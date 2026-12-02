# Team Roles, Rationale & Project Contributions

**Course:** Advanced Computer Architecture  
**Project Goal:** Answer one core computer architecture question: *How can we optimize the end-to-end execution pipeline of a YOLOv8 inspection system across a heterogeneous CPU + Accelerator architecture to maximize throughput (FPS), reduce latency, and eliminate hardware idle time?*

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
  [Member 2: Real YOLOv8 Vision Stages] ──► [Member 3: 4 Pipeline Configs] ──┐
     (Preprocess, Model, NMS, Decision)      (Seq, Accel, Pipelined, Async)  │
                                                                             ▼
                                                            [Member 5: Benchmarks, Plots & Demo]
                                                             (Proves what worked & validates SimPy)
```

If any single piece is missing, the final research paper cannot answer the project's objectives. Here is why each role matters.

---

## Member 1: Project Lead, Repo Setup & Hardware Calibration

### Why You Do What You Do
* **Locking down the folder structure and function signatures (`README.md` & stubs):** When 5 people write Python code in parallel, the #1 cause of wasted time is mismatched filenames, wrong function arguments, or broken imports. Setting up the exact file tree and stub functions on Day 1 ensures everyone's code plugs together cleanly without merge conflicts.
* **Building `config/hardware_profiles.json` and `BENCHMARK_CALIBRATION_DOC.md`:** Because we are running this project in VS Code without physical boards on every desk, our simulations are only as credible as the numbers we feed them. Gathering verified latency and power benchmarks (and documenting every source) turns our project from "made-up numbers" into a scientifically defensible computer architecture study.
* **Reviewing Pull Requests & maintaining `DECISION_LOG.md`:** Acting as the gatekeeper for `main` prevents broken code from blocking teammates, and logging *why* we made each design choice gives the team ready-made material for the final paper.

### How You Contribute to the Overall Project
You provide the **foundation and ground truth**. Without your hardware profiles, Member 3's `SimulatedAccelerator` and Member 4's `SimPy` model have no realistic numbers to simulate. Without your interfaces and PR merges, the other 4 members cannot integrate their code.

---

## Member 2: Vision & YOLOv8 Engineer

> **Current Status:** The interim `yolov8s` models (`models/cap_best.pt`, `cap_fp32.onnx`, `cap_int8.onnx`) and 60 labeled COCO bottle images (`data/sample_images/` + `data/sample_labels.json`) are already pre-loaded on `main`, so Member 2 can jump straight into `vision/` implementation.

### Why You Do What You Do
* **Exporting static FP32 & INT8 ONNX models (`cap_fp32.onnx`, `cap_int8.onnx`):** Real embedded accelerators (like FPGA DPUs and edge NPUs) only run fixed-shape, INT8-quantized neural networks. Exporting both versions lets us run real inference in Python and measure whether compressing weights to INT8 causes any drop in detection accuracy—one of the core evaluation metrics in our proposal.
* **Separating `preprocess.py`, `postprocess.py`, and `decision.py`:** In computer architecture, you cannot optimize a pipeline if everything is hidden inside one giant black-box function. Splitting the vision workload into distinct stages (resizing/letterboxing, neural inference, CPU-based NMS, and pass/fail decision) allows us to time each stage individually and expose where the CPU is slowing down the accelerator.

### How You Contribute to the Overall Project
You provide the **real computational workload**. Instead of testing our pipelines on fake dummy loops, Member 3 runs your actual image preprocessing, YOLOv8 inference, and NMS postprocessing. Your local timing breakdown and FP32 vs. INT8 accuracy table also directly fulfill the *Detection Accuracy* and *Workload Characterization* requirements of the proposal.

---

## Member 3: Pipeline & Concurrency Engineer

### Why You Do What You Do
* **Building `SimulatedAccelerator`:** This wrapper enforces real hardware constraints (a single physical accelerator lock + realistic transfer and inference delays) inside standard Python, allowing the whole team to test heterogeneous execution on ordinary laptops.
* **Implementing Configurations 1–4 (`config1` through `config4`):** This is the **heart of the computer architecture experiment**:
  * **Config 1 (Sequential CPU):** Establishes the "before" baseline—how slow the system is without hardware acceleration.
  * **Config 2 (Sequential CPU + Accelerator):** Proves that simply adding a fast accelerator isn't enough if the CPU and accelerator take turns waiting on each other.
  * **Config 3 (Pipelined with `queue.Queue`):** Demonstrates **pipeline parallelism**—overlapping Frame $N+1$ preprocessing with Frame $N$ inference and Frame $N-1$ postprocessing.
  * **Config 4 (Async + Multi-Worker CPU):** Demonstrates **asynchronous execution and workload allocation**—using multiple CPU threads for the bottleneck stage and hiding transfer overhead so the accelerator stays busy.

### How You Contribute to the Overall Project
You build the **actual architectural optimizations** that the project is testing. Your 4 runnable pipelines prove that our concurrency and scheduling strategies work in real code on real images, generating the live execution data that Member 5 benchmarks and Member 4 validates against.

---

## Member 4: Architecture Simulator (`SimPy`)

### Why You Do What You Do
* **Modeling the hardware in virtual time (`architecture_sim.py`):** Running Python on a Windows or macOS laptop introduces random background interruptions (**OS jitter**) and runs on a fast laptop CPU rather than an embedded ARM chip. `SimPy` eliminates that noise by simulating exact hardware resources (`4 ARM cores`, `1 bus`, `1 accelerator`) in deterministic virtual milliseconds.
* **Running Design-Space Sweeps (`--sweep`):** In real code, testing 5 different queue depths ($1, 2, 4, 8, 16$) or testing a "what-if" scenario (like moving image preprocessing from the ARM CPU onto the FPGA fabric) would take hours of rewriting and re-running. In `SimPy`, you can sweep all of those configurations in seconds and compute **CPU/Accelerator Utilization (%)** and **Estimated Energy per Frame (Joules)**.

### How You Contribute to the Overall Project
You fulfill **Phase 5 (Software Performance Modeling)** of the research proposal. Your simulator provides clean, jitter-free architectural insights (bottleneck limits, optimal buffer sizes, and energy efficiency) and lets the team compare *theoretical hardware performance* against Member 3's *live Python pipeline* to calculate model validation error.

---

## Member 5: Benchmarking, Metrics & Report Lead

### Why You Do What You Do
* **Building `MetricsLogger` (`metrics_logger.py`):** Good computer architecture research requires disciplined, consistent measurement. By providing one shared logging class, you guarantee that Configs 1–4 all record timestamps, RAM usage (`psutil`), and transfer overhead in the exact same format.
* **Building `run_experiments.py` & `plot_results.py`:** Raw numbers in a terminal don't prove an architectural claim—reproducible experiments and clear visuals do. Automating 3-trial runs across all 4 configs and generating publication-ready charts (especially the **End-to-End vs. Inference Latency** bar chart and the **Gantt Overlap Diagram**) visually proves *why* pipelining and async execution beat sequential execution.
* **Building `demo.py` & compiling the final report:** Tying everyone's results into one cohesive narrative and a 1-command live VS Code demo makes the team's 4 weeks of work immediately clear to the professor during grading.

### How You Contribute to the Overall Project
You turn the team's code into **verifiable research results**. You provide the Week 2 bottleneck chart that tells Member 3 *which* stage to parallelize in Config 4, you compute the SimPy validation error with Member 4, and you deliver the final evidence (metrics, figures, and live demo) that answers the project's research question.

---

## Quick Dependency Summary: Who Needs Whom?

| Member | Depends On | Unblocks |
| :--- | :--- | :--- |
| **Member 1** | Nobody (starts Day 1) | **Everyone** (Repo, `hardware_profiles.json`, interfaces) |
| **Member 2** | Member 1 (repo & function signatures) | **Member 3** (vision stages & ONNX models) & **Member 5** (accuracy table) |
| **Member 3** | Member 1 (profiles), Member 2 (vision), Member 5 (`MetricsLogger`) | **Member 5** (live benchmark data) & **Member 4** (validation baseline) |
| **Member 4** | Member 1 (`hardware_profiles.json`) | **Member 5** (`simpy_results.csv` for validation & sweep plots) |
| **Member 5** | Member 1 (repo) for Week 1; Members 2, 3, 4 for Weeks 2–4 | **Member 3** (Week 2 bottleneck chart) & **Final Submission** (plots, paper, demo) |