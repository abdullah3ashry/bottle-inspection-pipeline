# Real-Time YOLOv8 Bottle / Cap Inspection Pipeline

Comparative architecture and pipeline optimization study for real-time YOLOv8n (`640x640`, INT8) cap-inspection workloads across two edge platforms:

1. **AMD Kria KV260 Vision AI Starter Kit** (`kv260_dpu`): 4× ARM Cortex-A53 @ 1.5 GHz + FPGA DPU B4096 over AXI DMA
2. **Raspberry Pi 5 + Hailo-8** (`rpi5_hailo8`): 4× ARM Cortex-A76 @ 2.4 GHz + Hailo-8 NPU (26 TOPS) over PCIe Gen3 x1

---

## Repository Structure

```text
bottle-inspection-pipeline/
├── config/
│   └── hardware_profiles.json        # Calibrated latency & power profiles
├── data/
│   └── sample_images/                # 50-100 existing can/cap test images
├── docs/
│   ├── BENCHMARK_CALIBRATION_DOC.md  # Calibration sources & methodology
│   └── DECISION_LOG.md               # Architectural & interface decisions
├── models/                           # cap_best.pt, cap_fp32.onnx, cap_int8.onnx
├── vision/
│   ├── __init__.py
│   ├── preprocess.py                 # Letterbox resize & normalization
│   ├── postprocess.py                # YOLOv8 decoding, NMS & coordinate rescale
│   ├── decision.py                   # CAP_OK / NO_CAP_DEFECT classification
│   └── base_accelerator.py           # Abstract BaseAccelerator adapter interface
├── pipelines/
│   ├── __init__.py
│   ├── simulated_accelerator.py      # Timing-calibrated ONNX accelerator wrapper
│   ├── config1_seq_cpu.py            # Sequential CPU-only baseline
│   ├── config2_seq_accel.py          # Sequential CPU + Accelerator
│   ├── config3_pipelined.py          # 3-stage bounded-queue pipeline
│   └── config4_async_opt.py          # Async double-buffered + multi-worker CPU
├── simulator/
│   └── architecture_sim.py           # Deterministic SimPy discrete-event model
├── benchmarks/
│   ├── metrics_logger.py             # Per-frame timing, RSS memory & utilization
│   ├── run_experiments.py            # Automated multi-platform experiment runner
│   └── plot_results.py               # Publication-ready figure generator
├── requirements.txt
└── README.md
```

---

## Quickstart Setup (All Team Members)

1. Install **Python 3.10+**, **Git**, and **VS Code** (with the Microsoft **Python** extension).
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux / WSL:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. **Git workflow rule:** Never push directly to `main`. Create a feature branch (`git checkout -b memberX-feature`), commit often, and open a Pull Request for Member 1 to review and merge.

---

## Locked Stage & Interface Contracts

To keep Members 2, 3, 4, and 5 unblocked and prevent type mismatches across modules, all components **must** conform to the following exact signatures:

### 1. Vision Stages (`vision/`)

* **`vision/preprocess.py`**
  ```python
  def preprocess(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
  ```
  * **Input:** `frame_bgr` — BGR image (`np.ndarray`, `uint8`, shape `(H, W, 3)`).
  * **Behavior:** Letterbox-resize to `640x640` with gray `(114, 114, 114)` padding, BGR $\rightarrow$ RGB, normalize `/ 255.0`, transpose `HWC` $\rightarrow$ `CHW`, add batch axis.
  * **Returns:** `(input_tensor, ratio, (pad_w, pad_h))` where `input_tensor` has shape `(1, 3, 640, 640)` and dtype `np.float32`.

* **`vision/postprocess.py`**
  ```python
  def postprocess(
      raw_output: np.ndarray,
      ratio: float,
      pad: tuple[int, int],
      conf_thresh: float = 0.25,
      iou_thresh: float = 0.45,
  ) -> list[dict]:
  ```
  * **Input:** `raw_output` (`(1, 4 + num_classes, 8400)`), `ratio` (`float`), `pad` (`tuple[int, int]`).
  * **Behavior:** Transpose to `(8400, 4 + num_classes)`, filter by `conf_thresh`, convert `[cx, cy, w, h]` to `[x1, y1, x2, y2]`, run `cv2.dnn.NMSBoxes`, and rescale coordinates using `ratio` and `pad`.
  * **Returns:** List of detection dicts:
    ```python
    {"bbox": [x1, y1, x2, y2], "conf": float, "class_id": int}
    ```

* **`vision/decision.py`**
  ```python
  def decide(detections: list[dict]) -> str:
  ```
  * **Returns:** `"CAP_OK"` if a cap detection is present, otherwise `"NO_CAP_DEFECT"`.

### 2. Accelerator Adapter (`vision/base_accelerator.py`)

* **`BaseAccelerator.infer`**
  ```python
  def infer(self, input_tensor: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
  ```
  * **Input:** `input_tensor` of shape `(1, 3, 640, 640)` (`np.float32`).
  * **Returns:** `(raw_output, timing_dict)` where:
    * `raw_output` is the raw YOLOv8 ONNX output tensor (`np.ndarray`).
    * `timing_dict` reports accelerator-stage timings in milliseconds:
      ```python
      {
          "h2d_transfer_ms": float,
          "inference_ms": float,
          "d2h_transfer_ms": float,
          "total_accel_ms": float,
      }
      ```
  * **Adapter Swapability:** `SimulatedAccelerator` (VS Code laptop simulation), `VartDPUAccelerator` (KV260 deployment), and `HailoAccelerator` (RPi 5 + Hailo-8 deployment) all implement `BaseAccelerator` so pipeline code remains unchanged.

### 3. Metrics Logger (`benchmarks/metrics_logger.py`)

* **`MetricsLogger.log_frame`**
  ```python
  def log_frame(
      self,
      frame_id: int,
      t_acq: float,
      t_pre_start: float,
      t_pre_end: float,
      t_xfer_ms: float,
      t_infer_start: float,
      t_infer_end: float,
      t_post_start: float,
      t_post_end: float,
      decision: str,
  ) -> None:
  ```

---

## Hardware Profiles (`config/hardware_profiles.json`)

| Parameter | `kv260_dpu` (AMD Kria KV260) | `rpi5_hailo8` (RPi 5 + Hailo-8) |
| :--- | :--- | :--- |
| **CPU** | 4× ARM Cortex-A53 @ 1.5 GHz | 4× ARM Cortex-A76 @ 2.4 GHz |
| **Accelerator** | FPGA DPU B4096 (1 runner) | Hailo-8 26 TOPS (1 runner) |
| **Interconnect** | AXI DMA | PCIe Gen3 x1 |
| **Preprocess (1 core)** | 10.5 ms | 3.2 ms |
| **CPU FP32 Inference** | 220.0 ms | 68.0 ms |
| **H2D + D2H Transfer** | 1.5 ms + 0.8 ms = 2.3 ms | 1.2 ms + 0.6 ms = 1.8 ms |
| **Accel INT8 Inference** | 12.0 ms | 3.8 ms |
| **Postprocess (1 core)** | 5.5 ms | 2.1 ms |
| **Power (Idle / CPU / Accel)** | 4.5 W / +3.0 W / +3.5 W | 3.0 W / +3.2 W / +2.5 W |

See [docs/BENCHMARK_CALIBRATION_DOC.md](docs/BENCHMARK_CALIBRATION_DOC.md) for calibration methodology and cited references, and [docs/DECISION_LOG.md](docs/DECISION_LOG.md) for architectural decisions.
