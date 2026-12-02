# Architectural Decision Log

This log records key interface, calibration, and architectural choices made across the 4-week project for traceability in the final report.

---

## DEC-001 — Unified `BaseAccelerator.infer()` Return Contract (Week 1)
* **Decision:** `BaseAccelerator.infer(self, input_tensor: np.ndarray)` returns `tuple[np.ndarray, dict[str, float]]` (`(raw_output, timing_dict)`).
* **Context:** Member 1's initial playbook snippet showed `-> np.ndarray`, while Member 3's `SimulatedAccelerator` specification required returning `(raw_output, timing_dict)` so `MetricsLogger` can isolate `h2d_transfer_ms`, `inference_ms`, and `d2h_transfer_ms` from end-to-end latency.
* **Rationale:** Locking `tuple[np.ndarray, dict[str, float]]` into the abstract interface guarantees that `SimulatedAccelerator`, future `VartDPUAccelerator` (KV260), and `HailoAccelerator` (RPi 5 + Hailo-8) remain drop-in compatible without breaking pipeline callers or metrics collection.

---

## DEC-002 — Repository Layout & Module Ownership (Week 1)
* **Decision:** Standardized on the `bottle-inspection-pipeline/` layout from `team_member_step_by_step_playbooks.md` (`vision/base_accelerator.py`, `simulator/architecture_sim.py`, `data/sample_images/`, `docs/`).
* **Rationale:** Aligning folder and module paths to one canonical layout prevents import mismatches between Member 2 (`vision/`), Member 3 (`pipelines/`), Member 4 (`simulator/`), and Member 5 (`benchmarks/`).

---

## DEC-003 — Keep YOLOv8 Decoding & NMS on Host CPU (Week 1)
* **Decision:** Export raw YOLOv8 ONNX output (`(1, 4 + num_classes, 8400)`) without embedded NMS, running `postprocess()` (`cv2.dnn.NMSBoxes`) on the ARM host CPU.
* **Rationale:** Both Vitis AI DPU B4096 and Hailo-8 execute tensor convolutions/activations efficiently in INT8, whereas branch-heavy Non-Max Suppression runs on the host CPU. Keeping NMS outside the ONNX graph allows explicit measurement and modeling of CPU postprocessing bottlenecks across Configs 1–4.

---

## DEC-004 — Literature-Calibrated JSON Profiles (Week 1)
* **Decision:** Store all platform latencies, core counts, bus models, and power terms in `config/hardware_profiles.json` (`kv260_dpu` and `rpi5_hailo8`) rather than hardcoding constants in Python or SimPy.
* **Rationale:** Ensures `SimulatedAccelerator` and `simulator/architecture_sim.py` share one single source of truth, enabling zero-code-change recalibration when real board measurements are collected later.
