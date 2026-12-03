# FastSlow-Industrial-Vision-Pipeline

An end-to-end **Fast-Slow Collaborative Industrial Vision Quality Inspection System** built and benchmarked on **NVIDIA RTX 2080 Ti (11 GB, Turing `sm_75`)**, uniting:
1. **Fast Path (Edge Small-Object Detector)**: `YOLOv11s` trained on `PCB-DET` (9,666 images, 8 PCB defect classes, 88.5% small objects `<32×32 px`), deployed with **C++17 + TensorRT 8.6** (`FP16` / `INT8-Mixed` with RAII, pinned memory, `cudaMemcpyAsync`, `enqueueV3`) reaching **302.3 FPS (`3.308 ms`)** at `batch=1`.
2. **Slow Path (Industrial VLM Verifier)**: `Qwen2.5-VL-3B` (from [`Industrial-Defect-Qwen2.5VL`](https://github.com/Akarilii/Industrial-Defect-Qwen2.5VL), SFT + On-policy DPO anti-hallucination) adapted on 800 PCB ROI crops, quantized (`llmcompressor` W4A16 Int4 `3.17 GB` for Ampere+ / `vLLM` 4-bit BnB NF4 `4.81 GB` on Turing `sm_75`), and served asynchronously via **vLLM Continuous Batching + PagedAttention**.
3. **Async Fast-Slow Routing Gateway (`FastAPI` + `ByteTrack`)**: Non-blocking confidence routing (`>0.65` fast direct alert, `[0.25, 0.65]` zoomed ROI → async slow path), `ByteTrack` `track_id` 5-second cooldown deduplication, and bounded `asyncio.Queue` backpressure degradation — achieving **96.78% VLM peak shaving** across a 3,600-frame simulated conveyor video.

![Fast-Slow Collaborative PCB Inspection Demo](assets/demo.gif)

---

## Visual Acceptance Dashboard (RTX 2080 Ti `sm_75`)

![Quantitative Benchmark Dashboard](assets/benchmark_dashboard.png)

> **Full Recorded Data Archive**: All raw measured metrics (including PyTorch, ONNXRuntime GPU `7.214 ms / 138.6 FPS`, C++ TensorRT FP16/INT8-Mixed, vLLM `c=1/4/8`, and 3,600-frame E2E benchmark) are archived in [`docs/all_metrics.json`](docs/all_metrics.json) and the full chronological log [`docs/experiment_log.md`](docs/experiment_log.md).

---

## System Architecture

```mermaid
flowchart LR
    CAM["Industrial Camera Stream<br/>(640x640 @ 30+ FPS)"] --> FAST["Fast Path<br/>YOLOv11s (C++ TRT 8.6 / ByteTrack)"]
    FAST -->|"conf > 0.65"| ALERT["Fast Direct Alert<br/>(Zero Blocking)"]
    FAST -->|"conf in [0.25, 0.65]"| DEDUP["ByteTrack track_id<br/>5s Cooldown Dedup"]
    DEDUP -->|"Duplicate Track"| SKIP["Skip Redundant VLM Call<br/>(6,542 Skipped / 3,600 Frames)"]
    DEDUP -->|"New Ambiguous Track"| Q["Bounded asyncio.Queue<br/>(Backpressure Degrade if Full)"]
    Q -->|"Zoomed 196x196 ROI"| SLOW["Slow Path<br/>vLLM Qwen2.5-VL-3B 4-bit<br/>(Continuous Batching)"]
    SLOW -->|"Structured JSON Diagnosis"| MES["MES Async Ticket Reconciliation<br/>& Live Dashboard"]
```

---

## 1. Fast Path: `PCB-DET` Small-Object Ablation (`YOLOv11s`)

Dataset: **PCB-DET** (`9,666` images `640×640`, `train 7,693 / val 993 / test 980`, `8` defect classes; `88.5%` boxes `<32×32 px`, `49.1%` `<16×16 px`).

| Experiment | Configuration | Params | GFLOPs | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp 0** | `YOLOv11s` Baseline (`P3/P4/P5`) | 9.42M | 21.4 | 0.882 | 0.430 | **0.910** | **0.464** | **Selected for Fast Path** |
| **Exp 1** | `+ P2 (160×160)` Small-Object Head | 9.56M | 28.7 | **0.898** | **0.439** | 0.907 | 0.464 | +0.5%~+1.9% on 6/7 small classes, -4.9% on large `scratch`, +47% latency |
| **Exp 2** | `+ P2 + flipud + box=8.5 + dfl=2.0 + cos_lr` | 9.56M | 28.7 | 0.880 | 0.427 | 0.892 | 0.451 | Negative ablation (over-weighted box loss hurt localization) |

### Visual Bad Case Comparison (`Baseline Exp 0` vs `Improved +P2`)

![PCB-DET Bad Case Comparison](assets/pcb_badcase_compare.jpg)

> **How to read this visual**: Left = `Baseline YOLOv11s (Exp 0)`, Right = `Improved YOLOv11s-P2 (Exp 1)`. **Green box** = Ground Truth (GT), **Red box + Red label** = Model Prediction. When red overlaps green cleanly, the green box sits on top with red text next to it (True Positive). Notice the long horizontal `scratch` in the upper center: `Exp 0` (`scratch 0.77`) covers the full scratch cleanly, whereas `+P2` (`scratch 0.56`) only covers the left half — visually proving why `+P2` hurt large `scratch` localization (`-4.9%`) and why `Exp 0` was chosen for deployment.

---

## 2. C++17 & TensorRT 8.6 Four-Backend Acceleration Benchmark

![C++ TensorRT 4-Backend & INT8 Recovery](assets/trt_4backends_detail.png)

Hardware: **RTX 2080 Ti (11 GB, `sm_75`)**, `batch=1`, `imgsz=640×640`, 50 warmup + 500 `PCB-DET/test` images (`trt_cpp_infer/`).

| Backend | Precision | Avg Latency (ms) | P99 Latency (ms) | Throughput (FPS) | VRAM (MiB) | Test mAP@0.5 | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch (`ultralytics`) | FP32 | 11.933 | 12.894 | 83.8 | 354 | 0.910 | 1.00× |
| ONNXRuntime GPU | FP32 | 7.214 | 7.532 | 138.6 | — | 0.910 | 1.65× |
| **C++17 TensorRT 8.6** | **FP16** | **3.308** | **3.426** | **302.3** | **210** | **0.909 (-0.1%)** | **3.61×** |
| **C++17 TensorRT 8.6** | **INT8-Mixed** | **3.206** | **3.345** | **312.0** | **204** | **0.899 (-1.1%)** | **3.72×** |

### `trtexec` Pure Engine Breakdown (`GPU Compute Time` vs `Host Latency`)

Measured via `trtexec --warmUp=500 --iterations=300` on RTX 2080 Ti (`batch=1, 640×640`):

| Engine | Precision | GPU Compute Time (Mean / Median / P99) | Host Latency (Mean / Median / P99) | H2D (Mean) | D2H (Mean) | Pure Engine QPS | C++ E2E Total (incl. Pre/Post) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `best_fp16.engine` | **FP16** | **1.597 ms** / 1.580 ms / 2.060 ms | **2.187 ms** / 2.170 ms / 2.678 ms | 0.544 ms | 0.047 ms | **624.7 QPS** | 3.308 ms (302.3 FPS) |
| `best_int8_final.engine` | **INT8-Mixed** | **1.389 ms** / 1.384 ms / 1.409 ms | **1.971 ms** / 1.965 ms / 1.999 ms | 0.536 ms | 0.045 ms | **717.7 QPS** | 3.206 ms (312.0 FPS) |

> **Amdahl's Law Observation**: Pure GPU compute speeds up by `13.0%` (`1.597 → 1.389 ms`) with INT8-Mixed, while C++ E2E improves by `3.1%` (`3.308 → 3.206 ms`) because fixed PCIe transfer (`H2D+D2H ≈ 0.58 ms`) and CPU OpenCV preprocess + NMS postprocess (`≈ 1.12–1.23 ms`) dominate once GPU compute drops below 1.6 ms.

> **INT8 Mixed-Precision Calibration Finding**: Pure INT8 (`batch=8`, Entropy calibrator) suffered a `-10.4%` mAP@0.5 drop (`0.910 → 0.806`) on tiny `<16×16` PCB defects. Switching to a `batch=1` 500-image class-balanced `IInt8MinMaxCalibrator` and locking 92 sensitive layers (`/model.0/`, `/model.10/`, `/model.23/` detection head) to FP16 via `OBEY_PRECISION_CONSTRAINTS` recovered `mAP@0.5` to `0.899`. Single-image C++ vs PyTorch parity: confidence diff `≤ 0.0011`, bbox diff `≤ 0.7 px`.

---

## 3. Slow Path: `Qwen2.5-VL-3B` Quantization & `vLLM` Concurrency Benchmark

![vLLM Concurrency & 3600-Frame Peak Shaving](assets/vllm_and_peak_shaving.png)

Base model: `Qwen2.5-VL-3B-Industrial-Merged` (Project 1 SFT + On-policy DPO), further adapted on a **50/50 balanced 480-ROI PCB dataset** (`200` normal + `35×8 = 280` defects, 3-GPU DDP 3 epochs, `loss → 0.039`, `token_acc 98.15%`).

- **Offline `llmcompressor` W4A16 Int4 (`vlm_serving/quantize_int4.py`)**: Quantized LLM Linear layers to `W4A16` while explicitly ignoring `re:.*visual.*` (ViT + PatchMerger) and `lm_head`, shrinking weights from **`7.10 GB → 3.17 GB`** (ready for Ampere `sm_80+` Marlin INT4 deployment).
- **RTX 2080 Ti (`sm_75`) `vLLM 0.7.3` Serving (4-bit BnB vs Pure Lossless FP16)**:
  - Because `compressed-tensors` `W4A16` requires Marlin (`Min capability: 80 > 75`), we compared `vLLM 4-bit BnB` (`4.81 GB` VRAM) against **Pure Lossless FP16 (`--dtype half`, `9.43 GB` VRAM, ViT + Aligner + LLM 100% FP16)**:

| Engine | Precision / Quantization | Concurrency (`c`) | Avg TTFT (ms) | P95 TTFT (ms) | Total Throughput (tok/s) | 16-Req Wall Time (s) | Scaling vs HF `c=1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HF Transformers | 4-bit NF4 | 1 | 180.4 | — | 11.7 | — (serial) | 1.00× |
| vLLM 0.7.3 | 4-bit BnB + FP16 | 1 | 391.9 | 405.2 | 11.7 | 66.86 | 1.00× |
| vLLM 0.7.3 | 4-bit BnB + FP16 | 4 | 789.0 | 1067.9 | 39.9 | 19.60 | 3.41× |
| vLLM 0.7.3 | 4-bit BnB + FP16 | 8 | 1668.7 | 1792.6 | 44.1 | 17.74 | 3.77× |
| **vLLM 0.7.3** | **Pure FP16 (Lossless ViT)** | **1** | **141.0** | **193.4** | **26.1** | 29.95 | **2.23×** |
| **vLLM 0.7.3** | **Pure FP16 (Lossless ViT)** | **4** | **229.1** | **253.5** | **98.8** | 7.91 | **8.44×** |
| **vLLM 0.7.3** | **Pure FP16 (Lossless ViT)** | **8** | **407.7** | **412.6** | **181.4** | **4.31** | **15.50×** (`6.95×` vs FP16 `c=1`) |

---

## 4. End-to-End 3,600-Frame Fast-Slow System Benchmark

Simulated 30 FPS PCB conveyor belt (`3,600` frames, 80 boards: 2,700 anomalous + 900 normal frames), GPU 0 running `YOLOv11s + ByteTrack` async-routed to live **Pure FP16 `vLLM`** on GPU 2 (`pipeline_gateway/run_video_benchmark.py`).

| Pipeline Mode | Main-Thread FPS | VLM Calls / 3,600 Frames | ByteTrack Dedup Skipped | VLM Peak Shaving | Precision | Recall | F1 | False Alarm Rate (FAR ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure VLM (All Frames, FP16) | 0.43 FPS | 3,600 | 0 | 0.0% | — | — | — | — |
| YOLO-only Fast Path | 51.8 FPS | 0 | — | — | 78.58% | 97.81% | 87.15% | 80.00% |
| **Fast-Slow Collaborative (`FP16 vLLM`)** | **51.8 FPS** (**120×**) | **172** (`92` defect / **`80` FP filtered**) | **6,542** | **95.22%** | **80.27% (+1.69%)** | **97.81% (0 loss)** | **88.18% (+1.03%)** | **72.11% (-7.89%)** |

### Key Hardware/Quantization Root-Cause Fix (`sm_75`)
1. **Root Cause Identified**: When serving with `vLLM --quantization bitsandbytes` on Turing `sm_75`, `vLLM`'s BnB loader also quantized `Qwen2_5_VisionTransformer` (ViT) layers to 4-bit NF4, causing visual embedding collapse (`vlm_filtered_fp = 0`, collapsing to a single defect prior `mousebite`).
2. **Verified Fix**: Switching to **3-GPU balanced PCB ROI adaptation** (`41.7%` normal) + **Pure FP16 `vLLM`** (keeping ViT + Aligner + LLM 100% lossless in FP16) completely eliminated the collapse — boosting `c=8` throughput from **`44.1 → 181.4 tok/s` (`4.11×`)**, cutting VLM latency from **`6,050 → 2,345 ms`**, filtering **`80` YOLO false alarms**, and reducing FAR by **`-7.89%`** with **zero Recall loss (`97.81%`)**! On Ampere+ (`sm_80+`), our pre-built `llmcompressor W4A16` checkpoint (`ignore=["re:.*visual.*", "lm_head"]`, `3.17 GB`) achieves the same lossless-ViT protection at half the VRAM.

---

## Repository Structure

```text
FastSlow-Industrial-Vision-Pipeline/
├── assets/
│   ├── demo.gif                        # Split-screen Fast-Slow conveyor demo (8.74 MB)
│   ├── benchmark_dashboard.png         # 2x2 quantitative acceptance dashboard
│   ├── trt_4backends_detail.png        # 4-backend FPS/latency (incl. ORT GPU) & INT8 recovery
│   ├── vllm_and_peak_shaving.png       # vLLM c=1/4/8 TPS/TTFT & 3,600-frame peak shaving
│   └── pcb_badcase_compare.jpg         # Baseline Exp 0 vs Improved +P2 GT/Pred visual compare
├── docs/
│   ├── all_metrics.json                # Machine-readable complete benchmark dataset (all blocks)
│   └── experiment_log.md               # Full chronological experiment & debugging log
├── yolo_train/                         # PCB-DET EDA, P2 ablation, bad case visualization
│   ├── eda_pcb.py
│   ├── train_pcb.py
│   └── bad_cases/
├── trt_cpp_infer/                      # ONNX export, TRT 8.6 FP16/INT8 calibrator, C++17 async engine
│   ├── CMakeLists.txt
│   ├── src/main.cpp
│   ├── export_onnx.py
│   ├── build_trt_int8.py
│   └── benchmark_4backends.py
├── vlm_serving/                        # PCB ROI adaptation, llmcompressor W4A16, vLLM serving & bench
│   ├── build_pcb_roi_data.py
│   ├── quantize_int4.py
│   ├── start_vllm.sh
│   ├── benchmark_vllm.py
│   └── bench_hf_4bit.py
└── pipeline_gateway/                   # FastAPI async Fast-Slow routing gateway & 3,600-frame benchmark
    ├── app.py
    ├── run_video_benchmark.py
    └── e2e_benchmark.json
```

---

## Quick Start

```bash
# 1. Build C++17 TensorRT 8.6 inference engine
cd trt_cpp_infer && mkdir -p build && cd build
cmake .. && make -j$(nproc)
./yolo_trt_infer ../best_fp16.engine <image_dir> 500

# 2. Launch vLLM slow-path server (Ampere+: use W4A16 checkpoint; Turing sm_75: BnB 4-bit)
bash vlm_serving/start_vllm.sh

# 3. Launch FastAPI Fast-Slow Gateway
uvicorn pipeline_gateway.app:app --host 0.0.0.0 --port 8080
```
