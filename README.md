# FastSlow-Industrial-Vision-Pipeline

An end-to-end **Fast-Slow Collaborative Industrial Vision Quality Inspection System** built and benchmarked on **NVIDIA RTX 2080 Ti (11 GB, Turing `sm_75`)**, uniting:
1. **Fast Path (`C++17 + TensorRT 8.6 + pybind11`)**: `YOLOv11s` trained on `PCB-DET` (9,666 images, 8 PCB defect classes, `88.5%` small objects `<32×32 px`), compiled as both a standalone C++17 async engine and a zero-overhead `pybind11` Python extension **`pcb_trt_cpp.TrtDetector`** — achieving **`308.5 FPS` (`3.241 ms` E2E / `1.538 ms` pure GPU `cudaEvent`, `4.15×` vs PyTorch FP32)** with **`0.000000 px`** error vs native C++.
2. **Slow Path (`Qwen2.5-VL-3B` + `vLLM 0.7.3`)**: Adapted from [`Industrial-Defect-Qwen2.5VL`](https://github.com/Akarilii/Industrial-Defect-Qwen2.5VL) on balanced PCB ROIs and served in **Pure FP16** (`vLLM` PagedAttention + Continuous Batching), reaching **`181.4 tok/s`** at `c=8` (**`15.5×`** vs HF Transformers 4-bit), plus an offline `llmcompressor W4A16` checkpoint (`3.17 GB`, protecting ViT/`lm_head`) for Ampere+ (`sm_80+`).
3. **Async Fast-Slow Routing Gateway (`FastAPI` + `pcb_trt_cpp` + `ByteTrack`)**: Main thread defaults directly to **`pcb_trt_cpp.TrtDetector` (C++17 TRT FP16)** + `BYTETracker` 5s cooldown deduplication + bounded `asyncio.Queue(maxsize=64)` + Tight-Zoom `280×280` ROI routing — achieving **`121.2 FPS`** main-thread throughput (**`356×`** vs All-VLM), **`96.22%` VLM peak shaving**, and **zero Recall loss (`92.74%`) with `+0.48%` F1 & `-3.67%` FAR** across a 3,600-frame conveyor video!

> **Single Source of Truth**: All unified final benchmark numbers across Projects 01 / 02 / 03 are consolidated in **[`FINAL_METRICS_SUMMARY.md`](FINAL_METRICS_SUMMARY.md)**.

![Fast-Slow Collaborative PCB Inspection Demo](assets/demo.gif)

---

## Visual Acceptance Dashboard (RTX 2080 Ti `sm_75`)

![Quantitative Benchmark Dashboard](assets/benchmark_dashboard.png)

---

## 1. Fast Path: `PCB-DET` Small-Object Ablation & Bad Case Comparison

Dataset: **PCB-DET** (`9,666` images `640×640`, `train 7,693 / val 993 / test 980`, `8` defect classes; `88.5%` boxes `<32×32 px`, `49.1%` `<16×16 px`).

| Experiment | Configuration | Params | GFLOPs | Val mAP@0.5 | Test mAP@0.5 | Test mAP@0.5:0.95 | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Exp 0** | `YOLOv11s` Baseline (`P3/P4/P5`) | 9.42M | 21.4 | 0.882 | **0.910** | **0.464** | **Selected for Fast Path** |
| **Exp 1** | `+ P2 (160×160)` Small-Object Head | 9.56M | 28.7 | **0.898** | 0.907 | 0.464 | +0.5%~+1.9% on 6/7 small classes, -4.9% on large `scratch`, +47% latency |
| **Exp 2** | `+ P2 + flipud + box=8.5 + dfl=2.0` | 9.56M | 28.7 | 0.878 | 0.892 | 0.451 | Negative ablation |

![PCB-DET Bad Case Comparison](assets/pcb_badcase_compare.jpg)

---

## 2. Unified 3-Backend Benchmark (`PyTorch FP32` vs `C++ TRT FP16` vs `INT8-Mixed`) & `pybind11`

Evaluated in isolated GPU subprocesses on all **980 `PCB-DET/test` images** using the exact same `ap_per_class` mAP evaluator (`trt_cpp_infer/benchmark_unified_3backends.py`):

| Backend | Pure GPU (`cudaEvent`) | E2E Latency (Avg / P99) | E2E FPS | Speedup | Peak VRAM | Test `mAP@0.5` | Test `mAP@0.5:0.95` | Alignment Error (vs PyTorch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | `10.642 ms` (`94.0 FPS`) | `13.434 / 18.139 ms` | `74.4` | `1.00×` | `346 MiB` | `0.9095` | `0.4601` | Baseline (`0.0`) |
| **C++ TRT FP16 (Selected)** | **`1.538 ms` (`650.2 FPS`)** | **`3.241 / 4.845 ms`** | **`308.5`** | **`4.15×`** | **`202 MiB`** | **`0.9062` (`-0.33%`)** | **`0.4521` (`-0.80%`)** | `box ≤ 0.49 px`, `conf ≤ 0.0016` |
| **C++ TRT INT8-Mixed** | **`1.353 ms` (`738.9 FPS`)** | **`2.955 / 3.375 ms`** | **`338.4`** | **`4.55×`** | **`196 MiB`** | **`0.8914` (`-1.81%`)** | **`0.4386` (`-2.15%`)** | `box ≤ 1.12 px`, `conf ≤ 0.1253` |

- **`pybind11` Extension (`pcb_trt_cpp`) Verification (`trt_cpp_infer/verify_pybind.py`)**:
  - `detector = pcb_trt_cpp.TrtDetector(engine_path, conf_thresh=0.25, iou_thresh=0.45)` → `boxes = detector.infer(np_bgr_image)`
  - **`0.000000 px`** coordinate diff & `100%` class match vs standalone `./build/yolo_trt_infer`, Python-side E2E **`308.9 FPS` (`3.238 ms`)**!
- **Why Production Selects `FP16`**: Only `0.33%` `mAP@0.5` drop and `≤0.0016` confidence error (critical for preserving `[0.25, 0.65]` Fast-Slow routing thresholds), at `4.15×` speedup and `-41.6%` VRAM.

---

## 3. Slow Path: `vLLM` Pure FP16 Concurrency & Independent `PCB-DET/val` 320-ROI Business Metrics

### 3.1 `vLLM 0.7.3` Pure FP16 Concurrency Benchmark (`9.43 GB` VRAM)

| Engine | Precision | Concurrency (`c`) | Avg TTFT (ms) | P95 TTFT (ms) | Total Throughput (tok/s) | 16-Req Wall Time (s) | Scaling vs HF `c=1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HF Transformers | 4-bit NF4 | 1 | 180.4 | — | 11.7 | — (serial) | `1.00×` |
| **vLLM 0.7.3** | **Pure FP16** | **1** | **141.0** | **193.4** | **26.1** | `29.95` | **`2.23×`** |
| **vLLM 0.7.3** | **Pure FP16** | **4** | **229.1** | **253.5** | **98.8** | `7.91` | **`8.44×`** |
| **vLLM 0.7.3** | **Pure FP16** | **8** | **407.7** | **412.6** | **181.4** | **`4.31`** | **`15.50×`** (`6.95×` vs FP16 `c=1`) |

### 3.2 Independent `PCB-DET/val` 320-ROI Real Business Metrics (V1 → V2 Tight-Zoom Upgrade)

Evaluated strictly on **320 independent `PCB-DET/val` ROIs** (`160` scale-matched normal + `20×8 = 160` defect ROIs, zero train overlap):

| Model Stage | JSON Valid Rate | Normal FP Filter Rate (Specificity) | Defect Recall | **8-Class ClsAcc** |
| :--- | :---: | :---: | :---: | :---: |
| V1 Baseline: 196px Raw Crop + 64 tok + 480 ROI (FP16) | **100.00%** | **51.25%** | 38.75% | 7.50% |
| V2 Tight-Zoom 280px (Before Adapt: Zero-shot on PCB, 100 tok) | **100.00%** | 34.38% | 76.25% (`+37.5%`) | 13.12% |
| **V2 Upgraded: Tight-Zoom 280px + 100 tok + 2,400 ROI + Aligner (FP16)** | **100.00%** | **39.38%** | **96.88%** (`+58.1%` vs V1!) | **41.25%** (**`5.5×`** vs V1!) |

> **Per-class ClsAcc breakdown (V2)**: `scratch` **`100.0%`**, `pinhole` **`85.0%`**, `missinghole` **`80.0%`**, `shortcircuit` `40.0%`, `opencircuit` `25.0%`. Switching from raw `196×196` crops (`0.37%` defect area, 64 tokens) to `max(72, 1.8×box) → 280×280` cubic tight-zoom (`3.9×` zoom, 100 tokens) + 2,400 ROIs boosted fine-grained accuracy by **`5.5×`**!

---

## 4. End-to-End 3,600-Frame Fast-Slow Pipeline (`pcb_trt_cpp` C++ TRT + `ByteTrack` + V2 `vLLM`)

| Pipeline Mode | Fast Path Backend | Main-Thread FPS | Total Det Boxes | ByteTrack Skipped | VLM Calls Sent | VLM Peak Shaving | Precision | Recall | F1 | FAR ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure VLM (All Frames) | — | `0.34 FPS` | — | `0` | `3,600` | `0.0%` | — | — | — | — |
| Fast-only | `C++ TRT FP16` | `121.2 FPS` | `12,511` | — | `0` | — | `79.44%` | `92.74%` | `85.58%` | `72.00%` |
| **Fast-Slow V2** | **`C++ TRT FP16` (`pcb_trt_cpp`)** | **`121.2 FPS` (`356×`)** | `12,511` (`8,809` direct / `3,702` ambig) | **`3,539`** | **`136`** | **`96.22%`** | **`80.28% (+0.84%)`** | **`92.74% (0 loss!)`** | **`86.06% (+0.48%)`** | **`68.33% (-3.67%)`** |

---

## Quick Start

```bash
# 1. Build C++17 TensorRT executable & pybind11 Python extension (pcb_trt_cpp.so)
cd trt_cpp_infer && mkdir -p build && cd build
cmake .. && make -j$(nproc)
python ../verify_pybind.py

# 2. Launch vLLM Pure FP16 slow-path server
bash vlm_serving/start_vllm.sh

# 3. Launch FastAPI Fast-Slow Gateway (defaults to C++ TRT FP16; set USE_PYTORCH_FALLBACK=1 to debug)
uvicorn pipeline_gateway.app:app --host 0.0.0.0 --port 8080
```
