# FastSlow-Industrial-Vision-Pipeline

> 面向工业 AOI 产线的**高精度微小缺陷检测 + C++17 TensorRT 8.6 高性能异步推理**（项目二前半段 · 快路径已 100% 闭环；后半段将与 `Qwen2.5-VL-3B` 慢路径合体构建快慢协同巡检网关）。

---

## 1. 项目亮点与核心实测成果（RTX 2080 Ti `sm_75`）

* **数据驱动的问题定位（EDA）**：在工业 `PCB-DET` 数据集（9,666 张 `640×640` 图像，8 类缺陷，train/val/test 8:1:1）量化统计出 **`<32×32` 小目标占比 88.5%、`<16×16` 极小目标占比 49.1%**，除 `scratch`（3.9%）外其余 7 类小目标占比达 `94%–100%`。
* **受控消融与精度-速度 Trade-off**：设计 `YOLOv11s-P2`（引入 `stride=4, 160×160` 微小目标检测头）与增强策略对比实验；在独立 `test` 集（980 图 / 5,082 框）系统分析小目标涨点与大目标/算力开销的权衡，选定最优高速部署权重。
* **TensorRT 8.6 INT8 量化排障与混合精度恢复**：针对 `YOLOv11s` 全层 INT8 熵校准掉点 `10.4%` 的真实工程问题，定位到 **`batch=8` 校准步长失配 + `C2PSA` 注意力层 / `Detect` 头动态范围过大** 两大根因；改用 `batch=1` 500 图类别均衡 `IInt8MinMaxCalibrator` + 92 个敏感层（Stem / C2PSA / Detect）FP16 回退，将 `mAP@0.5` 从 `0.806` 救回 **`0.899`（+9.3%）**，其中 `missinghole` 从 `0.586 → 0.943`、`pinhole` 从 `0.717 → 0.913`。
* **纯 C++17 高性能异步推理工程**：基于 `CMake + OpenCV 4.10 + CUDA 12 + TensorRT 8.6`，实现 RAII 显存管理、**`cudaMallocHost` 锁页内存（Pinned Memory）**、`cudaMemcpyAsync` + `enqueueV3` 异步流与自适应多头后处理 NMS；与 PyTorch 单图精度完全对齐（置信度误差 `≤ 0.0011`、坐标误差 `≤ 0.7 px`），端到端延迟压至 **`3.21 ms / 312.0 FPS`（相对 PyTorch FP32 提速 `3.72×`，显存降低 `42.4%`）**。

---

## 2. 工程目录结构

```text
FastSlow-Industrial-Vision-Pipeline/
├── yolo_train/                     # 算法探索、消融实验与难例可视化
│   ├── eda_pcb.py                  # PCB-DET 数据集体检脚本（类别/尺度分布）
│   ├── eda_summary.png             # 训练集类别与 COCO 尺度占比可视化
│   ├── yolo11s_p2.yaml             # 自定义 YOLOv11s-P2 (P2/4~P5/32) 网络结构
│   ├── train_baseline.sh           # Exp 0 Baseline 训练脚本 (seed=42, batch=16)
│   ├── train_p2.sh                 # Exp 1 +P2 检测头消融训练脚本
│   ├── train_p2_aug.sh             # Exp 2 +P2+增强/损失加权反向消融脚本
│   ├── find_bad_cases.py           # 独立 test 集典型漏检难例自动抓取脚本
│   ├── compare_vis.py              # Baseline vs P2 并排可视化对比脚本
│   ├── assets/                     # 混淆矩阵等评测图表
│   └── bad_cases/                  # 6 组不同电路板的难例与前后对比图
└── trt_cpp_infer/                  # TensorRT 8.6 量化与 C++17 异步推理工程
    ├── export_and_ort_bench.py     # 静态简化 ONNX 导出 + PyTorch/ORT 数值对齐与压测
    ├── int8_calibrator.py          # 500 图类别均衡 INT8 校准器（支持 Entropy/MinMax + 敏感层 FP16 混合精度）
    ├── CMakeLists.txt              # 免 root 链接 Conda OpenCV 4.10 + CUDA 12 + TensorRT 8.6
    ├── include/trt_detector.hpp    # RAII TensorRT 检测器接口（Pinned Memory + CUDA Stream）
    └── src/
        ├── trt_detector.cpp        # LetterBox 预处理、enqueueV3 异步推理、自适应输出解码与 NMS
        └── main.cpp                # 单图可视化对齐 & 500 帧 Warmup 分阶段/P99 压测入口
```

---

## 3. PCB-DET 数据集 EDA 与涨点消融实验

![PCB-DET EDA Summary](yolo_train/eda_summary.png)

### 3.1 消融实验表（80 Epochs, `imgsz=640`, `batch=16`, `seed=42`, 单卡 RTX 2080 Ti）

| 实验 | 架构与策略 | Params | GFLOPs | Val `mAP@0.5` | Val `mAP@0.5:0.95` | Test `mAP@0.5` | Test `mAP@0.5:0.95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 0** | `YOLOv11s` Baseline (P3–P5, 8,400 anchors) | 9.42M | 21.4 | 0.882 | 0.430 | **0.910** | **0.464** |
| **Exp 1** | `+ P2 (160×160)` 微小缺陷检测头 (34,000 anchors) | 9.56M | 28.7 | **0.898 (+1.6%)** | **0.439 (+0.9%)** | 0.907 | **0.464** |
| **Exp 2** | `+ P2 + flipud / box=8.5 / dfl=2.0 / cos_lr` | 9.56M | 28.7 | 0.878 | 0.417 | 0.892 | 0.451 |

**关键分析与部署择优结论**：
1. **P2 头的真实收益**：`Exp 1` 在 `val` 上全指标全面涨点（`mAP@0.5 +1.6%`），且在 `test` 集的 7 个小目标类别中有 6 类 `mAP@0.5:0.95` 提升（`opencircuit +1.9%`、`shortcircuit +1.2%`、`pinhole +1.1%`、`falsecopper +0.8%`、`missinghole +0.5%`）。
2. **精度-速度 Trade-off**：引入 `P2` 使锚点数增至 4 倍（`8,400 → 34,000`），导致计算量增加 `+34% GFLOPs`、推理耗时增加 `+47%`，且挤占了大目标 `scratch` 的优化权重（`test scratch mAP@0.5:0.95` 下降 `4.9%`）。
3. **部署决策**：作为快慢协同流水线的**超高速快路径**，最终选定综合 `test mAP@0.5 = 0.910` 且算力更轻的 `Exp 0` 权重作为部署引擎（C++ 推理器通过动态解析引擎输出 Shape 同时兼容 P3–P5 与 P2–P5）。

---

## 4. RTX 2080 Ti 四维推理后端公平压测对比

测试条件：单卡 `RTX 2080 Ti (11GB, sm_75)`，统一 `batch=1, imgsz=640`，先 **Warmup 50 次**，再连续推理 **500 张 `PCB-DET/images/test` 真图**，统计包含预处理 + 推理 + 后处理 NMS 的**端到端耗时**与独立 `test` 集（980 图）`mAP`：

| 推理后端 | 引擎体积 | 端到端平均耗时 (ms) | P99 延迟 (ms) | 吞吐 (FPS) | 进程峰值显存 (`nvidia-smi`) | Test `mAP@0.5` | Test `mAP@0.5:0.95` | 相对 PyTorch 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (Python)** | 18.3 MB | 11.933 | 12.894 | 83.8 | 354 MiB | 0.910 | 0.464 | `1.00×` |
| **ONNXRuntime GPU (Python)** | 36.2 MB | 7.214 | 7.532 | 138.6 | — | 0.910 | 0.464 | `1.65×` |
| **TensorRT 8.6 FP16 (C++17)** | 21.8 MB | 3.308 | 3.426 | 302.3 | 210 MiB (`-40.7%`) | **0.909 (`-0.1%`)** | **0.465 (`+0.1%`)** | **`3.61×`** |
| **TensorRT 8.6 INT8-Mixed (C++17)** | **17.5 MB** | **3.206** | **3.345** | **312.0** | **204 MiB (`-42.4%`)** | **0.899 (`-1.1%`)** | 0.453 | **`3.72×`** |

> **C++17 分阶段耗时拆解（TRT INT8-Mixed）**：`Preprocess 1.191 ms` + `Inference (H2D + enqueueV3 + D2H) 1.923 ms` + `Postprocess NMS 0.091 ms` = **`3.206 ms`**。
> **单图精度对齐验证（C++ TRT FP16 vs Python PyTorch FP32）**：3 个检出框类别 100% 一致，最大置信度误差 **`0.0011`**，最大坐标误差 **`0.7 px`**。

---

## 5. 快速复现指南

### 5.1 导出 ONNX 与构建 TensorRT 8.6 引擎
```bash
cd trt_cpp_infer
# 1. 导出静态简化 ONNX 并跑 PyTorch vs ORT 基准
python export_and_ort_bench.py --weights best_deploy.pt --warmup 50 --iters 500

# 2. 构建 FP16 引擎
trtexec --onnx=best_deploy.onnx --saveEngine=best_fp16.engine --fp16 --memPoolSize=workspace:4096

# 3. 构建 INT8+FP16 混合精度引擎（500 图类别均衡 MinMax 校准 + 敏感层 FP16 保护）
python int8_calibrator.py \
  --onnx best_deploy.onnx \
  --engine best_int8_final.engine \
  --cache calib_minmax.cache \
  --num-calib 500 --batch-size 1 --calib-type minmax --fp16-head
```

### 5.2 编译与运行 C++17 异步推理程序
```bash
cd trt_cpp_infer
mkdir -p build && cd build
cmake .. && make -j4

# 500 帧端到端压测（50 次 Warmup）
./yolo_trt_infer ../best_fp16.engine /data/jinhao/datasets/PCB-DET/images/test 50 500

# 单图可视化推理
./yolo_trt_infer ../best_fp16.engine /path/to/test.jpg --vis result_cpp.jpg
```

---

## 6. Roadmap（下一阶段）
- [x] 项目二前半段：`PCB-DET` EDA、YOLOv11s-P2 消融实验、ONNX/ORT、TensorRT 8.6 FP16 & INT8 混合精度、C++17 异步推理与四维压测
- [ ] 项目一：`Qwen2.5-VL-3B` 在 `MMAD` 工业异常数据集上的 `SFT (LoRA + 解冻 Aligner) + On-policy DPO` 防幻觉微调
- [ ] 项目二后半段：`llmcompressor W4A16 Int4` 量化 + `vLLM` 服务化压测 + `YOLO + ByteTrack + FastAPI asyncio.Queue` 快慢协同网关与 3,600 帧产线削峰 Demo
