## 项目二 · Step 1：PCB-DET 数据集 EDA（2026-11-30）
- 划分与清洗：共 9,666 张 640×640 图像（train 7,693 / val 993 / test 980），缺失/空标签均为 0，8 类缺陷数量均衡（3,817~6,459）。
- 核心发现：640×640 尺度下 <32×32 小目标占 88.5%，<16×16 极小目标占 49.1%；除 scratch(3.9%) 外其余 7 类小目标占比 94%~100%。
- 工程排障：修复了 data.yaml 缺少绝对路径 `path: /data/jinhao/datasets/PCB-DET` 的问题。

## 项目二 · 任务 1：Baseline (YOLOv11s) 独立 Test 集评测（2026-11-30）
- 模型规模：9.42M Params | 21.4 GFLOPs | 100 layers (fused)
- Test 集总指标 (980 figs, 5,082 boxes)：P=0.926 | R=0.880 | mAP@0.5=0.910 | mAP@0.5:0.95=0.464
- 典型短板：大目标 scratch mAP50-95=0.716，而极小目标 shortcircuit 仅 0.341 (R=0.798)、pinhole 仅 0.381、opencircuit R=0.790。
- 已抽取 6 张不同电路板的典型漏检难例图存至 yolo_train/bad_cases/，供后续改进模型对比。

## 项目二 · 任务 2 & 3：PCB-DET 涨点消融实验与部署模型择优（2026-11-30）
| 实验 | 模型架构与策略 | Params | GFLOPs | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 0 | YOLOv11s Baseline (P3-P5) | 9.42M | 21.4 | 0.882 | 0.430 | 0.910 | 0.464 |
| Exp 1 | + P2 (160×160) 小目标检测头 | 9.56M | 28.7 | 0.898 (+1.6%) | 0.439 (+0.9%) | 0.907 | 0.464 |
| Exp 2 | + P2 + 激进增强/加权 (flipud/box=8.5/dfl=2.0/cos_lr) | 9.56M | 28.7 | 0.878 | 0.417 | 0.892 | 0.451 |

- 核心消融结论（面试高分 Trade-off 分析）：
  1. 引入 P2 头后，Val 全指标全面涨点（mAP50 +1.6%、mAP50-95 +0.9%），且 Test 集 7 个小目标类别中有 6 类 mAP50-95 上涨（opencircuit +1.9%、shortcircuit +1.2%、pinhole +1.1%）；
  2. 但 P2 头使锚点数从 8,400 增至 34,000（GFLOPs +34%、推理耗时 +47%），同时分散了大目标 scratch 的优化权重（Test scratch mAP50-95 降 4.9%）；
  3. Exp 2 反向消融证明在随机初始化的 P2 头上盲目加权 box/dfl 与上下翻转会损害收敛；
  4. **部署择优决策**：兼顾快路径高吞吐低延迟与 Test 集综合 mAP@0.5 (0.910)，选定 Exp 0 权重作为最终高速部署模型 est_deploy.pt，同时 C++ TensorRT 引擎已做成自适应输出维度，兼容 P3-P5 与 P2-P5 两种架构。

## 项目二 · 任务 4–8：ONNX / TensorRT 8.6 (FP16 & INT8) + C++17 四维压测收口（2026-11-30）
- ONNX 导出与数值对齐：静态简化 opset=12 (36.2 MB)，输入 [1,3,640,640]、输出 [1,12,8400]，PyTorch vs ORT 平均绝对误差 1.23e-05。
- INT8 量化排障案例（面试王牌）：
  1. 首次纯 INT8 (batch=8, IInt8EntropyCalibrator2) 在 test 集掉点 10.4% (0.910 -> 0.806)，其中 missinghole 暴跌至 0.586、pinhole 跌至 0.717；
  2. 排查根因：① 静态 batch=1 ONNX 传入 batch_size=8 校准器导致有效样本失配；② YOLOv11 的 Stem (/model.0)、C2PSA 注意力 (/model.10) 与 Detect 头 (/model.23) 对 8-bit 截断极度敏感；
  3. 修复方案：改用 batch_size=1 + 500 图类别均衡 IInt8MinMaxCalibrator + OBEY_PRECISION_CONSTRAINTS 保护 92 个敏感层回退 FP16，mAP@0.5 暴涨回 0.899 (+9.3%)，missinghole 恢复至 0.943、pinhole 恢复至 0.913。
- 四维推理后端公平压测（RTX 2080 Ti, batch=1, imgsz=640, Warmup 50 + 500 张 test 真图）：
  - PyTorch FP32 (Python): 11.933 ms (P99 12.894 ms) | 83.8 FPS | 354 MiB | mAP50 0.910 | 1.00x
  - ONNXRuntime GPU (Python): 7.214 ms (P99 7.532 ms) | 138.6 FPS | mAP50 0.910 | 1.65x
  - TensorRT 8.6 FP16 (C++17, Pinned Memory + enqueueV3): 3.308 ms (P99 3.426 ms) | 302.3 FPS | 210 MiB (-40.7%) | mAP50 0.909 (-0.1%) | 3.61x
  - TensorRT 8.6 INT8-Mixed (C++17): 3.206 ms (P99 3.345 ms) | 312.0 FPS | 204 MiB (-42.4%) | mAP50 0.899 (-1.1%) | 3.72x
- C++ vs PyTorch 单图精度对齐：3 个检出框类别 100% 一致，最大置信度误差 0.0011，最大坐标误差 0.7 px。
- 磁盘空间检查：项目目录总计 295 MB，/data/jinhao 共 36 GB，/ 根分区零新增占用。

## 项目一 · Step 1–3：MMAD 防泄露切分与 Exp 0 Zero-shot Baseline（2026-12-01）
- 数据集（DS-MVTec + MVTec-LOCO，共 3,235 张图，20 类工业产品）：按唯一图像 ID 分层切分，train 2,365 (good 31.5%) / val 321 (good 31.2%) / test 549 (good 31.3%)，集合交集断言严格为 ∅。
- Exp 0（Qwen2.5-VL-3B-Instruct Zero-shot，549 test 样本）：
  - Strict JSON 合法率：99.82%
  - 异常检出 F1：67.38%（P=79.21%, R=58.62%）
  - 缺陷细分类准确率：23.61%（工业领域 Domain Gap 极明显）
  - 正常良品幻觉误报率（False Alarm Rate）：33.72%（172 张良品中误报 58 张！）

## 项目一 · Step 4：Exp 1 (LLM-only LoRA, 3x2080Ti DDP 4-bit QLoRA)（2026-12-01）
- 训练排障：Qwen2.5-VL (bf16预训练) 在 2080 Ti FP16 + DeepSpeed DynamicLossScaler 下于确定性高对比样本触发 loss_scale 归零强退；切换为 3 卡 PyTorch DDP + 4-bit NF4 QLoRA + 原生 GradScaler 后 2 Epoch (198 steps, 31m51s) 零报错收敛（train_loss 1.99 -> 0.39, token_acc 90.1%）。
- Test 集四维指标 (549 样本)：
  - Strict JSON 合法率：99.82%
  - 异常检出 F1：83.16% (+15.78% vs Exp 0) | P=73.19% | R=96.29% (+37.67%)
  - 缺陷细分类准确率：49.07% (+25.46% vs Exp 0)
  - 正常良品幻觉误报率：77.33%（SFT 在 68.5% 异常占比数据上出现严重 宁错杀不放过偏置，亟需解冻 Aligner + On-policy DPO 纠正！）

## 项目一 · Step 5：Exp 2 (LLM LoRA + 解冻 Aligner 多模态对齐层)（2026-12-01）
- 同等 3 卡 DDP 4-bit NF4 QLoRA 超参（仅改为 --freeze_aligner false，可训练参数 29.93M -> 30.21M），2 Epoch 零报错收敛。
- Test 集四维指标 (549 样本)：
  - Strict JSON 合法率：99.82%
  - 异常检出 F1：83.02% | P=73.91% (+0.72% vs Exp 1) | R=94.69%
  - 缺陷细分类准确率：49.87% (+0.80% vs Exp 1，+26.26% vs Zero-shot)
  - 正常良品幻觉误报率：73.26% (-4.07% vs Exp 1，但 SFT 残余幻觉依然严重，进入 Step 6 On-policy DPO 专项压降！)

## 项目一 · Step 6–8：On-policy DPO 防幻觉对齐、权重合并与收口（2026-12-01）
- DPO 排障案例（面试王牌）：
  1. 显存防爆：DPO 双路 chosen+rejected 拼接前向在 11GB 2080 Ti 上差 55 MiB OOM；改用 IMAGE_MAX_TOKEN_NUM=196 + paged_adamw_8bit + expandable_segments:True 稳定跑通；
  2. 模式坍缩修复：首轮基于未微调基座作 ref_model 且正常对占比过高导致全判正常；改为合并 Exp 2 作精确 SFT ref_model + 350/350/300 均衡偏好对 + rpo_alpha=0.5 NLL 锚定，彻底消除坍缩！
- Exp 3a (SFT+DPO, lr=1e-5, beta=0.1, rpo=0.5, 42 steps)：
  - Strict JSON 99.82% | Precision 90.39% (+16.48% vs Exp 2) | Recall 54.91% | F1 68.32% | 正常良品幻觉误报率 12.79% (-60.47% vs Exp 2，相对降幅 82.5%！) | 总错题 286（全场最低）
- Exp 3b (SFT+DPO Pareto, lr=4e-6, beta=0.2, rpo=1.0, 42 steps)：
  - Strict JSON 99.82% | Precision 74.17% | Recall 94.43% | F1 83.08% | 缺陷细分类 49.60% | 良品幻觉率 72.09%
- 最终模型：已合并导出 /data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged (7.1 GB)，并清理临时 SFT-Base 回收 7.1 GB 空间。

---

## Block 3: Project 2 Part 2 — VLM Domain Adaptation, Quantization, vLLM Serving & Fast-Slow Gateway (2026-12-01)

### 1. 800-ROI PCB Incremental Domain Adaptation (Plan B)
- Built 800-ROI dataset (`75×8` defect ROIs + `200` normal PCB ROIs from `PCB-DET/train`), fine-tuned `Qwen2.5-VL-3B-Industrial-Merged` with 1-epoch 4-bit QLoRA (`loss: 2.08 -> 0.046`, `token_acc: 98.17%`, `4.28 GB` VRAM, ~12 min).
- Quantized via `llmcompressor 0.4.1` (`QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["re:.*visual.*", "lm_head"])`) -> `/data/jinhao/models/Qwen2.5-VL-3B-Industrial-W4A16` (**`3.17 GB`**, down from `7.10 GB`).

### 2. vLLM 0.7.3 Serving & Concurrency Benchmark (RTX 2080 Ti `sm_75`)
- **Finding 1**: `compressed-tensors` `W4A16` requires Marlin INT4 (`Min capability: 80 > 75`). On `sm_75`, served with `--quantization bitsandbytes --load-format bitsandbytes --dtype half` + `VLLM_PLUGINS=""` (`4.81 GB` VRAM including KV cache).
- **HF Transformers 4-bit NF4 (`c=1`)**: `Avg TTFT = 180.4 ms`, `TPS = 11.7 tok/s`, `Peak VRAM = 3.50 GB`.
- **vLLM 0.7.3 (`4-bit BnB + FP16`)**:
  - `c=1`: `Avg TTFT = 391.9 ms`, `P95 TTFT = 405.2 ms`, `Total TPS = 11.7 tok/s`, `16-req Wall = 66.86s`
  - `c=4`: `Avg TTFT = 789.0 ms`, `P95 TTFT = 1067.9 ms`, `Total TPS = 39.9 tok/s` (**`3.41×`**), `16-req Wall = 19.60s`
  - `c=8`: `Avg TTFT = 1668.7 ms`, `P95 TTFT = 1792.6 ms`, `Total TPS = 44.1 tok/s` (**`3.77×`**), `16-req Wall = 17.74s`

### 3. 3,600-Frame Fast-Slow End-to-End Benchmark & FastAPI Gateway
- Simulated 3,600-frame 30 FPS PCB conveyor video (80 boards), GPU 0 (`YOLOv11s + ByteTrack`) async-routed to GPU 2 (`vLLM`):
  - Main-thread FPS: **`45.8 FPS`** (vs `0.17 FPS` All-VLM = **`269×`**)
  - VLM calls sent/completed: **`116 / 3,600`** (**`96.78%` peak shaving**), ByteTrack dedup skipped: **`6,542`**
  - Split-screen demo GIF saved: `assets/demo.gif` (`80` frames, **`8.74 MB`** `< 10 MB`).
- **Finding 2 (ViT Quantization Collapse on `sm_75`)**: Live output inspection showed `vLLM --quantization bitsandbytes` also quantized `Qwen2_5_VisionTransformer` layers to 4-bit NF4, causing visual embedding collapse (`vlm_filtered_fp = 0`). Confirmed experimentally why `llmcompressor W4A16` with `ignore=["re:.*visual.*", "lm_head"]` (on `sm_80+`) is essential to keep ViT in FP16.
- Smoke-tested FastAPI gateway (`GET /stats`, `GET /latest_diagnoses`, `POST /inspect_frame` -> all `200 OK`), freed GPU 2, reclaimed 7.1 GB temporary merged model and 42 MB video (`/` unchanged at `94%`, `/data` at `79%`).
