#!/usr/bin/env bash
set -euo pipefail

# Qwen2.5-VL-3B-PCB vLLM Pure FP16 Serving Script (RTX 2080 Ti 11GB, sm_75)
# Keeps ViT, PatchMerger (Aligner), and LLM 100% lossless in FP16 to prevent
# the 4-bit ViT quantization collapse observed with bitsandbytes on sm_75.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export VLLM_PLUGINS=""
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL_PATH="${MODEL_PATH:-/data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged}"
PORT="${PORT:-8001}"
GPU_UTIL="${GPU_UTIL:-0.88}"

exec /data/jinhao/envs/cv_vlm/bin/vllm serve "$MODEL_PATH" \
  --served-model-name qwen25-vl-pcb-fp16 \
  --dtype half \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len 1024 \
  --max-num-seqs 8 \
  --limit-mm-per-prompt image=1 \
  --enforce-eager \
  --port "$PORT"
