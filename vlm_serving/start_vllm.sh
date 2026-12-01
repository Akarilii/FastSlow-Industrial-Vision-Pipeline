#!/usr/bin/env bash
set -euo pipefail

# Qwen2.5-VL-3B-PCB vLLM 4-bit Serving Script (Turing RTX 2080 Ti sm_75)
# Note: compressed-tensors W4A16 requires Marlin (sm_80+); on sm_75 we use
# bitsandbytes 4-bit NF4 with FP16 compute (--dtype half) and VLLM_PLUGINS="".

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export VLLM_PLUGINS=""
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL_PATH="${MODEL_PATH:-/data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged}"
PORT="${PORT:-8001}"
GPU_UTIL="${GPU_UTIL:-0.48}"

exec /data/jinhao/envs/cv_vlm/bin/vllm serve "$MODEL_PATH" \
  --served-model-name qwen25-vl-pcb-int4 \
  --quantization bitsandbytes \
  --load-format bitsandbytes \
  --dtype half \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len 1024 \
  --max-num-seqs 8 \
  --limit-mm-per-prompt image=1 \
  --enforce-eager \
  --port "$PORT"
