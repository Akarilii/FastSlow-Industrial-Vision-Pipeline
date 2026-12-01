#!/bin/bash
set -e
export MAX_PIXELS=50176
export IMAGE_MAX_TOKEN_NUM=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=2

/data/jinhao/envs/cv_vlm/bin/swift sft \
  --model /data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged \
  --model_type qwen2_5_vl \
  --template qwen2_5_vl \
  --tuner_type lora \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --quant_method bnb \
  --quant_bits 4 \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_compute_dtype float16 \
  --dataset /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_data/pcb_roi_adapt.jsonl \
  --split_dataset_ratio 0.0 \
  --torch_dtype float16 \
  --fp16 true \
  --bf16 false \
  --attn_impl sdpa \
  --freeze_vit true \
  --freeze_aligner false \
  --gradient_checkpointing true \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 8e-5 \
  --optim paged_adamw_8bit \
  --warmup_ratio 0.05 \
  --max_grad_norm 1.0 \
  --num_train_epochs 1 \
  --save_steps 100 \
  --save_total_limit 1 \
  --logging_steps 10 \
  --seed 42 \
  --output_dir /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt
