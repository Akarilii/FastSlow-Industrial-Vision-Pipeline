#!/bin/bash
set -e

cd /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving

# 1. Build 2,400 tight-zoom 280x280 train ROIs + 320 strictly independent val ROIs
rm -rf pcb_roi_v2_train pcb_roi_v2_val output_pcb_adapt_v2
/data/jinhao/envs/cv_vlm/bin/python build_pcb_tight_rois_v2.py

# 2. 3-GPU DDP 4-bit QLoRA (rank=32, Unfreeze Aligner, 100 visual tokens @ 280x280, 2 epochs)
export MAX_PIXELS=156800
export IMAGE_MAX_TOKEN_NUM=128
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2
export NPROC_PER_NODE=3

/data/jinhao/envs/cv_vlm/bin/swift sft \
  --model /data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged \
  --model_type qwen2_5_vl \
  --template qwen2_5_vl \
  --tuner_type lora \
  --lora_rank 32 \
  --lora_alpha 64 \
  --target_modules all-linear \
  --quant_method bnb \
  --quant_bits 4 \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_compute_dtype float16 \
  --dataset /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_v2_train/pcb_train_tight_2400.jsonl \
  --split_dataset_ratio 0.0 \
  --torch_dtype float16 \
  --fp16 true \
  --bf16 false \
  --attn_impl sdpa \
  --freeze_vit true \
  --freeze_aligner false \
  --gradient_checkpointing true \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1.5e-4 \
  --optim paged_adamw_8bit \
  --warmup_ratio 0.06 \
  --max_grad_norm 1.0 \
  --num_train_epochs 2 \
  --save_steps 300 \
  --save_total_limit 1 \
  --logging_steps 10 \
  --seed 42 \
  --output_dir /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt_v2

# 3. Merge LoRA into FP16 model
CKPT=$(find /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt_v2 -maxdepth 2 -type d -name "checkpoint-*" | sort | tail -n 1)
echo "Merging V2 checkpoint: $CKPT"
rm -rf /data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged
CUDA_VISIBLE_DEVICES=0 /data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project1_industrial_vlm/configs/merge_lora.py \
  --base-model /data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged \
  --adapter "$CKPT" \
  --output-dir /data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged

# 4. Update W4A16 quantized checkpoint too (3.17 GB, protecting ViT & lm_head)
rm -rf /data/jinhao/models/Qwen2.5-VL-3B-Industrial-W4A16
CUDA_VISIBLE_DEVICES=0 /data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/quantize_int4.py

# 5. Regenerate 3,600f conveyor video
/data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project2_fast_slow_pipeline/pipeline_gateway/generate_line_video.py
echo "V2_TRAIN_AND_MERGE_DONE"
