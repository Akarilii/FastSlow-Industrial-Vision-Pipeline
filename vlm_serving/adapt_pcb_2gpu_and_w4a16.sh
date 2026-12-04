#!/bin/bash
set -e

cd /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving

# 1. Build fresh train PCB ROIs and rebalance to 480 clean balanced samples (200 normal + 35x8=280 defects)
/data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/build_pcb_roi_adapt.py
/data/jinhao/envs/cv_vlm/bin/python - << 'EOF'
import json, random
from pathlib import Path
from collections import defaultdict

p = Path("/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_data/pcb_roi_adapt.jsonl")
lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
by_cat = defaultdict(list)
for obj in lines:
    ans = json.loads(obj["messages"][-1]["content"])
    by_cat[ans["defect_category"]].append(obj)

random.seed(42)
balanced = []
for cat, items in sorted(by_cat.items()):
    random.shuffle(items)
    balanced.extend(items if cat == "none" else items[:35])
random.shuffle(balanced)
out_p = p.parent / "pcb_roi_balanced.jsonl"
out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in balanced) + "\n", encoding="utf-8")
print(f"Balanced train set: {len(balanced)} (normal={len(by_cat['none'])}, defects={len(balanced)-len(by_cat['none'])})")
EOF

# 2. 2-GPU DDP (GPU 1 & 2, leaving GPU 0 for Project 1 logprobs!)
export MAX_PIXELS=50176
export IMAGE_MAX_TOKEN_NUM=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=1,2
export NPROC_PER_NODE=2

rm -rf /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt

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
  --dataset /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_data/pcb_roi_balanced.jsonl \
  --split_dataset_ratio 0.0 \
  --torch_dtype float16 \
  --fp16 true \
  --bf16 false \
  --attn_impl sdpa \
  --freeze_vit true \
  --freeze_aligner false \
  --gradient_checkpointing true \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 6 \
  --learning_rate 1e-4 \
  --optim paged_adamw_8bit \
  --warmup_ratio 0.05 \
  --max_grad_norm 1.0 \
  --num_train_epochs 3 \
  --save_steps 100 \
  --save_total_limit 1 \
  --logging_steps 10 \
  --seed 42 \
  --output_dir /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt

# 3. Merge into standalone FP16 model
CKPT=$(find /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt -maxdepth 2 -type d -name "checkpoint-*" | sort | tail -n 1)
echo "Merging checkpoint: $CKPT"
rm -rf /data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged
CUDA_VISIBLE_DEVICES=1 /data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project1_industrial_vlm/configs/merge_lora.py \
  --base-model /data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged \
  --adapter "$CKPT" \
  --output-dir /data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged

# 4. Quantize balanced PCB model to W4A16 (protecting ViT & lm_head)
rm -rf /data/jinhao/models/Qwen2.5-VL-3B-Industrial-W4A16
CUDA_VISIBLE_DEVICES=1 /data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/quantize_int4.py

# 5. Regenerate 3,600-frame conveyor video
/data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project2_fast_slow_pipeline/pipeline_gateway/generate_line_video.py
echo "ALL_PREP_DONE"
