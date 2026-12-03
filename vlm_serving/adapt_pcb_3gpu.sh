#!/bin/bash
set -e

cd /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving

# 1. Rebalance pcb_roi_adapt.jsonl to 50/50 (320 defects = 40x8 + 200 normals -> 520, or resample normals to 320? Better: exact 40x8=320 defects + 200 unique normals -> 38.5% normal, zero duplicates!)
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
# Keep 35 per defect class (280 total defects) + all 200 unique normal ROIs = 480 clean balanced samples (41.7% normal)
for cat, items in sorted(by_cat.items()):
    random.shuffle(items)
    if cat == "none":
        balanced.extend(items)
    else:
        balanced.extend(items[:35])
random.shuffle(balanced)
out_p = p.parent / "pcb_roi_balanced.jsonl"
out_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in balanced) + "\n", encoding="utf-8")
print(f"Balanced dataset saved: {len(balanced)} samples (normal={len(by_cat['none'])}, defects={len(balanced)-len(by_cat['none'])})")
EOF

# 2. 3-GPU DDP 4-bit QLoRA + Unfreeze Aligner (3 epochs so VLM sharply distinguishes all 8 PCB classes + normal!)
export MAX_PIXELS=50176
export IMAGE_MAX_TOKEN_NUM=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2
export NPROC_PER_NODE=3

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
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 \
  --optim paged_adamw_8bit \
  --warmup_ratio 0.05 \
  --max_grad_norm 1.0 \
  --num_train_epochs 3 \
  --save_steps 100 \
  --save_total_limit 1 \
  --logging_steps 5 \
  --seed 42 \
  --output_dir /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt

# 3. Merge LoRA into clean FP16 model for pure FP16 vLLM serving!
CKPT=$(find /data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/output_pcb_adapt -maxdepth 2 -type d -name "checkpoint-*" | sort | tail -n 1)
echo "Merging checkpoint: $CKPT"
rm -rf /data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged
CUDA_VISIBLE_DEVICES=0 /data/jinhao/envs/cv_vlm/bin/python /data/jinhao/projects/project1_industrial_vlm/configs/merge_lora.py \
  --base_model /data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged \
  --adapter_dir "$CKPT" \
  --output_dir /data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged
echo "DONE_MERGE_FP16"
