import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

CLASS_NAMES = [
    "falsecopper",
    "missinghole",
    "mousebite",
    "opencircuit",
    "pinhole",
    "scratch",
    "shortcircuit",
    "spur",
]
CAND_STR = ", ".join(["none"] + CLASS_NAMES)

SYS_PROMPT = (
    "You are an expert industrial visual quality inspection AI. Inspect the given product image carefully "
    'and respond ONLY with a valid JSON object matching the exact schema: '
    '{"is_anomalous": bool, "defect_category": str, "location": str, "reasoning": str}. '
    "Do not include markdown code fences or any extra text outside the JSON object."
)
USR_PROMPT = (
    "Product category: PCB circuit board ROI.\n"
    f"Valid defect_category values: [{CAND_STR}].\n"
    "Inspect this industrial PCB close-up ROI and determine whether it is normal or anomalous. "
    'If normal, set is_anomalous to false, defect_category to "none", and location to "none". '
    "If anomalous, set is_anomalous to true, choose the exact defect_category from the valid list above, "
    "specify the defect location, and provide concise visual reasoning.\n"
    "Return ONLY a valid JSON object."
)


def parse_json_response(text: str):
    raw = text.strip()
    req = {"is_anomalous", "defect_category", "location", "reasoning"}
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and req.issubset(obj.keys()):
            return True, obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and req.issubset(obj.keys()):
                return False, obj
        except Exception:
            pass
    return False, None


def box_iou_single(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


def build_independent_val_rois(val_img_dir: Path, val_lbl_dir: Path, out_dir: Path, per_class=20, normal_count=160):
    """Build strictly independent PCB ROI validation set from PCB-DET/val (NEVER train!)."""
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "pcb_val_rois.jsonl"

    rng = random.Random(2026)
    img_files = sorted([p for p in val_img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}])
    rng.shuffle(img_files)

    defect_buckets = defaultdict(list)
    normal_samples = []
    crop_size = 196

    for img_p in img_files:
        lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = []
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
            x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
            gt_boxes.append((cid, [x1, y1, x2, y2]))

        # Collect defect ROIs (up to per_class each)
        for cid, (x1, y1, x2, y2) in gt_boxes:
            cname = CLASS_NAMES[cid]
            if len(defect_buckets[cname]) >= per_class:
                continue
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            side = min(max(crop_size, int(max(x2 - x1, y2 - y1) * 3.0)), min(h, w))
            rx1 = max(0, min(int(round(cx - side / 2)), w - side))
            ry1 = max(0, min(int(round(cy - side / 2)), h - side))
            roi = img[ry1 : ry1 + side, rx1 : rx1 + side]
            if roi.shape[0] != crop_size or roi.shape[1] != crop_size:
                roi = cv2.resize(roi, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
            idx = len(defect_buckets[cname])
            fname = img_out / f"val_defect_{cname}_{idx:03d}.jpg"
            cv2.imwrite(str(fname), roi, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            defect_buckets[cname].append({"image": str(fname), "gt_anomalous": True, "gt_category": cname})

        # Collect clean normal PCB ROIs (zero overlap with any GT defect box)
        if len(normal_samples) < normal_count:
            for _ in range(15):
                rx1 = rng.randint(0, max(0, w - crop_size))
                ry1 = rng.randint(0, max(0, h - crop_size))
                cand = [rx1, ry1, rx1 + crop_size, ry1 + crop_size]
                if all(box_iou_single(cand, gb) == 0.0 for _, gb in gt_boxes):
                    roi = img[ry1 : ry1 + crop_size, rx1 : rx1 + crop_size]
                    idx = len(normal_samples)
                    fname = img_out / f"val_normal_{idx:03d}.jpg"
                    cv2.imwrite(str(fname), roi, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    normal_samples.append({"image": str(fname), "gt_anomalous": False, "gt_category": "none"})
                    break

        if len(normal_samples) >= normal_count and all(len(defect_buckets[c]) >= per_class for c in CLASS_NAMES):
            break

    all_items = list(normal_samples)
    for c in CLASS_NAMES:
        all_items.extend(defect_buckets[c])
    rng.shuffle(all_items)
    meta_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_items) + "\n", encoding="utf-8")
    print(f"Built independent PCB-DET/val ROI set: {len(all_items)} total (normal={len(normal_samples)}, defects={len(all_items)-len(normal_samples)})")
    return all_items


def eval_model_on_rois(model_path: str, label: str, items: list[dict], batch_size: int = 8):
    print(f"\n[{label}] Loading {model_path} ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_path, min_pixels=64 * 28 * 28, max_pixels=50176)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()

    strict_ok = 0
    any_ok = 0
    tp = fp = tn = fn = 0
    cls_correct = 0
    defect_total = 0
    normal_total = 0

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        texts = []
        imgs = []
        for it in batch:
            msgs = [
                {"role": "system", "content": SYS_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"file://{it['image']}"},
                        {"type": "text", "text": USR_PROMPT},
                    ],
                },
            ]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(Image.open(it["image"]).convert("RGB"))

        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, gen_ids)]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=True)

        for it, pred_text in zip(batch, decoded):
            is_strict, obj = parse_json_response(pred_text)
            if is_strict:
                strict_ok += 1
            if obj is not None:
                any_ok += 1

            pred_anom = bool(obj.get("is_anomalous", False)) if obj else False
            pred_cat = str(obj.get("defect_category", "none")).strip().lower().replace(" ", "_") if obj else "parse_error"

            if it["gt_anomalous"]:
                defect_total += 1
                if obj is not None and pred_anom:
                    tp += 1
                    if pred_cat == it["gt_category"]:
                        cls_correct += 1
                else:
                    fn += 1
            else:
                normal_total += 1
                if obj is not None and pred_anom:
                    fp += 1
                else:
                    tn += 1

    total = len(items)
    res = {
        "label": label,
        "model_path": model_path,
        "total_val_rois": total,
        "normal_rois": normal_total,
        "defect_rois": defect_total,
        "json_valid_pct": round(any_ok / max(total, 1) * 100.0, 2),
        "strict_json_pct": round(strict_ok / max(total, 1) * 100.0, 2),
        "specificity_pct": round(tn / max(tn + fp, 1) * 100.0, 2),  # 正常/误报 ROI 滤除率
        "recall_pct": round(tp / max(tp + fn, 1) * 100.0, 2),       # 真缺陷 ROI 召回率
        "cls_acc_pct": round(cls_correct / max(defect_total, 1) * 100.0, 2),  # 8 类缺陷细分类准确率
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "cls_correct": cls_correct,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [{label}] JSON={res['json_valid_pct']}% | Specificity={res['specificity_pct']}% | Recall={res['recall_pct']}% | ClsAcc={res['cls_acc_pct']}% ({res['elapsed_sec']}s)")
    del model
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-img-dir", default="/data/jinhao/datasets/PCB-DET/images/val")
    parser.add_argument("--val-lbl-dir", default="/data/jinhao/datasets/PCB-DET/labels/val")
    parser.add_argument("--roi-dir", default="/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_val_roi_eval")
    parser.add_argument("--out-json", default="/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_val_metrics.json")
    args = parser.parse_args()

    items = build_independent_val_rois(Path(args.val_img_dir), Path(args.val_lbl_dir), Path(args.roi_dir))

    models_to_eval = [
        ("微调前：Project 1 DPO (Zero-shot on PCB, FP16)", "/data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged"),
        ("微调后：Balanced PCB Adapt (FP16)", "/data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged"),
        ("微调 + W4A16 量化：llmcompressor W4A16 (保护 ViT)", "/data/jinhao/models/Qwen2.5-VL-3B-Industrial-W4A16"),
    ]

    all_res = []
    for label, path in models_to_eval:
        if not Path(path).exists():
            print(f"[SKIP] Missing model: {path}")
            continue
        try:
            all_res.append(eval_model_on_rois(path, label, items))
        except Exception as e:
            print(f"[ERROR] Failed evaluating {label}: {e}")
            all_res.append({"label": label, "model_path": path, "error": str(e)})

    Path(args.out_json).write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ INDEPENDENT PCB-DET/val ROI VLM METRICS (320 ROIs) ================")
    print("| 模型阶段 | JSON 合规率 | 正常/误报滤除率 (Specificity) | 真缺陷召回率 (Recall) | 8 类细分类准确率 (ClsAcc) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for r in all_res:
        if "error" in r:
            print(f"| {r['label']} | ERROR: {r['error'][:50]} | - | - | - |")
        else:
            print(f"| {r['label']} | {r['json_valid_pct']:.2f}% | {r['specificity_pct']:.2f}% | {r['recall_pct']:.2f}% | {r['cls_acc_pct']:.2f}% |")


if __name__ == "__main__":
    main()
