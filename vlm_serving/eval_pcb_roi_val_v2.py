import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

CLASS_NAMES = [
    "falsecopper", "missinghole", "mousebite", "opencircuit",
    "pinhole", "scratch", "shortcircuit", "spur",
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
    "Inspect this zoomed industrial PCB close-up ROI and determine whether it is normal or anomalous. "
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


def eval_model(model_path: str, label: str, items: list[dict], batch_size: int = 8):
    print(f"\n[{label}] Loading {model_path} (FP16, 280x280 tight-zoom, 100 visual tokens) ...")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_path, min_pixels=64 * 28 * 28, max_pixels=156800)
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    model.eval()

    strict_ok = any_ok = tp = fp = tn = fn = cls_correct = defect_total = normal_total = 0
    per_cls_total = defaultdict(int)
    per_cls_ok = defaultdict(int)

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        texts, imgs = [], []
        for it in batch:
            msgs = [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": [{"type": "image", "image": f"file://{it['image']}"}, {"type": "text", "text": USR_PROMPT}]},
            ]
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            imgs.append(Image.open(it["image"]).convert("RGB"))

        inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        decoded = processor.batch_decode([o[len(i) :] for i, o in zip(inputs.input_ids, gen_ids)], skip_special_tokens=True)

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
                per_cls_total[it["gt_category"]] += 1
                if obj is not None and pred_anom:
                    tp += 1
                    if pred_cat == it["gt_category"]:
                        cls_correct += 1
                        per_cls_ok[it["gt_category"]] += 1
                else:
                    fn += 1
            else:
                normal_total += 1
                if obj is not None and pred_anom:
                    fp += 1
                else:
                    tn += 1

    total = len(items)
    per_cls_acc = {c: round(per_cls_ok[c] / max(per_cls_total[c], 1) * 100.0, 1) for c in CLASS_NAMES}
    res = {
        "label": label,
        "model_path": model_path,
        "total_val_rois": total,
        "normal_rois": normal_total,
        "defect_rois": defect_total,
        "json_valid_pct": round(any_ok / max(total, 1) * 100.0, 2),
        "strict_json_pct": round(strict_ok / max(total, 1) * 100.0, 2),
        "specificity_pct": round(tn / max(tn + fp, 1) * 100.0, 2),
        "recall_pct": round(tp / max(tp + fn, 1) * 100.0, 2),
        "cls_acc_pct": round(cls_correct / max(defect_total, 1) * 100.0, 2),
        "per_class_acc_pct": per_cls_acc,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "cls_correct": cls_correct,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [{label}] JSON={res['json_valid_pct']}% | Specificity={res['specificity_pct']}% | Recall={res['recall_pct']}% | ClsAcc={res['cls_acc_pct']}% ({res['elapsed_sec']}s)")
    print(f"    Per-class ClsAcc (%): {per_cls_acc}")
    del model
    torch.cuda.empty_cache()
    return res


def main():
    meta_path = Path("/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_v2_val/pcb_val_tight_320.jsonl")
    out_json = Path("/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_val_v2_metrics.json")
    items = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    models = [
        ("微调前：Project 1 DPO (Zero-shot on PCB, 280px Tight-Zoom FP16)", "/data/jinhao/models/Qwen2.5-VL-3B-Industrial-Merged"),
        ("升级后 V2：Tight-Zoom 280px + 2,400 ROI + 解冻 Aligner (FP16)", "/data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged"),
    ]
    results = [eval_model(p, lbl, items) for lbl, p in models]
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ INDEPENDENT PCB-DET/val 320-ROI V2 UPGRADE RESULTS ================")
    print("| 模型方案 | JSON 合规率 | 正常/误报滤除率 (Specificity) | 真缺陷召回率 (Recall) | 8 类细分类准确率 (ClsAcc) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    print("| V1 基线：196px 裸裁切 + 64 tok + 480 ROI (FP16) | 100.00% | 51.25% | 38.75% | 7.50% |")
    for r in results:
        print(f"| **{r['label']}** | **{r['json_valid_pct']:.2f}%** | **{r['specificity_pct']:.2f}%** | **{r['recall_pct']:.2f}%** | **{r['cls_acc_pct']:.2f}%** |")


if __name__ == "__main__":
    main()
