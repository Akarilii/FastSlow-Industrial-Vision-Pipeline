import json
import random
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

PCB_IMG_DIR = Path("/data/jinhao/datasets/PCB-DET/images/train")
PCB_LBL_DIR = Path("/data/jinhao/datasets/PCB-DET/labels/train")
OUT_ROOT = Path("/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_data")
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

SYSTEM_PROMPT = (
    "You are an expert industrial visual quality inspection AI. "
    "Inspect the given product image carefully and respond ONLY with a valid JSON object "
    "matching the exact schema: "
    '{"is_anomalous": bool, "defect_category": str, "location": str, "reasoning": str}. '
    "Do not include markdown code fences or any extra text outside the JSON object."
)


def crop_roi_with_context(img: np.ndarray, cx: float, cy: float, bw: float, bh: float, crop_size: int = 196):
    h, w = img.shape[:2]
    side = max(crop_size, int(max(bw, bh) * 3.0))
    side = min(side, min(h, w))
    x1 = int(round(cx - side / 2))
    y1 = int(round(cy - side / 2))
    x1 = max(0, min(x1, w - side))
    y1 = max(0, min(y1, h - side))
    roi = img[y1 : y1 + side, x1 : x1 + side]
    if roi.shape[0] != crop_size or roi.shape[1] != crop_size:
        roi = cv2.resize(roi, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return roi


def main():
    rng = random.Random(42)
    img_out_dir = OUT_ROOT / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    img_files = sorted([p for p in PCB_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}])
    rng.shuffle(img_files)

    # Collect 75 ROIs per defect class (600 total) + 200 clean defect-free background ROIs
    per_cls_target = 75
    normal_target = 200
    cls_counts = defaultdict(int)
    normal_count = 0
    records = []

    for img_path in img_files:
        if all(cls_counts[c] >= per_cls_target for c in range(len(CLASS_NAMES))) and normal_count >= normal_target:
            break
        lbl_path = PCB_LBL_DIR / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        lines = [l.strip() for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            gt_boxes.append((cid, cx * w, cy * h, bw * w, bh * h))

        # 1. Sample defect ROI(s) for classes still needed
        for idx, (cid, cx, cy, bw, bh) in enumerate(gt_boxes):
            if cls_counts[cid] >= per_cls_target:
                continue
            roi = crop_roi_with_context(img, cx, cy, bw, bh, crop_size=196)
            cname = CLASS_NAMES[cid]
            fname = f"defect_{cname}_{cls_counts[cid]:03d}.jpg"
            save_p = img_out_dir / fname
            cv2.imwrite(str(save_p), roi)
            cls_counts[cid] += 1

            user_prompt = (
                f"<image>\n"
                f"Product category: PCB circuit board ROI.\n"
                f"Valid defect_category values: [{CAND_STR}].\n"
                f"Inspect this industrial PCB close-up ROI and determine whether it is normal or anomalous. "
                f"If normal, set is_anomalous to false, defect_category to \"none\", and location to \"none\". "
                f"If anomalous, set is_anomalous to true, choose the exact defect_category from the valid list above, "
                f"specify the defect location, and provide concise visual reasoning.\n"
                f"Return ONLY a valid JSON object."
            )
            target_json = json.dumps(
                {
                    "is_anomalous": True,
                    "defect_category": cname,
                    "location": "center",
                    "reasoning": f"Detected {cname} surface defect on PCB copper trace/pad in the zoomed ROI.",
                },
                ensure_ascii=False,
            )
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": target_json},
                    ],
                    "images": [str(save_p)],
                }
            )
            break  # 1 defect ROI per image for max board diversity

        # 2. Sample a guaranteed defect-free normal PCB patch (no GT box within 110 px)
        if normal_count < normal_target:
            for _ in range(15):
                rx = rng.randint(100, w - 100)
                ry = rng.randint(100, h - 100)
                if all(abs(rx - bx) > 110 or abs(ry - by) > 110 for _, bx, by, _, _ in gt_boxes):
                    roi = img[ry - 98 : ry + 98, rx - 98 : rx + 98]
                    fname = f"normal_pcb_{normal_count:03d}.jpg"
                    save_p = img_out_dir / fname
                    cv2.imwrite(str(save_p), roi)
                    normal_count += 1

                    user_prompt = (
                        f"<image>\n"
                        f"Product category: PCB circuit board ROI.\n"
                        f"Valid defect_category values: [{CAND_STR}].\n"
                        f"Inspect this industrial PCB close-up ROI and determine whether it is normal or anomalous. "
                        f"If normal, set is_anomalous to false, defect_category to \"none\", and location to \"none\". "
                        f"If anomalous, set is_anomalous to true, choose the exact defect_category from the valid list above, "
                        f"specify the defect location, and provide concise visual reasoning.\n"
                        f"Return ONLY a valid JSON object."
                    )
                    target_json = json.dumps(
                        {
                            "is_anomalous": False,
                            "defect_category": "none",
                            "location": "none",
                            "reasoning": "Normal PCB copper traces and solder pads appear intact with no visible defects.",
                        },
                        ensure_ascii=False,
                    )
                    records.append(
                        {
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_prompt},
                                {"role": "assistant", "content": target_json},
                            ],
                            "images": [str(save_p)],
                        }
                    )
                    break

    rng.shuffle(records)
    out_jsonl = OUT_ROOT / "pcb_roi_adapt.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Built {len(records)} PCB ROI adaptation samples -> {out_jsonl}")
    print("Defect counts:", {CLASS_NAMES[k]: v for k, v in sorted(cls_counts.items())})
    print(f"Normal PCB ROI count: {normal_count}")


if __name__ == "__main__":
    main()
