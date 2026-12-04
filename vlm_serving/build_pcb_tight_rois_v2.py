import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2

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
    "<image>\nProduct category: PCB circuit board ROI.\n"
    f"Valid defect_category values: [{CAND_STR}].\n"
    "Inspect this zoomed industrial PCB close-up ROI and determine whether it is normal or anomalous. "
    'If normal, set is_anomalous to false, defect_category to "none", and location to "none". '
    "If anomalous, set is_anomalous to true, choose the exact defect_category from the valid list above, "
    "specify the defect location, and provide concise visual reasoning.\n"
    "Return ONLY a valid JSON object."
)


def box_iou_single(b1, b2):
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


def crop_tight_roi(img, box_xyxy, out_size: int = 280):
    """Tight optical-style zoom around candidate box -> 280x280 cubic upscale (100 visual tokens)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    # Tight context: min 72px (3.9x zoom on <16px defects!), 1.8x around larger defects like scratch
    side = max(72, int(round(max(bw, bh) * 1.8)))
    side = min(side, min(h, w))
    rx1 = max(0, min(int(round(cx - side / 2.0)), w - side))
    ry1 = max(0, min(int(round(cy - side / 2.0)), h - side))
    roi = img[ry1 : ry1 + side, rx1 : rx1 + side]
    interp = cv2.INTER_CUBIC if side < out_size else cv2.INTER_AREA
    roi = cv2.resize(roi, (out_size, out_size), interpolation=interp)
    return roi, side


def build_split(img_dir: Path, lbl_dir: Path, out_dir: Path, per_class: int, normal_count: int, seed: int, is_swift_train: bool):
    img_out = out_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    img_files = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}])
    rng.shuffle(img_files)

    defect_buckets = defaultdict(list)
    defect_sides = []
    normal_samples = []
    out_size = 280

    # Pass 1: collect defect tight-zoom ROIs and record their crop side distribution
    for img_p in img_files:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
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

        for cid, box in gt_boxes:
            cname = CLASS_NAMES[cid]
            if len(defect_buckets[cname]) >= per_class:
                continue
            roi, side = crop_tight_roi(img, box, out_size=out_size)
            defect_sides.append(side)
            idx = len(defect_buckets[cname])
            fname = img_out / f"defect_{cname}_{idx:04d}.jpg"
            cv2.imwrite(str(fname), roi, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if is_swift_train:
                ans = json.dumps(
                    {
                        "is_anomalous": True,
                        "defect_category": cname,
                        "location": "center",
                        "reasoning": f"Detected {cname} PCB defect in the zoomed inspection ROI.",
                    },
                    ensure_ascii=False,
                )
                defect_buckets[cname].append(
                    {
                        "messages": [
                            {"role": "system", "content": SYS_PROMPT},
                            {"role": "user", "content": USR_PROMPT},
                            {"role": "assistant", "content": ans},
                        ],
                        "images": [str(fname)],
                    }
                )
            else:
                defect_buckets[cname].append({"image": str(fname), "gt_anomalous": True, "gt_category": cname})

        if all(len(defect_buckets[c]) >= per_class for c in CLASS_NAMES):
            break

    # Pass 2: collect scale-matched clean normal PCB ROIs (zero overlap with any GT box, matched side distribution!)
    rng.shuffle(img_files)
    for img_p in img_files:
        if len(normal_samples) >= normal_count:
            break
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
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
            cx, cy, bw, bh = map(float, parts[1:5])
            gt_boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])

        for _ in range(25):
            side = rng.choice(defect_sides) if defect_sides else 72
            side = min(side, min(h, w))
            rx1 = rng.randint(0, max(0, w - side))
            ry1 = rng.randint(0, max(0, h - side))
            cand = [rx1, ry1, rx1 + side, ry1 + side]
            if all(box_iou_single(cand, gb) == 0.0 for gb in gt_boxes):
                roi = img[ry1 : ry1 + side, rx1 : rx1 + side]
                interp = cv2.INTER_CUBIC if side < out_size else cv2.INTER_AREA
                roi = cv2.resize(roi, (out_size, out_size), interpolation=interp)
                idx = len(normal_samples)
                fname = img_out / f"normal_pcb_{idx:04d}.jpg"
                cv2.imwrite(str(fname), roi, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if is_swift_train:
                    ans = json.dumps(
                        {
                            "is_anomalous": False,
                            "defect_category": "none",
                            "location": "none",
                            "reasoning": "Normal PCB copper traces and solder pads appear intact with no visible defects.",
                        },
                        ensure_ascii=False,
                    )
                    normal_samples.append(
                        {
                            "messages": [
                                {"role": "system", "content": SYS_PROMPT},
                                {"role": "user", "content": USR_PROMPT},
                                {"role": "assistant", "content": ans},
                            ],
                            "images": [str(fname)],
                        }
                    )
                else:
                    normal_samples.append({"image": str(fname), "gt_anomalous": False, "gt_category": "none"})
                break

    all_items = list(normal_samples)
    for c in CLASS_NAMES:
        all_items.extend(defect_buckets[c])
    rng.shuffle(all_items)
    jsonl_name = "pcb_train_tight_2400.jsonl" if is_swift_train else "pcb_val_tight_320.jsonl"
    out_jsonl = out_dir / jsonl_name
    out_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_items) + "\n", encoding="utf-8")
    counts = {c: len(defect_buckets[c]) for c in CLASS_NAMES}
    print(f"[{'TRAIN' if is_swift_train else 'VAL'}] Saved {len(all_items)} tight-zoom 280x280 ROIs -> {out_jsonl}")
    print(f"  Normal={len(normal_samples)} | Defects={counts}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-out", default="/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_v2_train")
    parser.add_argument("--val-out", default="/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_v2_val")
    args = parser.parse_args()

    build_split(
        Path("/data/jinhao/datasets/PCB-DET/images/train"),
        Path("/data/jinhao/datasets/PCB-DET/labels/train"),
        Path(args.train_out),
        per_class=200,
        normal_count=800,
        seed=42,
        is_swift_train=True,
    )
    build_split(
        Path("/data/jinhao/datasets/PCB-DET/images/val"),
        Path("/data/jinhao/datasets/PCB-DET/labels/val"),
        Path(args.val_out),
        per_class=20,
        normal_count=160,
        seed=2026,
        is_swift_train=False,
    )


if __name__ == "__main__":
    main()
