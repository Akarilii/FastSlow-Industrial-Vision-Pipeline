import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

TEST_IMG_DIR = Path("/data/jinhao/datasets/PCB-DET/images/test")
TEST_LBL_DIR = Path("/data/jinhao/datasets/PCB-DET/labels/test")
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


def load_gt(lbl_path: Path, w: int, h: int):
    boxes, classes = [], []
    if not lbl_path.exists():
        return boxes, classes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        classes.append(cls_id)
    return boxes, classes


def draw_panel(img, gt_boxes, gt_cls, pred_boxes, pred_cls, pred_conf, title):
    canvas = img.copy()
    for (x1, y1, x2, y2), c in zip(gt_boxes, gt_cls):
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    for (x1, y1, x2, y2), c, cf in zip(pred_boxes, pred_cls, pred_conf):
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
        cv2.putText(
            canvas,
            f"{CLASS_NAMES[c]} {cf:.2f}",
            (int(x1), max(14, int(y1) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
        )
    # Header bar
    header = np.zeros((34, canvas.shape[1], 3), dtype=np.uint8)
    cv2.putText(header, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-weights", required=True)
    parser.add_argument("--best-weights", required=True)
    parser.add_argument("--selected-txt", default="/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/bad_cases/selected_files.txt")
    parser.add_argument("--out-dir", default="/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/bad_cases")
    args = parser.parse_args()

    base_model = YOLO(args.base_weights)
    best_model = YOLO(args.best_weights)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names = [n.strip() for n in Path(args.selected_txt).read_text(encoding="utf-8").splitlines() if n.strip()]
    for idx, fname in enumerate(names, 1):
        img_path = TEST_IMG_DIR / fname
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_b, gt_c = load_gt(TEST_LBL_DIR / f"{img_path.stem}.txt", w, h)

        r0 = base_model.predict(img, imgsz=640, conf=0.25, iou=0.5, verbose=False)[0]
        r1 = best_model.predict(img, imgsz=640, conf=0.25, iou=0.5, verbose=False)[0]

        p0_b = r0.boxes.xyxy.cpu().numpy() if len(r0.boxes) else []
        p0_c = r0.boxes.cls.cpu().numpy().astype(int) if len(r0.boxes) else []
        p0_cf = r0.boxes.conf.cpu().numpy() if len(r0.boxes) else []

        p1_b = r1.boxes.xyxy.cpu().numpy() if len(r1.boxes) else []
        p1_c = r1.boxes.cls.cpu().numpy().astype(int) if len(r1.boxes) else []
        p1_cf = r1.boxes.conf.cpu().numpy() if len(r1.boxes) else []

        left = draw_panel(img, gt_b, gt_c, p0_b, p0_c, p0_cf, f"Baseline YOLOv11s (GT=Green, Pred=Red | det={len(p0_b)})")
        right = draw_panel(img, gt_b, gt_c, p1_b, p1_c, p1_cf, f"Improved YOLOv11s-P2 (GT=Green, Pred=Red | det={len(p1_b)})")
        sep = np.full((left.shape[0], 6, 3), 255, dtype=np.uint8)
        combined = np.hstack([left, sep, right])
        out_path = out_dir / f"compare_{idx}_{fname}"
        cv2.imwrite(str(out_path), combined)
        print(f"[{idx}] Saved side-by-side comparison: {out_path.name} (base det={len(p0_b)} -> improved det={len(p1_b)})")


if __name__ == "__main__":
    main()
