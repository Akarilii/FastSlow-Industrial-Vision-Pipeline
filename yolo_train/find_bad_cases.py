from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/runs/exp0_baseline/weights/best.pt"
TEST_IMG_DIR = Path("/data/jinhao/datasets/PCB-DET/images/test")
TEST_LBL_DIR = Path("/data/jinhao/datasets/PCB-DET/labels/test")
OUT_DIR = Path("/data/jinhao/projects/project2_fast_slow_pipeline/yolo_train/bad_cases")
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
TARGET_HARD_CLASSES = {6, 7}  # shortcircuit, spur


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-6)


def load_gt(lbl_path: Path, w: int, h: int):
    boxes, classes = [], []
    if not lbl_path.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append([x1, y1, x2, y2])
        classes.append(cls_id)
    return np.array(boxes, dtype=float), np.array(classes, dtype=int)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(MODEL_PATH)
    img_files = sorted(
        [p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}]
    )

    records = []
    for img_path in img_files:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_boxes, gt_cls = load_gt(TEST_LBL_DIR / f"{img_path.stem}.txt", w, h)

        res = model.predict(img, imgsz=640, conf=0.25, iou=0.5, verbose=False)[0]
        pred_boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
        pred_cls = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) else np.zeros((0,), dtype=int)
        pred_conf = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros((0,))

        iou_mat = box_iou_matrix(gt_boxes, pred_boxes)
        missed_total = 0
        missed_hard = 0
        for i in range(len(gt_boxes)):
            hit = False
            for j in range(len(pred_boxes)):
                if pred_cls[j] == gt_cls[i] and iou_mat[i, j] >= 0.5:
                    hit = True
                    break
            if not hit:
                missed_total += 1
                if gt_cls[i] in TARGET_HARD_CLASSES:
                    missed_hard += 1

        if missed_total > 0:
            records.append(
                (missed_hard, missed_total, img_path, gt_boxes, gt_cls, pred_boxes, pred_cls, pred_conf)
            )

    records.sort(key=lambda x: (x[0], x[1]), reverse=True)
    # Deduplicate by original board stem (before _jpg.rf.) for diverse visual examples
    top6 = []
    seen_stems = set()
    for rec in records:
        stem_key = rec[2].name.split("_jpg.rf.")[0]
        if stem_key not in seen_stems:
            seen_stems.add(stem_key)
            top6.append(rec)
        if len(top6) >= 6:
            break

    # Clean old badcase_*.jpg before saving
    for old_f in OUT_DIR.glob("badcase_*.jpg"):
        old_f.unlink()

    selected_names = []
    for idx, (m_hard, m_tot, img_path, gt_b, gt_c, pr_b, pr_c, pr_cf) in enumerate(top6, 1):
        img = cv2.imread(str(img_path))
        for (x1, y1, x2, y2), c in zip(gt_b, gt_c):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"GT:{CLASS_NAMES[c]}",
                (int(x1), max(12, int(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
            )
        for (x1, y1, x2, y2), c, cf in zip(pr_b, pr_c, pr_cf):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
            cv2.putText(
                img,
                f"{CLASS_NAMES[c]} {cf:.2f}",
                (int(x1), min(img.shape[0] - 4, int(y2) + 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
            )

        out_path = OUT_DIR / f"badcase_{idx}_base_{img_path.name}"
        cv2.imwrite(str(out_path), img)
        selected_names.append(img_path.name)
        print(f"[{idx}] {img_path.name} | missed_total={m_tot} (shortcircuit/spur={m_hard}) -> {out_path.name}")

    (OUT_DIR / "selected_files.txt").write_text("\n".join(selected_names), encoding="utf-8")
    print(f"Saved 6 bad case filenames to: {OUT_DIR / 'selected_files.txt'}")


if __name__ == "__main__":
    main()
