import json
import random
from pathlib import Path
import cv2
import numpy as np

TEST_IMG_DIR = Path("/data/jinhao/datasets/PCB-DET/images/test")
TEST_LBL_DIR = Path("/data/jinhao/datasets/PCB-DET/labels/test")
OUT_DIR = Path("/data/jinhao/projects/project2_fast_slow_pipeline/pipeline_gateway/sim_data")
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


def load_gt_boxes(lbl_path: Path, w: int, h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append([cid, x1, y1, x2, y2])
    return boxes


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    img_files = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}])
    rng.shuffle(img_files)

    # 3,600 frames @ 30 FPS = 120 seconds (2 minutes)
    # 80 distinct PCB boards slide across the 640x640 camera viewport (each stays 45 frames = 1.5s)
    # Mix: 60 defective boards (some with subtle low-contrast blur) + 20 clean synthetic normal boards
    fps = 30
    total_frames = 3600
    frames_per_board = 45
    num_boards = total_frames // frames_per_board  # 80 boards

    boards = []
    idx = 0
    for b_i in range(num_boards):
        img_p = img_files[idx % len(img_files)]
        idx += 1
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        gts = load_gt_boxes(TEST_LBL_DIR / f"{img_p.stem}.txt", w, h)

        is_normal_board = (b_i % 4 == 0)  # 25% normal good boards (20 boards)
        if is_normal_board:
            # Synthesize a clean normal PCB board by inpainting out the small defects smoothly
            clean = img.copy()
            mask = np.zeros((h, w), dtype=np.uint8)
            for _, x1, y1, x2, y2 in gts:
                cv2.rectangle(mask, (max(0, int(x1) - 4), max(0, int(y1) - 4)),
                              (min(w - 1, int(x2) + 4), min(h - 1, int(y2) + 4)), 255, -1)
            clean = cv2.inpaint(clean, mask, 5, cv2.INPAINT_TELEA)
            boards.append({"img": clean, "gts": [], "name": f"normal_{img_p.stem}", "is_anomalous": False})
        else:
            # Every 3rd defective board gets mild motion/contrast reduction to create realistic ambiguous [0.25, 0.65] cases
            if b_i % 3 == 1:
                board_img = cv2.convertScaleAbs(img, alpha=0.88, beta=8)
            else:
                board_img = img
            boards.append({"img": board_img, "gts": gts, "name": img_p.stem, "is_anomalous": len(gts) > 0})

    video_path = OUT_DIR / "pcb_line_3600f.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (640, 640))

    gt_meta = []
    for b_i, board in enumerate(boards):
        base_img = board["img"]
        # Simulate smooth conveyor horizontal micro-motion (+2 px/frame across 45 frames)
        for f_local in range(frames_per_board):
            frame_idx = b_i * frames_per_board + f_local
            shift_x = int((f_local - frames_per_board // 2) * 2)  # -44 px to +44 px
            M = np.float32([[1, 0, shift_x], [0, 1, 0]])
            frame = cv2.warpAffine(base_img, M, (640, 640), borderMode=cv2.BORDER_REPLICATE)
            writer.write(frame)

            shifted_gts = []
            for cid, x1, y1, x2, y2 in board["gts"]:
                sx1 = max(0.0, min(640.0, x1 + shift_x))
                sx2 = max(0.0, min(640.0, x2 + shift_x))
                if sx2 - sx1 >= 4.0:
                    shifted_gts.append([cid, round(sx1, 1), round(y1, 1), round(sx2, 1), round(y2, 1)])

            gt_meta.append(
                {
                    "frame_idx": frame_idx,
                    "board_id": b_i,
                    "board_name": board["name"],
                    "is_anomalous": len(shifted_gts) > 0,
                    "gts": shifted_gts,
                }
            )

    writer.release()
    gt_path = OUT_DIR / "pcb_line_gt.json"
    gt_path.write_text(json.dumps(gt_meta, ensure_ascii=False), encoding="utf-8")
    anom_frames = sum(1 for m in gt_meta if m["is_anomalous"])
    print(f"Generated {total_frames}-frame conveyor video ({fps} FPS, {num_boards} boards) -> {video_path}")
    print(f"Anomalous frames: {anom_frames} | Normal frames: {total_frames - anom_frames} | GT saved -> {gt_path}")


if __name__ == "__main__":
    main()
