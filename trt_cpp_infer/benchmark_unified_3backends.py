import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

TRT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRT_DIR))
sys.path.insert(0, str(TRT_DIR / "build"))
import pcb_trt_cpp

TEST_IMG_DIR = Path("/data/jinhao/datasets/PCB-DET/images/test")
TEST_LBL_DIR = Path("/data/jinhao/datasets/PCB-DET/labels/test")
PT_WEIGHTS = str(TRT_DIR / "best_deploy.pt")
FP16_ENGINE = str(TRT_DIR / "best_fp16.engine")
INT8_ENGINE = str(TRT_DIR / "best_int8_final.engine")
NUM_CLASSES = 8


def load_gt_xyxy(lbl_path: Path, w: int, h: int) -> np.ndarray:
    """Returns Nx5 array [cls_id, x1, y1, x2, y2]."""
    if not lbl_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        rows.append([cid, x1, y1, x2, y2])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def compute_unified_map(all_preds: list[np.ndarray], all_gts: list[np.ndarray]):
    """
    Unified COCO/YOLO mAP@0.5 and mAP@0.5:0.95 evaluator across ALL backends.
    all_preds[i]: Mx6 [x1, y1, x2, y2, conf, cls_id]
    all_gts[i]:   Kx5 [cls_id, x1, y1, x2, y2]
    """
    iouv = torch.linspace(0.5, 0.95, 10)  # 10 IoU thresholds
    niou = iouv.numel()
    stats = []

    for preds_np, gts_np in zip(all_preds, all_gts):
        pred = torch.from_numpy(preds_np).float() if len(preds_np) else torch.zeros((0, 6))
        gt = torch.from_numpy(gts_np).float() if len(gts_np) else torch.zeros((0, 5))

        npr = pred.shape[0]
        nl = gt.shape[0]
        correct = torch.zeros((npr, niou), dtype=torch.bool)

        if npr == 0:
            if nl > 0:
                stats.append((correct, torch.zeros(0), torch.zeros(0), gt[:, 0]))
            continue

        # Sort predictions by confidence descending
        order = torch.argsort(pred[:, 4], descending=True)
        pred = pred[order]

        if nl > 0:
            iou = box_iou(gt[:, 1:5], pred[:, :4])  # [nl, npr]
            correct_cls = gt[:, 0:1] == pred[:, 5].unsqueeze(0)  # [nl, npr]
            for j in range(niou):
                x = torch.where((iou >= iouv[j]) & correct_cls)
                if x[0].shape[0]:
                    matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).numpy()
                    if x[0].shape[0] > 1:
                        matches = matches[matches[:, 2].argsort()[::-1]]
                        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
                    correct[matches[:, 1].astype(int), j] = True

        stats.append((correct, pred[:, 4], pred[:, 5], gt[:, 0]))

    tp = torch.cat([s[0] for s in stats], 0).numpy()
    conf = torch.cat([s[1] for s in stats], 0).numpy()
    pred_cls = torch.cat([s[2] for s in stats], 0).numpy()
    target_cls = torch.cat([s[3] for s in stats], 0).numpy()

    res = ap_per_class(tp, conf, pred_cls, target_cls, plot=False)
    ap = res[5]  # [nc, 10]
    ap50 = float(ap[:, 0].mean())
    ap50_95 = float(ap.mean())
    return round(ap50, 4), round(ap50_95, 4)


def get_self_gpu_vram_mib() -> int:
    pid = os.getpid()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        )
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and int(parts[0]) == pid:
                return int(parts[1])
    except Exception:
        pass
    return -1


def run_single_backend(backend_name: str):
    img_paths = sorted([p for p in TEST_IMG_DIR.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}])
    preloaded = [cv2.imread(str(p)) for p in img_paths]
    all_gts = [load_gt_xyxy(TEST_LBL_DIR / f"{p.stem}.txt", img.shape[1], img.shape[0]) for p, img in zip(img_paths, preloaded)]

    # Use conf=0.001 for standard COCO/YOLO mAP evaluation, and conf=0.25 for timing & single-image parity!
    if backend_name == "pytorch_fp32":
        model = YOLO(PT_WEIGHTS)
        # Warmup 50
        for i in range(50):
            model.predict(preloaded[i], imgsz=640, conf=0.25, iou=0.45, verbose=False)
        torch.cuda.synchronize()

        # Timing on 500 imgs (conf=0.25)
        e2e_ms = []
        gpu_ms = []
        for i in range(500):
            t0 = time.perf_counter()
            r = model.predict(preloaded[i], imgsz=640, conf=0.25, iou=0.45, verbose=False)[0]
            torch.cuda.synchronize()
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)
            gpu_ms.append(float(r.speed["inference"]))
        vram = get_self_gpu_vram_mib()

        # Single-image parity output (img 0, conf=0.25)
        r0 = model.predict(preloaded[0], imgsz=640, conf=0.25, iou=0.45, verbose=False)[0]
        p0 = np.concatenate(
            [r0.boxes.xyxy.cpu().numpy(), r0.boxes.conf.cpu().numpy()[:, None], r0.boxes.cls.cpu().numpy()[:, None]],
            axis=1,
        ).tolist() if len(r0.boxes) else []

        # Full 980-img mAP pass (conf=0.001, iou=0.6 standard YOLO mAP口径)
        all_preds = []
        for img in preloaded:
            r = model.predict(img, imgsz=640, conf=0.001, iou=0.6, verbose=False)[0]
            if len(r.boxes):
                arr = np.concatenate(
                    [r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None], r.boxes.cls.cpu().numpy()[:, None]],
                    axis=1,
                ).astype(np.float32)
            else:
                arr = np.zeros((0, 6), dtype=np.float32)
            all_preds.append(arr)

    else:
        eng = FP16_ENGINE if backend_name == "trt_fp16" else INT8_ENGINE
        det_timing = pcb_trt_cpp.TrtDetector(eng, conf_thresh=0.25, iou_thresh=0.45)
        for i in range(50):
            det_timing.infer(preloaded[i])

        e2e_ms = []
        gpu_ms = []
        for i in range(500):
            _, timing = det_timing.infer_with_timing(preloaded[i])
            e2e_ms.append(timing["total_ms"])
            gpu_ms.append(timing["gpu_compute_ms"])
        vram = get_self_gpu_vram_mib()

        p0 = [list(map(float, row)) for row in det_timing.infer(preloaded[0])]
        del det_timing

        # Full 980-img unified mAP pass (exact same conf=0.001, iou=0.6口径!)
        det_map = pcb_trt_cpp.TrtDetector(eng, conf_thresh=0.001, iou_thresh=0.6)
        all_preds = []
        for img in preloaded:
            boxes = det_map.infer(img)
            arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 6), dtype=np.float32)
            all_preds.append(arr)

    map50, map50_95 = compute_unified_map(all_preds, all_gts)
    res = {
        "backend": backend_name,
        "gpu_compute_avg_ms": round(float(np.mean(gpu_ms)), 3),
        "gpu_compute_fps": round(1000.0 / float(np.mean(gpu_ms)), 1),
        "e2e_avg_ms": round(float(np.mean(e2e_ms)), 3),
        "e2e_p99_ms": round(float(np.percentile(e2e_ms, 99)), 3),
        "e2e_fps": round(1000.0 / float(np.mean(e2e_ms)), 1),
        "vram_mib": vram,
        "test_map50": map50,
        "test_map50_95": map50_95,
        "sample0_preds": p0,
    }
    print(f"RESULT_JSON:{json.dumps(res)}")


def compute_parity(pt_preds, trt_preds):
    if not pt_preds or not trt_preds:
        return {"matched": 0, "max_box_px_diff": -1, "max_conf_diff": -1}
    pt = np.array(pt_preds, dtype=np.float64)
    tr = np.array(trt_preds, dtype=np.float64)
    # Match each pt box to nearest same-class tr box
    box_diffs, conf_diffs = [], []
    for row in pt:
        same = tr[tr[:, 5] == row[5]]
        if len(same) == 0:
            continue
        dists = np.max(np.abs(same[:, :4] - row[:4]), axis=1)
        best = int(np.argmin(dists))
        box_diffs.append(float(dists[best]))
        conf_diffs.append(float(abs(same[best, 4] - row[4])))
    return {
        "pt_count": len(pt),
        "trt_count": len(tr),
        "matched": len(box_diffs),
        "max_box_px_diff": round(max(box_diffs), 2) if box_diffs else -1,
        "max_conf_diff": round(max(conf_diffs), 4) if conf_diffs else -1,
    }


def main():
    if len(sys.argv) == 2 and sys.argv[1] in {"pytorch_fp32", "trt_fp16", "trt_int8"}:
        run_single_backend(sys.argv[1])
        return

    # Run each backend in a fresh subprocess so peak VRAM (MiB) is 100% isolated & accurate!
    results = {}
    for b in ["pytorch_fp32", "trt_fp16", "trt_int8"]:
        print(f"\n>>> Benchmarking {b} in isolated GPU subprocess ...")
        proc = subprocess.run(
            [sys.executable, __file__, b],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON:"):
                results[b] = json.loads(line[len("RESULT_JSON:"):])
        print(f"  Done {b}: GPU={results[b]['gpu_compute_avg_ms']}ms | E2E={results[b]['e2e_avg_ms']}ms ({results[b]['e2e_fps']} FPS) | VRAM={results[b]['vram_mib']} MiB | mAP@0.5={results[b]['test_map50']} | mAP@0.5:0.95={results[b]['test_map50_95']}")

    fp16_parity = compute_parity(results["pytorch_fp32"]["sample0_preds"], results["trt_fp16"]["sample0_preds"])
    int8_parity = compute_parity(results["pytorch_fp32"]["sample0_preds"], results["trt_int8"]["sample0_preds"])
    results["parity_fp16_vs_pt"] = fp16_parity
    results["parity_int8_vs_pt"] = int8_parity

    out_path = TRT_DIR / "unified_3backend_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ UNIFIED 3-BACKEND BENCHMARK (PCB-DET 980 Test Images) ================")
    print("| 推理后端 | 纯 GPU 耗时 (cudaEvent) | 端到端单帧耗时 (Avg / P99) | 端到端 FPS | 峰值显存 | Test mAP@0.5 | Test mAP@0.5:0.95 | 对齐误差 (vs PyTorch) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    pt_r = results["pytorch_fp32"]
    f16_r = results["trt_fp16"]
    i8_r = results["trt_int8"]
    print(f"| PyTorch FP32 | {pt_r['gpu_compute_avg_ms']:.3f} ms ({pt_r['gpu_compute_fps']:.1f} FPS) | {pt_r['e2e_avg_ms']:.3f} / {pt_r['e2e_p99_ms']:.3f} ms | {pt_r['e2e_fps']:.1f} | {pt_r['vram_mib']} MiB | {pt_r['test_map50']:.4f} | {pt_r['test_map50_95']:.4f} | 基准 (0.0) |")
    print(f"| **C++ TRT FP16** | **{f16_r['gpu_compute_avg_ms']:.3f} ms ({f16_r['gpu_compute_fps']:.1f} FPS)** | **{f16_r['e2e_avg_ms']:.3f} / {f16_r['e2e_p99_ms']:.3f} ms** | **{f16_r['e2e_fps']:.1f}** | **{f16_r['vram_mib']} MiB** | **{f16_r['test_map50']:.4f}** | **{f16_r['test_map50_95']:.4f}** | box ≤ {fp16_parity['max_box_px_diff']}px, conf ≤ {fp16_parity['max_conf_diff']} |")
    print(f"| **C++ TRT INT8-Mixed** | **{i8_r['gpu_compute_avg_ms']:.3f} ms ({i8_r['gpu_compute_fps']:.1f} FPS)** | **{i8_r['e2e_avg_ms']:.3f} / {i8_r['e2e_p99_ms']:.3f} ms** | **{i8_r['e2e_fps']:.1f}** | **{i8_r['vram_mib']} MiB** | **{i8_r['test_map50']:.4f}** | **{i8_r['test_map50_95']:.4f}** | box ≤ {int8_parity['max_box_px_diff']}px, conf ≤ {int8_parity['max_conf_diff']} |")


if __name__ == "__main__":
    main()
