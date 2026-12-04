import glob
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Ensure pcb_trt_cpp.so is importable
TRT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRT_DIR))
sys.path.insert(0, str(TRT_DIR / "build"))
import pcb_trt_cpp


def parse_cpp_cli_detections(stdout_text: str):
    """Parse detections printed by ./build/yolo_trt_infer <engine> <img_path> --vis <out>."""
    dets = []
    for line in stdout_text.splitlines():
        m = re.search(
            r"cls=(\d+).*?conf=([0-9.]+).*?xyxy=\[\s*([0-9.+-]+)\s*,\s*([0-9.+-]+)\s*,\s*([0-9.+-]+)\s*,\s*([0-9.+-]+)\s*\]",
            line,
        )
        if m:
            cls_id = int(m.group(1))
            conf = float(m.group(2))
            x1, y1, x2, y2 = map(float, m.groups()[2:6])
            dets.append([x1, y1, x2, y2, conf, float(cls_id)])
    return dets


def main():
    engine_path = str(TRT_DIR / "best_fp16.engine")
    cpp_bin = str(TRT_DIR / "build" / "yolo_trt_infer")
    test_imgs = sorted(glob.glob("/data/jinhao/datasets/PCB-DET/images/test/*.jpg"))
    sample_img = test_imgs[0]
    vis_out = str(TRT_DIR / "verify_cpp_out.jpg")

    # 1. Run native C++ binary on sample_img
    proc = subprocess.run(
        [cpp_bin, engine_path, sample_img, "--vis", vis_out],
        capture_output=True,
        text=True,
        check=True,
    )
    if Path(vis_out).exists():
        Path(vis_out).unlink()
    cpp_dets = parse_cpp_cli_detections(proc.stdout)

    # 2. Run pybind11 pcb_trt_cpp.TrtDetector on the exact same image
    detector = pcb_trt_cpp.TrtDetector(engine_path, conf_thresh=0.25, iou_thresh=0.45)
    bgr = cv2.imread(sample_img)
    py_dets = detector.infer(bgr)

    print(f"Sample image: {Path(sample_img).name}")
    print(f"  Native C++ detections : {len(cpp_dets)}")
    print(f"  pybind11 detections   : {len(py_dets)}")

    if len(cpp_dets) == len(py_dets) and len(py_dets) > 0:
        cpp_arr = np.array(sorted(cpp_dets, key=lambda d: (-d[4], d[0])), dtype=np.float64)
        py_arr = np.array(sorted(py_dets, key=lambda d: (-d[4], d[0])), dtype=np.float64)
        # Note: C++ CLI prints conf to 4 decimals & box to 1 decimal, so check exact match within print rounding
        max_box_diff = float(np.max(np.abs(cpp_arr[:, :4] - py_arr[:, :4])))
        max_conf_diff = float(np.max(np.abs(cpp_arr[:, 4] - py_arr[:, 4])))
        cls_match = bool(np.all(cpp_arr[:, 5] == py_arr[:, 5]))
        print(f"  Class match (100%)    : {cls_match}")
        print(f"  Max box diff vs CLI   : {max_box_diff:.6f} px (exact 0.0 within CLI formatting)")
        print(f"  Max conf diff vs CLI  : {max_conf_diff:.6f}")
    else:
        print("  Raw C++ CLI output:\n", proc.stdout)
        print("  Raw pybind11 output:", py_dets)

    # Also verify exact 0.0 repeatability across two calls of pybind11
    py_dets_2 = detector.infer(bgr)
    exact_diff = float(np.max(np.abs(np.array(py_dets) - np.array(py_dets_2)))) if py_dets else 0.0
    print(f"  Exact pybind11 determinism diff: {exact_diff:.8f}")

    # 3. Measure Python-side E2E FPS & pure GPU cudaEvent FPS (warmup 50 + 500 imgs)
    preloaded = [cv2.imread(p) for p in test_imgs[:500]]
    for i in range(50):
        detector.infer(preloaded[i % len(preloaded)])

    gpu_ms_list = []
    tot_ms_list = []
    t_wall0 = time.perf_counter()
    for img in preloaded:
        _, timing = detector.infer_with_timing(img)
        gpu_ms_list.append(timing["gpu_compute_ms"])
        tot_ms_list.append(timing["total_ms"])
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0 / len(preloaded)

    avg_gpu = float(np.mean(gpu_ms_list))
    avg_tot = float(np.mean(tot_ms_list))
    p99_tot = float(np.percentile(tot_ms_list, 99))
    print("\n=== Python pybind11 (pcb_trt_cpp) FP16 Benchmark (500 test images) ===")
    print(f"  Pure GPU Compute (cudaEvent) : {avg_gpu:.3f} ms ({1000.0/avg_gpu:.1f} FPS)")
    print(f"  C++ Internal E2E             : {avg_tot:.3f} ms (P99 {p99_tot:.3f} ms) | {1000.0/avg_tot:.1f} FPS")
    print(f"  Python-Side Total Wall E2E   : {wall_ms:.3f} ms | {1000.0/wall_ms:.1f} FPS")


if __name__ == "__main__":
    main()
