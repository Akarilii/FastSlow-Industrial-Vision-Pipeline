import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import onnxruntime as ort
from ultralytics import YOLO


def preprocess_letterbox(img: np.ndarray, imgsz: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pad_x, pad_y = (imgsz - nw) // 2, (imgsz - nh) // 2
    if (w, h) != (nw, nh):
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img
    if pad_x > 0 or pad_y > 0 or nw != imgsz or nh != imgsz:
        top, bottom = pad_y, imgsz - nh - pad_y
        left, right = pad_x, imgsz - nw - pad_x
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
    else:
        padded = resized
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--img-dir", type=str, default="/data/jinhao/datasets/PCB-DET/images/test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    onnx_path = weights_path.with_suffix(".onnx")

    model = YOLO(str(weights_path))
    if not args.skip_export or not onnx_path.exists():
        print(f"[1/3] Exporting static simplified ONNX from {weights_path} ...")
        exported = model.export(
            format="onnx", imgsz=args.imgsz, opset=12, simplify=True, dynamic=False
        )
        onnx_path = Path(exported)
    print(f"ONNX ready: {onnx_path} ({onnx_path.stat().st_size / 1024 / 1024:.2f} MB)")

    # Load test images into RAM
    img_paths = sorted(
        [p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}]
    )[: args.iters]
    imgs = [cv2.imread(str(p)) for p in img_paths]

    # Numerical verification: PyTorch raw output vs ORT GPU raw output
    print("[2/3] Verifying numerical parity (PyTorch FP32 vs ONNXRuntime GPU) ...")
    sample_inp = preprocess_letterbox(imgs[0], args.imgsz)
    pt_model = model.model.eval().cuda().float()
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(sample_inp).cuda())[0].cpu().numpy()

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_sess = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CUDAExecutionProvider"]
    )
    in_name = ort_sess.get_inputs()[0].name
    out_name = ort_sess.get_outputs()[0].name
    ort_out = ort_sess.run([out_name], {in_name: sample_inp})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_diff = float(np.mean(np.abs(pt_out - ort_out)))
    print(f"  Input shape : {sample_inp.shape} | Output shape: {ort_out.shape}")
    print(f"  Max Abs Diff: {max_diff:.6e} | Mean Abs Diff: {mean_diff:.6e}")

    # Benchmark PyTorch FP32 end-to-end (Ultralytics predict)
    print(f"[3/3] Benchmarking PyTorch FP32 & ONNXRuntime GPU ({args.iters} iters, warmup={args.warmup}) ...")
    for i in range(args.warmup):
        model.predict(imgs[i % len(imgs)], imgsz=args.imgsz, device=0, half=False, verbose=False)
    torch.cuda.synchronize()

    pt_times = []
    for i in range(args.iters):
        t0 = time.perf_counter()
        model.predict(imgs[i % len(imgs)], imgsz=args.imgsz, device=0, half=False, verbose=False)
        torch.cuda.synchronize()
        pt_times.append((time.perf_counter() - t0) * 1000.0)
    pt_avg = float(np.mean(pt_times))
    pt_p99 = float(np.percentile(pt_times, 99))
    pt_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    # Benchmark ONNXRuntime GPU (preprocess + ORT run + NMS postprocess)
    def ort_infer_once(bgr_img):
        inp = preprocess_letterbox(bgr_img, args.imgsz)
        out = ort_sess.run([out_name], {in_name: inp})[0][0]  # [4+nc, N]
        scores = out[4:].max(axis=0)
        mask = scores > 0.25
        if mask.any():
            cls_ids = out[4:, mask].argmax(axis=0)
            boxes = out[:4, mask].T  # cx, cy, w, h
            x1 = boxes[:, 0] - boxes[:, 2] * 0.5
            y1 = boxes[:, 1] - boxes[:, 3] * 0.5
            xywh = np.stack([x1, y1, boxes[:, 2], boxes[:, 3]], axis=1).tolist()
            cv2.dnn.NMSBoxes(xywh, scores[mask].tolist(), 0.25, 0.45)

    for i in range(args.warmup):
        ort_infer_once(imgs[i % len(imgs)])

    ort_times = []
    for i in range(args.iters):
        t0 = time.perf_counter()
        ort_infer_once(imgs[i % len(imgs)])
        ort_times.append((time.perf_counter() - t0) * 1000.0)
    ort_avg = float(np.mean(ort_times))
    ort_p99 = float(np.percentile(ort_times, 99))

    print("\n=== Python Backend Benchmark Summary ===")
    print(f"  PyTorch FP32   : Avg={pt_avg:.3f} ms | P99={pt_p99:.3f} ms | FPS={1000.0/pt_avg:.1f} | TorchPeakMem={pt_mem_mb:.1f} MB")
    print(f"  ONNXRuntime GPU: Avg={ort_avg:.3f} ms | P99={ort_p99:.3f} ms | FPS={1000.0/ort_avg:.1f} | Speedup={pt_avg/ort_avg:.2f}x")


if __name__ == "__main__":
    main()
