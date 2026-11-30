import argparse
import os
import random
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import tensorrt as trt
import torch


def preprocess_letterbox(img_path: Path, imgsz: int = 640) -> np.ndarray:
    img = cv2.imread(str(img_path))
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
    return np.ascontiguousarray(chw)


def sample_balanced_images(img_dir: Path, lbl_dir: Path, num_samples: int = 500, seed: int = 42):
    """Uniformly sample calibration images covering all 8 PCB defect classes."""
    rng = random.Random(seed)
    cls_to_imgs = defaultdict(list)
    all_imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"}])
    for img_p in all_imgs:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        classes_in_img = set()
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 5:
                classes_in_img.add(int(float(parts[0])))
        for c in classes_in_img:
            cls_to_imgs[c].append(img_p)

    selected = []
    seen = set()
    per_cls = max(1, num_samples // max(1, len(cls_to_imgs)))
    for c in sorted(cls_to_imgs.keys()):
        candidates = cls_to_imgs[c][:]
        rng.shuffle(candidates)
        added = 0
        for p in candidates:
            if p not in seen:
                seen.add(p)
                selected.append(p)
                added += 1
            if added >= per_cls:
                break

    if len(selected) < num_samples:
        rem = [p for p in all_imgs if p not in seen]
        rng.shuffle(rem)
        selected.extend(rem[: num_samples - len(selected)])
    return selected[:num_samples]


class PCBEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, img_paths, cache_file: str, batch_size: int = 8, imgsz: int = 640):
        super().__init__()
        self.img_paths = img_paths
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.imgsz = imgsz
        self.current_index = 0
        # Use PyTorch CUDA tensor as clean device buffer (no pycuda dependency needed!)
        self.device_input = torch.empty(
            (batch_size, 3, imgsz, imgsz), dtype=torch.float32, device="cuda"
        )

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index + self.batch_size > len(self.img_paths):
            return None
        batch_imgs = self.img_paths[self.current_index : self.current_index + self.batch_size]
        self.current_index += self.batch_size
        host_batch = np.stack([preprocess_letterbox(p, self.imgsz) for p in batch_imgs], axis=0)
        self.device_input.copy_(torch.from_numpy(host_batch), non_blocking=False)
        torch.cuda.synchronize()
        return [int(self.device_input.data_ptr())]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"[Calibrator] Reading existing cache: {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        print(f"[Calibrator] Writing calibration cache to: {self.cache_file}")
        with open(self.cache_file, "wb") as f:
            f.write(cache)


class PCBMinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(self, img_paths, cache_file: str, batch_size: int = 1, imgsz: int = 640):
        super().__init__()
        self.img_paths = img_paths
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.imgsz = imgsz
        self.current_index = 0
        self.device_input = torch.empty(
            (batch_size, 3, imgsz, imgsz), dtype=torch.float32, device="cuda"
        )

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.current_index + self.batch_size > len(self.img_paths):
            return None
        batch_imgs = self.img_paths[self.current_index : self.current_index + self.batch_size]
        self.current_index += self.batch_size
        host_batch = np.stack([preprocess_letterbox(p, self.imgsz) for p in batch_imgs], axis=0)
        self.device_input.copy_(torch.from_numpy(host_batch), non_blocking=False)
        torch.cuda.synchronize()
        return [int(self.device_input.data_ptr())]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            print(f"[Calibrator] Reading existing cache: {self.cache_file}")
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        print(f"[Calibrator] Writing calibration cache to: {self.cache_file}")
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def build_int8_engine(
    onnx_path: str,
    engine_path: str,
    cache_file: str,
    img_dir: str,
    lbl_dir: str,
    num_calib: int = 500,
    batch_size: int = 1,
    imgsz: int = 640,
    fp16_head: bool = False,
    calib_type: str = "entropy",
):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("Failed to parse ONNX model")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GB
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)  # Allow FP16 fallback for sensitive layers

    if fp16_head:
        # Mixed precision: keep stem (/model.0), C2PSA attention (/model.10), and Detect head (/model.23, /model.29) in FP16
        # to eliminate small-object quantization distortion while preserving INT8 speedup in Backbone & Neck.
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        protected = 0
        skip_types = {trt.LayerType.CONSTANT, trt.LayerType.SHAPE, trt.LayerType.SHUFFLE, trt.LayerType.SLICE, trt.LayerType.CONCATENATION}
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type in skip_types:
                continue
            lname = layer.name.lower()
            if any(k in lname for k in ["/model.0/", "/model.10/", "/model.23/", "/model.29/"]):
                layer.precision = trt.DataType.HALF
                for j in range(layer.num_outputs):
                    out_t = layer.get_output(j)
                    if out_t is not None and out_t.dtype in (trt.DataType.FLOAT, trt.DataType.HALF):
                        layer.set_output_type(j, trt.DataType.HALF)
                protected += 1
        print(f"[Mixed Precision] Strictly protected {protected} sensitive layers (Stem/C2PSA/Detect) in FP16.")

    calib_imgs = sample_balanced_images(Path(img_dir), Path(lbl_dir), num_calib)
    print(f"[Calibrator] Sampled {len(calib_imgs)} balanced calibration images across 8 classes (batch_size={batch_size}, type={calib_type}).")
    if calib_type == "minmax":
        calibrator = PCBMinMaxCalibrator(calib_imgs, cache_file, batch_size=batch_size, imgsz=imgsz)
    else:
        calibrator = PCBEntropyCalibrator(calib_imgs, cache_file, batch_size=batch_size, imgsz=imgsz)
    config.int8_calibrator = calibrator
    config.builder_optimization_level = 2

    print(f"[Builder] Building INT8 TensorRT 8.6 engine from {onnx_path} ...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build serialized INT8 TensorRT engine")

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    print(f"[Builder] Saved INT8 engine: {engine_path} ({Path(engine_path).stat().st_size / 1024 / 1024:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--engine", type=str, required=True)
    parser.add_argument("--cache", type=str, default="calib.cache")
    parser.add_argument("--img-dir", type=str, default="/data/jinhao/datasets/PCB-DET/images/train")
    parser.add_argument("--lbl-dir", type=str, default="/data/jinhao/datasets/PCB-DET/labels/train")
    parser.add_argument("--num-calib", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fp16-head", action="store_true")
    parser.add_argument("--calib-type", type=str, default="minmax", choices=["entropy", "minmax"])
    args = parser.parse_args()

    build_int8_engine(
        onnx_path=args.onnx,
        engine_path=args.engine,
        cache_file=args.cache,
        img_dir=args.img_dir,
        lbl_dir=args.lbl_dir,
        num_calib=args.num_calib,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        fp16_head=args.fp16_head,
        calib_type=args.calib_type,
    )


if __name__ == "__main__":
    main()
