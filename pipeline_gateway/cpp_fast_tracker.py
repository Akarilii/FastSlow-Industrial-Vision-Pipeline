import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

TRT_DIR = Path("/data/jinhao/projects/project2_fast_slow_pipeline/trt_cpp_infer")
for p in (str(TRT_DIR), str(TRT_DIR / "build")):
    if p not in sys.path:
        sys.path.insert(0, p)


class SimpleByteTrackDets:
    """Lightweight NumPy adapter exposing conf / cls / xywh for Ultralytics BYTETracker."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return SimpleByteTrackDets(self.xywh[idx], self.conf[idx], self.cls[idx])


class CppTrtByteTrackFastPath:
    """
    Production Fast Path powered by C++17 TensorRT 8.6 (pybind11 pcb_trt_cpp.TrtDetector)
    + ByteTrack cross-frame tracker. Supports optional PyTorch fallback for debugging.
    """

    def __init__(
        self,
        engine_path: str = "/data/jinhao/projects/project2_fast_slow_pipeline/trt_cpp_infer/best_fp16.engine",
        pt_weights: str = "/data/jinhao/projects/project2_fast_slow_pipeline/trt_cpp_infer/best_deploy.pt",
        conf_thresh: float = 0.25,
        iou_thresh: float = 0.45,
        use_pytorch_fallback: bool = False,
    ):
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.use_pytorch_fallback = use_pytorch_fallback

        if not use_pytorch_fallback:
            import pcb_trt_cpp

            # Run C++ TRT at slightly lower threshold (0.15) so BYTETracker can associate low-score tracklets,
            # then filter output tracks by conf_thresh (>=0.25) downstream.
            self.trt_detector = pcb_trt_cpp.TrtDetector(engine_path, conf_thresh=0.15, iou_thresh=iou_thresh)
            self.backend_label = "C++ TRT FP16"
            self.yolo_pt = None
        else:
            from ultralytics import YOLO

            self.trt_detector = None
            self.yolo_pt = YOLO(pt_weights)
            self.backend_label = "PyTorch Fallback"

        self.tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=0.5,
                track_low_thresh=0.1,
                new_track_thresh=0.6,
                track_buffer=30,
                match_thresh=0.8,
                fuse_score=True,
            )
        )

    def detect_and_track(self, bgr_frame: np.ndarray):
        """
        Returns list of tuples: (x1, y1, x2, y2, conf, cls_id, track_id)
        for all active tracks with conf >= self.conf_thresh.
        """
        if not self.use_pytorch_fallback:
            raw_boxes = self.trt_detector.infer(bgr_frame)
            if raw_boxes:
                arr = np.asarray(raw_boxes, dtype=np.float32)  # [N, 6]: x1, y1, x2, y2, conf, cls
                w = arr[:, 2] - arr[:, 0]
                h = arr[:, 3] - arr[:, 1]
                cx = arr[:, 0] + 0.5 * w
                cy = arr[:, 1] + 0.5 * h
                xywh = np.stack([cx, cy, w, h], axis=1)
                dets = SimpleByteTrackDets(xywh=xywh, conf=arr[:, 4], cls=arr[:, 5])
            else:
                dets = SimpleByteTrackDets(
                    xywh=np.zeros((0, 4), dtype=np.float32),
                    conf=np.zeros((0,), dtype=np.float32),
                    cls=np.zeros((0,), dtype=np.float32),
                )
            tracks = self.tracker.update(dets, bgr_frame)
            out = []
            if tracks is not None and len(tracks) > 0:
                for row in tracks:
                    # [x1, y1, x2, y2, track_id, score, cls, idx]
                    x1, y1, x2, y2, tid, sc, cid = row[:7]
                    if sc >= self.conf_thresh:
                        out.append((float(x1), float(y1), float(x2), float(y2), float(sc), int(cid), int(tid)))
            return out
        else:
            res = self.yolo_pt.track(
                bgr_frame,
                imgsz=640,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]
            out = []
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                tids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else np.arange(len(boxes))
                for box, sc, cid, tid in zip(boxes, confs, clss, tids):
                    out.append((float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc), int(cid), int(tid)))
            return out
