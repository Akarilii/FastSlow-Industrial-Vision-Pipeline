import asyncio
import base64
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Dict, List, Optional
import aiohttp
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO

YOLO_WEIGHTS = os.getenv(
    "YOLO_WEIGHTS",
    "/data/jinhao/projects/project2_fast_slow_pipeline/trt_cpp_infer/best_deploy.pt",
)
VLLM_URL = os.getenv("VLLM_URL", "http://127.0.0.1:8001/v1/chat/completions")
VLLM_MODEL = os.getenv("VLLM_MODEL", "/data/jinhao/models/Qwen2.5-VL-3B-Industrial-W4A16")
CONF_LOW = 0.25
CONF_HIGH = 0.65
COOLDOWN_SEC = 5.0
QUEUE_MAXSIZE = 16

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


class FastSlowState:
    def __init__(self):
        self.yolo: Optional[YOLO] = None
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_MAXSIZE)
        self.last_vlm_trigger: Dict[int, float] = {}
        self.latest_diagnoses: deque = deque(maxlen=50)
        self.stats = {
            "frames_processed": 0,
            "fast_direct_alerts": 0,
            "ambiguous_candidates": 0,
            "dedup_skipped": 0,
            "vlm_enqueued": 0,
            "vlm_completed": 0,
            "queue_dropped_degraded": 0,
        }
        self.worker_task: Optional[asyncio.Task] = None


state = FastSlowState()


def crop_roi_b64(img: np.ndarray, box_xyxy: List[float], crop_size: int = 196) -> str:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = max(crop_size, int(max(x2 - x1, y2 - y1) * 3.0))
    side = min(side, min(h, w))
    rx1 = max(0, min(int(round(cx - side / 2)), w - side))
    ry1 = max(0, min(int(round(cy - side / 2)), h - side))
    roi = img[ry1 : ry1 + side, rx1 : rx1 + side]
    if roi.shape[0] != crop_size or roi.shape[1] != crop_size:
        roi = cv2.resize(roi, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else ""


async def slow_path_worker():
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        while True:
            task = await state.queue.get()
            try:
                prompt = (
                    f"Product category: PCB circuit board ROI.\n"
                    f"Valid defect_category values: [{CAND_STR}].\n"
                    f"Fast-path YOLO suspected '{task['suspect_cls']}' (conf={task['conf']:.2f}). "
                    f"Inspect this PCB close-up ROI and determine whether it is normal or anomalous. "
                    f"Return ONLY a valid JSON object matching "
                    f'{{"is_anomalous": bool, "defect_category": str, "location": str, "reasoning": str}}.'
                )
                payload = {
                    "model": VLLM_MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{task['b64_roi']}"}},
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                }
                t0 = time.perf_counter()
                async with session.post(VLLM_URL, json=payload) as resp:
                    data = await resp.json()
                    raw_text = data["choices"][0]["message"]["content"]
                latency_ms = (time.perf_counter() - t0) * 1000.0
                try:
                    parsed = json.loads(raw_text.strip())
                except Exception:
                    parsed = {"raw": raw_text}
                state.latest_diagnoses.appendleft(
                    {
                        "track_id": task["track_id"],
                        "suspect_cls": task["suspect_cls"],
                        "fast_conf": round(task["conf"], 3),
                        "vlm_latency_ms": round(latency_ms, 1),
                        "diagnosis": parsed,
                        "timestamp": time.time(),
                    }
                )
                state.stats["vlm_completed"] += 1
            except Exception as e:
                state.latest_diagnoses.appendleft({"track_id": task["track_id"], "error": str(e)})
            finally:
                state.queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.yolo = YOLO(YOLO_WEIGHTS)
    state.worker_task = asyncio.create_task(slow_path_worker())
    yield
    if state.worker_task:
        state.worker_task.cancel()


app = FastAPI(title="FastSlow Industrial Vision Gateway", lifespan=lifespan)


@app.post("/inspect_frame")
async def inspect_frame(file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    now = time.time()

    res = state.yolo.track(
        img, imgsz=640, conf=CONF_LOW, iou=0.45, persist=True, tracker="bytetrack.yaml", verbose=False
    )[0]
    state.stats["frames_processed"] += 1

    fast_alerts = []
    routed_to_vlm = []
    if res.boxes is not None and len(res.boxes) > 0:
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        tids = (
            res.boxes.id.cpu().numpy().astype(int)
            if res.boxes.id is not None
            else np.arange(len(boxes))
        )
        for box, conf, cid, tid in zip(boxes, confs, clss, tids):
            cname = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
            if conf > CONF_HIGH:
                state.stats["fast_direct_alerts"] += 1
                fast_alerts.append({"track_id": int(tid), "cls": cname, "conf": round(float(conf), 3)})
            elif conf >= CONF_LOW:
                state.stats["ambiguous_candidates"] += 1
                last_t = state.last_vlm_trigger.get(int(tid), 0.0)
                if now - last_t < COOLDOWN_SEC:
                    state.stats["dedup_skipped"] += 1
                    continue
                b64_roi = crop_roi_b64(img, box.tolist())
                item = {"track_id": int(tid), "suspect_cls": cname, "conf": float(conf), "b64_roi": b64_roi}
                try:
                    state.queue.put_nowait(item)
                    state.last_vlm_trigger[int(tid)] = now
                    state.stats["vlm_enqueued"] += 1
                    routed_to_vlm.append({"track_id": int(tid), "cls": cname, "conf": round(float(conf), 3)})
                except asyncio.QueueFull:
                    # Graceful degradation: never block the high-FPS fast path!
                    state.stats["queue_dropped_degraded"] += 1

    return {
        "fast_alerts": fast_alerts,
        "routed_to_vlm": routed_to_vlm,
        "queue_depth": state.queue.qsize(),
    }


@app.get("/stats")
async def get_stats():
    return {"stats": state.stats, "queue_depth": state.queue.qsize()}


@app.get("/latest_diagnoses")
async def get_latest_diagnoses():
    return {"diagnoses": list(state.latest_diagnoses)[:10]}
