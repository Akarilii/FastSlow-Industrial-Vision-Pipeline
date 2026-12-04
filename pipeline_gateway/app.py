import asyncio
import base64
import json
import os
import re
import time
from collections import deque
from contextlib import asynccontextmanager

import aiohttp
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile

from cpp_fast_tracker import CppTrtByteTrackFastPath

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
    "Product category: PCB circuit board ROI.\n"
    f"Valid defect_category values: [{CAND_STR}].\n"
    "Inspect this zoomed industrial PCB close-up ROI and determine whether it is normal or anomalous. "
    'If normal, set is_anomalous to false, defect_category to "none", and location to "none". '
    "If anomalous, set is_anomalous to true, choose the exact defect_category from the valid list above, "
    "specify the defect location, and provide concise visual reasoning.\n"
    "Return ONLY a valid JSON object."
)

TRT_ENGINE = os.getenv("TRT_ENGINE_PATH", "/data/jinhao/projects/project2_fast_slow_pipeline/trt_cpp_infer/best_fp16.engine")
PT_WEIGHTS = os.getenv("YOLO_WEIGHTS", "/data/jinhao/projects/project2_fast_slow_pipeline/trt_cpp_infer/best_deploy.pt")
USE_PYTORCH_FALLBACK = os.getenv("USE_PYTORCH_FALLBACK", "0") == "1"
VLM_URL = os.getenv("VLM_URL", "http://127.0.0.1:8001/v1/chat/completions")
VLM_MODEL = os.getenv("VLM_MODEL", "qwen25-vl-pcb-fp16")
COOLDOWN_SEC = float(os.getenv("DEDUP_COOLDOWN_SEC", "5.0"))
QUEUE_MAXSIZE = int(os.getenv("SLOW_QUEUE_MAXSIZE", "64"))

state = {
    "fast_path": None,
    "queue": None,
    "workers": [],
    "session": None,
    "last_trigger": {},
    "diagnoses": deque(maxlen=50),
    "stats": {
        "fast_backend": "C++ TRT FP16",
        "frames_processed": 0,
        "total_det_boxes": 0,
        "fast_direct_alerts": 0,
        "ambiguous_candidates": 0,
        "dedup_skipped": 0,
        "vlm_enqueued": 0,
        "vlm_completed": 0,
        "vlm_filtered_fp": 0,
        "queue_dropped_degraded": 0,
    },
}


def crop_roi_b64(img: np.ndarray, box_xyxy, crop_size: int = 280) -> str:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = min(max(72, int(round(max(x2 - x1, y2 - y1) * 1.8))), min(h, w))
    rx1 = max(0, min(int(round(cx - side / 2.0)), w - side))
    ry1 = max(0, min(int(round(cy - side / 2.0)), h - side))
    roi = img[ry1 : ry1 + side, rx1 : rx1 + side]
    interp = cv2.INTER_CUBIC if side < crop_size else cv2.INTER_AREA
    roi = cv2.resize(roi, (crop_size, crop_size), interpolation=interp)
    ok, buf = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else ""


async def slow_worker():
    q: asyncio.Queue = state["queue"]
    session: aiohttp.ClientSession = state["session"]
    while True:
        item = await q.get()
        if item is None:
            q.task_done()
            break
        payload = {
            "model": VLM_MODEL,
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{item['b64_roi']}"}},
                        {"type": "text", "text": USR_PROMPT},
                    ],
                },
            ],
            "max_tokens": 72,
            "temperature": 0.0,
        }
        t0 = time.perf_counter()
        try:
            async with session.post(VLM_URL, json=payload) as resp:
                data = await resp.json()
                raw = data["choices"][0]["message"]["content"].strip()
            lat = (time.perf_counter() - t0) * 1000.0
            try:
                obj = json.loads(raw)
            except Exception:
                m = re.search(r"\{.*\}", raw, re.DOTALL)
                obj = json.loads(m.group(0)) if m else {"is_anomalous": True, "defect_category": item["suspect_cls"], "reasoning": raw[:80]}
            is_anom = bool(obj.get("is_anomalous", True))
            if not is_anom:
                state["stats"]["vlm_filtered_fp"] += 1
            state["diagnoses"].appendleft(
                {
                    "track_id": item["track_id"],
                    "suspect_cls": item["suspect_cls"],
                    "fast_conf": item["fast_conf"],
                    "vlm_result": obj,
                    "latency_ms": round(lat, 1),
                    "timestamp": time.time(),
                }
            )
            state["stats"]["vlm_completed"] += 1
        except Exception as e:
            state["diagnoses"].appendleft(
                {
                    "track_id": item["track_id"],
                    "suspect_cls": item["suspect_cls"],
                    "fast_conf": item["fast_conf"],
                    "vlm_result": {"is_anomalous": True, "defect_category": item["suspect_cls"], "reasoning": f"Fallback: {str(e)[:60]}"},
                    "latency_ms": 0.0,
                    "timestamp": time.time(),
                }
            )
        finally:
            q.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["fast_path"] = CppTrtByteTrackFastPath(
        engine_path=TRT_ENGINE,
        pt_weights=PT_WEIGHTS,
        conf_thresh=0.25,
        iou_thresh=0.45,
        use_pytorch_fallback=USE_PYTORCH_FALLBACK,
    )
    state["stats"]["fast_backend"] = state["fast_path"].backend_label
    state["queue"] = asyncio.Queue(maxsize=QUEUE_MAXSIZE)
    state["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
    state["workers"] = [asyncio.create_task(slow_worker()) for _ in range(4)]
    yield
    for _ in state["workers"]:
        await state["queue"].put(None)
    await asyncio.gather(*state["workers"])
    await state["session"].close()


app = FastAPI(title="Fast-Slow Industrial PCB Inspection Gateway (C++17 TRT + vLLM)", lifespan=lifespan)


@app.post("/inspect_frame")
async def inspect_frame(file: UploadFile = File(...)):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"error": "Invalid image"}

    now = time.time()
    tracked = state["fast_path"].detect_and_track(frame)
    state["stats"]["frames_processed"] += 1

    fast_alerts = []
    routed_to_vlm = []
    for x1, y1, x2, y2, conf, cid, tid in tracked:
        state["stats"]["total_det_boxes"] += 1
        cname = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        if conf > 0.65:
            state["stats"]["fast_direct_alerts"] += 1
            fast_alerts.append({"track_id": tid, "cls": cname, "conf": round(conf, 3)})
        else:
            state["stats"]["ambiguous_candidates"] += 1
            last_t = state["last_trigger"].get(tid, -999.0)
            if now - last_t >= COOLDOWN_SEC:
                state["last_trigger"][tid] = now
                b64_roi = crop_roi_b64(frame, [x1, y1, x2, y2])
                try:
                    state["queue"].put_nowait({"track_id": tid, "suspect_cls": cname, "fast_conf": conf, "b64_roi": b64_roi})
                    state["stats"]["vlm_enqueued"] += 1
                    routed_to_vlm.append({"track_id": tid, "cls": cname, "conf": round(conf, 3)})
                except asyncio.QueueFull:
                    state["stats"]["queue_dropped_degraded"] += 1
                    fast_alerts.append({"track_id": tid, "cls": cname, "conf": round(conf, 3), "degraded": True})
            else:
                state["stats"]["dedup_skipped"] += 1

    return {
        "fast_backend": state["stats"]["fast_backend"],
        "fast_alerts": fast_alerts,
        "routed_to_vlm": routed_to_vlm,
        "queue_depth": state["queue"].qsize(),
    }


@app.get("/stats")
async def get_stats():
    return {"stats": state["stats"], "queue_depth": state["queue"].qsize()}


@app.get("/latest_diagnoses")
async def get_latest_diagnoses():
    return {"diagnoses": list(state["diagnoses"])}
