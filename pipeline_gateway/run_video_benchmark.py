import argparse
import asyncio
import base64
import json
import re
import time
from collections import deque
from pathlib import Path

import aiohttp
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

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


def crop_roi_b64(img: np.ndarray, box_xyxy, crop_size: int = 196) -> str:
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
    ok, buf = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else ""


def parse_vlm_json(raw: str, fallback_cls: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    # Fallback regex for truncated JSON
    is_anom = '"is_anomalous": false' not in raw.lower() and '"is_anomalous":false' not in raw.lower()
    return {"is_anomalous": is_anom, "defect_category": "none" if not is_anom else fallback_cls, "reasoning": raw[:60]}


def render_split_frame(left_frame: np.ndarray, fps_now: float, frame_idx: int, stats: dict, recent_cards: list):
    # Compact 740x380 layout -> crisp < 8 MB GIF on GitHub
    left = cv2.resize(left_frame, (380, 380), interpolation=cv2.INTER_AREA)
    cv2.rectangle(left, (0, 0), (380, 30), (20, 24, 32), -1)
    cv2.putText(
        left,
        f"FAST: YOLO+ByteTrack | {fps_now:.1f} FPS | F#{frame_idx}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 255, 160),
        1,
        cv2.LINE_AA,
    )

    right = np.full((380, 360, 3), (22, 26, 34), dtype=np.uint8)
    cv2.rectangle(right, (0, 0), (360, 30), (35, 42, 56), -1)
    cv2.putText(
        right,
        "SLOW: vLLM Qwen2.5-VL-3B 4-bit (Async)",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (100, 210, 255),
        1,
        cv2.LINE_AA,
    )

    shaved = (1.0 - stats["vlm_enqueued"] / max(frame_idx + 1, 1)) * 100.0
    y = 50
    summary_lines = [
        f"Frames Processed  : {frame_idx + 1}",
        f"Fast Direct (>0.65): {stats['fast_direct_alerts']}",
        f"Ambiguous [0.25-0.65]: {stats['ambiguous_candidates']}",
        f"ByteTrack Dedup   : {stats['dedup_skipped']} skipped",
        f"vLLM Sent: {stats['vlm_enqueued']} (Peak Shaving: {shaved:.1f}%)",
        f"VLM Done: {stats['vlm_completed']} | FP Filtered: {stats['vlm_filtered_fp']}",
    ]
    for line in summary_lines:
        color = (0, 230, 140) if ("Peak Shaving" in line or "FP Filtered" in line) else (220, 225, 235)
        cv2.putText(right, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, color, 1, cv2.LINE_AA)
        y += 19

    cv2.line(right, (8, y + 2), (352, y + 2), (70, 80, 100), 1)
    y += 19
    cv2.putText(right, "Live Async VLM Diagnosis Cards:", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 210, 90), 1, cv2.LINE_AA)
    y += 18

    for card in recent_cards[:3]:
        box_h = 52
        cv2.rectangle(right, (8, y - 12), (352, y + box_h - 12), (34, 40, 52), -1)
        is_anom = card.get("is_anomalous", False)
        badge_col = (70, 90, 255) if is_anom else (70, 220, 120)
        status = f"DEFECT:{card.get('defect_category', '?')}" if is_anom else "NORMAL (FP Filtered)"
        cv2.putText(
            right,
            f"#{card['track_id']} {card['suspect_cls']}({card['fast_conf']:.2f})->{status}",
            (12, y + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            badge_col,
            1,
            cv2.LINE_AA,
        )
        reason = str(card.get("reasoning", ""))[:48]
        cv2.putText(right, reason, (12, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (195, 200, 210), 1, cv2.LINE_AA)
        cv2.putText(
            right,
            f"vLLM Latency: {card.get('latency_ms', 0):.0f} ms",
            (12, y + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (140, 170, 210),
            1,
            cv2.LINE_AA,
        )
        y += box_h + 5

    sep = np.full((380, 2, 3), (80, 95, 120), dtype=np.uint8)
    return np.hstack([left, sep, right])


async def run_pipeline(args):
    video_path = Path(args.video)
    gt_list = json.loads(Path(args.gt_json).read_text(encoding="utf-8"))
    yolo = YOLO(args.yolo_weights)

    queue = asyncio.Queue(maxsize=64)
    last_trigger = {}
    vlm_track_verdict = {}  # track_id -> bool (True=defect, False=normal)
    recent_cards = deque(maxlen=6)
    vlm_latencies = []

    stats = {
        "fast_direct_alerts": 0,
        "ambiguous_candidates": 0,
        "dedup_skipped": 0,
        "vlm_enqueued": 0,
        "vlm_completed": 0,
        "vlm_confirmed_defect": 0,
        "vlm_filtered_fp": 0,
        "queue_dropped": 0,
    }

    async def slow_worker(session: aiohttp.ClientSession):
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                break
            sys_prompt = (
                "You are an expert industrial visual quality inspection AI. Inspect the given product image carefully "
                'and respond ONLY with a valid JSON object matching the exact schema: '
                '{"is_anomalous": bool, "defect_category": str, "location": str, "reasoning": str}. '
                "Do not include markdown code fences or any extra text outside the JSON object."
            )
            prompt = (
                f"Product category: PCB circuit board ROI.\n"
                f"Valid defect_category values: [{CAND_STR}].\n"
                f"Inspect this industrial PCB close-up ROI and determine whether it is normal or anomalous. "
                f'If normal, set is_anomalous to false, defect_category to "none", and location to "none". '
                f"If anomalous, set is_anomalous to true, choose the exact defect_category from the valid list above, "
                f"specify the defect location, and provide concise visual reasoning.\n"
                f"Return ONLY a valid JSON object."
            )
            payload = {
                "model": args.vlm_model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{item['b64_roi']}"}},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ],
                "max_tokens": 72,
                "temperature": 0.0,
            }
            t0 = time.perf_counter()
            try:
                async with session.post(args.vlm_url, json=payload) as resp:
                    data = await resp.json()
                    raw = data["choices"][0]["message"]["content"].strip()
                lat = (time.perf_counter() - t0) * 1000.0
                vlm_latencies.append(lat)
                obj = parse_vlm_json(raw, item["suspect_cls"])
                is_anom = bool(obj.get("is_anomalous", True))
                vlm_track_verdict[item["track_id"]] = is_anom
                if is_anom:
                    stats["vlm_confirmed_defect"] += 1
                else:
                    stats["vlm_filtered_fp"] += 1
                recent_cards.appendleft(
                    {
                        "track_id": item["track_id"],
                        "suspect_cls": item["suspect_cls"],
                        "fast_conf": item["fast_conf"],
                        "is_anomalous": is_anom,
                        "defect_category": obj.get("defect_category", "none"),
                        "reasoning": obj.get("reasoning", ""),
                        "latency_ms": lat,
                    }
                )
                stats["vlm_completed"] += 1
            except Exception as e:
                vlm_track_verdict[item["track_id"]] = True
                recent_cards.appendleft(
                    {
                        "track_id": item["track_id"],
                        "suspect_cls": item["suspect_cls"],
                        "fast_conf": item["fast_conf"],
                        "is_anomalous": True,
                        "defect_category": item["suspect_cls"],
                        "reasoning": f"Fallback: {str(e)[:40]}",
                        "latency_ms": 0.0,
                    }
                )
            finally:
                queue.task_done()

    timeout = aiohttp.ClientTimeout(total=45)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # 4 concurrent async workers to hit vLLM Continuous Batching sweet spot (c=4 -> 39.9 tok/s)
        workers = [asyncio.create_task(slow_worker(session)) for _ in range(4)]

        cap = cv2.VideoCapture(str(video_path))
        gif_frames = []

        # Per-frame records for both YOLO-only and MES-reconciled Fast-Slow accuracy
        frame_records = []  # list of (has_fast_direct, [ambiguous_track_ids], yolo_alert, gt_flag)

        t_start = time.perf_counter()
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame_idx >= len(gt_list):
                break

            res = yolo.track(
                frame, imgsz=640, conf=0.25, iou=0.45, persist=True, tracker="bytetrack.yaml", verbose=False
            )[0]

            sim_time = frame_idx / 30.0
            yolo_alert = False
            has_fast_direct = False
            ambig_tids = []
            # Record 80 GIF frames from f=240..1040 (every 10th frame) so live VLM cards are visible
            vis = frame.copy() if (240 <= frame_idx < 1040 and frame_idx % 10 == 0) else None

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
                    yolo_alert = True
                    tid = int(tid)
                    cname = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
                    if conf > 0.65:
                        stats["fast_direct_alerts"] += 1
                        has_fast_direct = True
                        box_col = (0, 0, 255)
                    else:
                        stats["ambiguous_candidates"] += 1
                        ambig_tids.append(tid)
                        verdict = vlm_track_verdict.get(tid, None)
                        if verdict is False:
                            box_col = (0, 220, 80)  # VLM filtered false alarm
                        elif verdict is True:
                            box_col = (0, 0, 255)  # VLM confirmed defect
                        else:
                            box_col = (0, 200, 255)  # Pending async VLM
                            last_t = last_trigger.get(tid, -999.0)
                            if sim_time - last_t >= 5.0:
                                b64_roi = crop_roi_b64(frame, box.tolist())
                                last_trigger[tid] = sim_time
                                try:
                                    queue.put_nowait(
                                        {
                                            "track_id": tid,
                                            "suspect_cls": cname,
                                            "fast_conf": float(conf),
                                            "b64_roi": b64_roi,
                                        }
                                    )
                                    stats["vlm_enqueued"] += 1
                                except asyncio.QueueFull:
                                    stats["queue_dropped"] += 1
                            else:
                                stats["dedup_skipped"] += 1

                    if vis is not None:
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)
                        cv2.putText(
                            vis,
                            f"#{tid} {cname} {conf:.2f}",
                            (x1, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.42,
                            box_col,
                            1,
                        )

            frame_records.append((has_fast_direct, ambig_tids, yolo_alert, bool(gt_list[frame_idx]["is_anomalous"])))

            if frame_idx % 4 == 0:
                await asyncio.sleep(0)

            if vis is not None:
                elapsed_now = max(time.perf_counter() - t_start, 1e-3)
                fps_now = (frame_idx + 1) / elapsed_now
                split = render_split_frame(vis, fps_now, frame_idx, stats, list(recent_cards))
                gif_frames.append(Image.fromarray(cv2.cvtColor(split, cv2.COLOR_BGR2RGB)).convert("P", palette=Image.ADAPTIVE, colors=128))

            frame_idx += 1

        cap.release()
        fast_wall = time.perf_counter() - t_start
        main_fps = frame_idx / max(fast_wall, 1e-6)

        # Drain remaining async VLM tasks cleanly so MES reconciliation has all async verdicts
        for _ in workers:
            await queue.put(None)
        await asyncio.gather(*workers)

    # Compute YOLO-only vs MES-reconciled Fast-Slow metrics
    yolo_only_preds = []
    fast_slow_preds = []
    gt_flags = []
    for has_direct, ambig_tids, y_alert, gt_flag in frame_records:
        yolo_only_preds.append(y_alert)
        gt_flags.append(gt_flag)
        if has_direct:
            fs_alert = True
        elif ambig_tids:
            # An ambiguous track is kept as an alert unless VLM explicitly cleared it (False)
            fs_alert = any(vlm_track_verdict.get(t, True) for t in ambig_tids)
        else:
            fs_alert = False
        fast_slow_preds.append(fs_alert)

    def calc_metrics(preds, gts):
        tp = sum(1 for p, g in zip(preds, gts) if p and g)
        fp = sum(1 for p, g in zip(preds, gts) if p and not g)
        tn = sum(1 for p, g in zip(preds, gts) if not p and not g)
        fn = sum(1 for p, g in zip(preds, gts) if not p and g)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        far = fp / max(fp + tn, 1)
        return round(prec * 100, 2), round(rec * 100, 2), round(f1 * 100, 2), round(far * 100, 2)

    y_p, y_r, y_f1, y_far = calc_metrics(yolo_only_preds, gt_flags)
    fs_p, fs_r, fs_f1, fs_far = calc_metrics(fast_slow_preds, gt_flags)
    avg_vlm_ms = float(np.mean(vlm_latencies)) if vlm_latencies else 800.0
    all_vlm_fps = 1000.0 / max(avg_vlm_ms, 1.0)
    shaving_pct = (1.0 - stats["vlm_enqueued"] / max(frame_idx, 1)) * 100.0

    summary = {
        "total_frames": frame_idx,
        "main_thread_fps": round(main_fps, 1),
        "all_vlm_est_fps": round(all_vlm_fps, 2),
        "avg_vlm_latency_ms": round(avg_vlm_ms, 1),
        "vlm_calls_sent": stats["vlm_enqueued"],
        "vlm_calls_completed": stats["vlm_completed"],
        "vlm_confirmed_defect": stats["vlm_confirmed_defect"],
        "vlm_filtered_fp": stats["vlm_filtered_fp"],
        "dedup_skipped": stats["dedup_skipped"],
        "queue_dropped": stats["queue_dropped"],
        "peak_shaving_pct": round(shaving_pct, 2),
        "yolo_only": {"precision": y_p, "recall": y_r, "f1": y_f1, "false_alarm_rate": y_far},
        "fast_slow": {"precision": fs_p, "recall": fs_r, "f1": fs_f1, "false_alarm_rate": fs_far},
    }

    print("\n================ 3,600-Frame End-to-End Fast-Slow Benchmark ================")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if gif_frames:
        gif_path = Path(args.out_gif)
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        gif_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=gif_frames[1:],
            duration=180,
            loop=0,
            optimize=True,
        )
        size_mb = gif_path.stat().st_size / (1024 * 1024)
        print(f"Saved split-screen demo GIF: {gif_path} ({len(gif_frames)} frames, {size_mb:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="/data/jinhao/projects/project2_fast_slow_pipeline/pipeline_gateway/sim_data/pcb_line_3600f.mp4")
    parser.add_argument("--gt-json", default="/data/jinhao/projects/project2_fast_slow_pipeline/pipeline_gateway/sim_data/pcb_line_gt.json")
    parser.add_argument("--yolo-weights", default="/data/jinhao/projects/project2_fast_slow_pipeline/trt_cpp_infer/best_deploy.pt")
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8001/v1/chat/completions")
    parser.add_argument("--vlm-model", default="qwen25-vl-pcb-int4")
    parser.add_argument("--out-json", default="/data/jinhao/projects/project2_fast_slow_pipeline/pipeline_gateway/e2e_benchmark.json")
    parser.add_argument("--out-gif", default="/data/jinhao/projects/project2_fast_slow_pipeline/assets/demo.gif")
    args = parser.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
