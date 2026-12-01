import argparse
import asyncio
import base64
import json
import time
from pathlib import Path
import aiohttp
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

PROMPT_TEXT = (
    "Product category: PCB circuit board ROI.\n"
    "Valid defect_category values: [none, falsecopper, missinghole, mousebite, opencircuit, pinhole, scratch, shortcircuit, spur].\n"
    "Inspect this industrial PCB close-up ROI and determine whether it is normal or anomalous. "
    "Return ONLY a valid JSON object matching "
    '{"is_anomalous": bool, "defect_category": str, "location": str, "reasoning": str}.'
)


def encode_image_b64(img_path: Path) -> str:
    return base64.b64encode(img_path.read_bytes()).decode("utf-8")


async def send_vllm_stream_request(session: aiohttp.ClientSession, url: str, model: str, b64_img: str):
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    {"type": "text", "text": PROMPT_TEXT},
                ],
            }
        ],
        "max_tokens": 96,
        "temperature": 0.0,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft_ms = None
    out_tokens = 0
    async with session.post(url, json=payload) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                delta = chunk["choices"][0].get("delta", {})
                if delta.get("content"):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    out_tokens += 1
            except Exception:
                pass
    total_s = time.perf_counter() - t0
    return ttft_ms or (total_s * 1000.0), max(out_tokens, 1), total_s


async def bench_vllm_concurrency(url: str, model: str, b64_imgs: list, concurrency: int, total_reqs: int):
    sem = asyncio.Semaphore(concurrency)
    results = []

    async def worker(i: int, session: aiohttp.ClientSession):
        async with sem:
            res = await send_vllm_stream_request(session, url, model, b64_imgs[i % len(b64_imgs)])
            results.append(res)

    timeout = aiohttp.ClientTimeout(total=180)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Warmup
        await send_vllm_stream_request(session, url, model, b64_imgs[0])
        t_start = time.perf_counter()
        tasks = [asyncio.create_task(worker(i, session)) for i in range(total_reqs)]
        await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t_start

    ttfts = [r[0] for r in results]
    total_tokens = sum(r[1] for r in results)
    tps = total_tokens / max(wall_s, 1e-6)
    print(
        f"  [c={concurrency}] reqs={total_reqs:2d} | Avg TTFT={np.mean(ttfts):6.1f} ms "
        f"| P95 TTFT={np.percentile(ttfts, 95):6.1f} ms | Total TPS={tps:6.1f} tok/s | Wall={wall_s:.2f}s"
    )
    return {"concurrency": concurrency, "avg_ttft_ms": round(float(np.mean(ttfts)), 1), "tps": round(float(tps), 1)}


def bench_hf_transformers(model_dir: str, img_paths: list, num_reqs: int = 8):
    print(f"=== Benchmarking HuggingFace Transformers FP16 ({model_dir}) ===")
    processor = AutoProcessor.from_pretrained(model_dir, min_pixels=64 * 28 * 28, max_pixels=256 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}
    )
    model.eval()

    def run_one(p: Path):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{p}"},
                    {"type": "text", "text": PROMPT_TEXT},
                ],
            }
        ]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[text], images=[Image.open(p).convert("RGB")], return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            # Measure TTFT (1 token) + full generation
            _ = model.generate(**inp, max_new_tokens=1, do_sample=False)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            out = model.generate(**inp, max_new_tokens=96, do_sample=False)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t1
        new_toks = out.shape[1] - inp.input_ids.shape[1]
        return ttft_ms, new_toks, gen_s

    # Warmup
    run_one(img_paths[0])
    ttfts, toks, secs = [], [], []
    for i in range(num_reqs):
        ttft, nt, gs = run_one(img_paths[i % len(img_paths)])
        ttfts.append(ttft)
        toks.append(nt)
        secs.append(gs)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    tps = sum(toks) / max(sum(secs), 1e-6)
    print(f"  [HF c=1] Avg TTFT={np.mean(ttfts):6.1f} ms | TPS={tps:6.1f} tok/s | Peak Torch VRAM={peak_gb:.2f} GB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["vllm", "hf"], required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8001/v1/chat/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--img-dir",
        default="/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_data/images",
    )
    parser.add_argument("--concurrencies", default="1,4,8")
    parser.add_argument("--reqs-per-level", type=int, default=16)
    args = parser.parse_args()

    img_paths = sorted([p for p in Path(args.img_dir).iterdir() if p.suffix.lower() in {".jpg", ".png"}])[:20]
    if args.mode == "hf":
        bench_hf_transformers(args.model, img_paths, num_reqs=8)
    else:
        b64_imgs = [encode_image_b64(p) for p in img_paths]
        print(f"=== Benchmarking vLLM ({args.model}) @ {args.url} ===")
        for c in [int(x) for x in args.concurrencies.split(",")]:
            asyncio.run(bench_vllm_concurrency(args.url, args.model, b64_imgs, c, max(c * 2, args.reqs_per_level)))


if __name__ == "__main__":
    main()
