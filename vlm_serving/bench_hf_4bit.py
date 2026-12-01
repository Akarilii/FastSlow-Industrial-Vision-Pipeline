import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration


def main():
    model_dir = "/data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged"
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(model_dir, min_pixels=64 * 28 * 28, max_pixels=256 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        quantization_config=bnb_cfg,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.eval()

    imgs = sorted(
        Path("/data/jinhao/projects/project2_fast_slow_pipeline/vlm_serving/pcb_roi_data/images").glob("*.jpg")
    )[:10]
    prompt = (
        "Product category: PCB circuit board ROI.\n"
        "Valid defect_category values: [none, falsecopper, missinghole, mousebite, opencircuit, pinhole, scratch, shortcircuit, spur].\n"
        "Inspect this industrial PCB close-up ROI and determine whether it is normal or anomalous. "
        'Return ONLY a valid JSON object matching {"is_anomalous": bool, "defect_category": str, "location": str, "reasoning": str}.'
    )

    def run_one(p: Path):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{p}"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = processor(text=[txt], images=[Image.open(p).convert("RGB")], return_tensors="pt").to("cuda:0")
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.generate(**inp, max_new_tokens=1, do_sample=False)
            torch.cuda.synchronize()
            ttft = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            out = model.generate(**inp, max_new_tokens=96, do_sample=False)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t1
        return ttft, int(out.shape[1] - inp.input_ids.shape[1]), sec

    run_one(imgs[0])  # warmup
    ttfts, toks, secs = [], [], []
    for i in range(8):
        t, n, s = run_one(imgs[i])
        ttfts.append(t)
        toks.append(n)
        secs.append(s)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    print(
        f"[HF Transformers 4-bit NF4 c=1] Avg TTFT={np.mean(ttfts):.1f} ms | "
        f"TPS={sum(toks)/sum(secs):.1f} tok/s | Peak Torch VRAM={peak_gb:.2f} GB"
    )


if __name__ == "__main__":
    main()
