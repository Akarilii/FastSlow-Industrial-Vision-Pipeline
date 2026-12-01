import argparse
from pathlib import Path
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.transformers import oneshot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=str,
        default="/data/jinhao/models/Qwen2.5-VL-3B-PCB-Merged",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/data/jinhao/models/Qwen2.5-VL-3B-Industrial-W4A16",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[W4A16] Loading FP16 model on CPU: {args.model_dir}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_dir,
        torch_dtype=torch.float16,
        device_map="cpu",
    )
    processor = AutoProcessor.from_pretrained(args.model_dir)

    # Engineering iron rule for VLMs:
    # Quantize ONLY the LLM Language Model linear layers to W4A16 (4-bit weights, FP16 activations),
    # while strictly protecting the vision encoder (ViT + PatchMerger Aligner) and lm_head in FP16.
    recipe = QuantizationModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["re:.*visual.*", "lm_head"],
    )

    print("[W4A16] Applying llmcompressor W4A16 quantization (ViT + PatchMerger protected in FP16) ...")
    oneshot(model=model, recipe=recipe)

    print(f"[W4A16] Saving compressed W4A16 model to: {out_dir}")
    model.save_pretrained(out_dir, save_compressed=True)
    processor.save_pretrained(out_dir)

    total_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[W4A16] Done! Total quantized model size: {total_mb:.1f} MB ({total_mb/1024:.2f} GB)")


if __name__ == "__main__":
    main()
