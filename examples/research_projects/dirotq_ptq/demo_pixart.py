"""Run FP16, the prepacked DiRotQ plugin and restored FP16 with the same seed."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from dirotq_plugin import quantized
from PIL import Image
from transformers import T5Tokenizer

from diffusers import PixArtSigmaPipeline


@torch.no_grad()
def main(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = T5Tokenizer.from_pretrained(args.model / "tokenizer", local_files_only=True)
    pipe = PixArtSigmaPipeline.from_pretrained(
        args.model, tokenizer=tokenizer, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.eval().requires_grad_(False)
    pipe.transformer.fuse_qkv_projections()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"prompt": args.prompt, "seed": args.seed, "gpu": torch.cuda.get_device_name(), "rgb_sha256": {}}

    def render(name):
        image = pipe(
            args.prompt,
            height=1024,
            width=1024,
            num_inference_steps=20,
            guidance_scale=4.5,
            clean_caption=False,
            generator=torch.Generator("cpu").manual_seed(args.seed),
            output_type="pt",
        ).images[0]
        if not torch.isfinite(image).all():
            raise ValueError(f"Nonfinite pixels in {name}")
        rgb = (image.permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype("uint8")
        Image.fromarray(rgb).save(args.output / f"{name}.png")
        report["rgb_sha256"][name] = hashlib.sha256(rgb.tobytes()).hexdigest()
        print(name, report["rgb_sha256"][name], flush=True)
        return image

    baseline = render("fp16")
    with quantized(pipe, args.checkpoint) as layers:
        report["down_layers"] = layers
        render("auto")
    torch.testing.assert_close(render("restored"), baseline, rtol=0, atol=0)
    report["restored_exact"] = True
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="A red panda reading a book in a sunlit library")
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
