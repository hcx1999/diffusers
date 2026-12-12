"""Generate on two visible A100s. Default to full FP16 with no cross-step reuse."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from dirotq_plugin import ParallelDenoiser, deploy
from transformers import T5Tokenizer

from diffusers import PixArtSigmaPipeline, PixArtTransformer2DModel


@torch.no_grad()
def main(args):
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Select two idle CUDA devices with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = T5Tokenizer.from_pretrained(args.model / "tokenizer", local_files_only=True)
    pipe = PixArtSigmaPipeline.from_pretrained(
        args.model, tokenizer=tokenizer, torch_dtype=torch.float16, local_files_only=True
    ).to("cuda:0")
    pipe.set_progress_bar_config(disable=True)
    other = PixArtTransformer2DModel.from_pretrained(
        args.model / "transformer", torch_dtype=torch.float16, local_files_only=True
    ).to("cuda:1")
    models = [pipe, SimpleNamespace(transformer=other)]
    for i, replica in enumerate(models):
        with torch.cuda.device(i):
            replica.transformer.fuse_qkv_projections()
            replica.transformer.eval().requires_grad_(False)
            if args.checkpoint:
                deploy(replica, args.checkpoint)
    steps = (4, 6, 8, 10, 12, 14, 16) if args.reuse else ()
    runner = ParallelDenoiser(models, graph=True, reuse_steps=steps)
    args.output.mkdir(parents=True, exist_ok=True)
    for i, prompt in enumerate(args.prompt):
        for device in range(2):
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with runner.active():
            image = pipe(
                prompt,
                height=1024,
                width=1024,
                num_inference_steps=20,
                guidance_scale=4.5,
                clean_caption=False,
                generator=torch.Generator("cpu").manual_seed(args.seed),
                output_type="pt",
            ).images[0]
        for device in range(2):
            torch.cuda.synchronize(device)
        print(i, "first call" if i == 0 else "warm", round(time.perf_counter() - start, 4), flush=True)
        if not torch.isfinite(image).all():
            raise RuntimeError("Nonfinite output")
        pipe.image_processor.numpy_to_pil(image.permute(1, 2, 0).float().cpu().numpy())[0].save(
            args.output / f"{i}.png"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--seed", type=int, default=1150577285)
    parser.add_argument("--prompt", nargs="+", default=["A white Havanese dog in sunglasses riding a motorcycle "])
    main(parser.parse_args())
