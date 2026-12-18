"""Shared metric definitions and validation of fully saved paired generations."""

import hashlib
import json
from pathlib import Path

from PIL import Image


CLIP_ID = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


def read_quality_pairs(path):
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    if meta["status"] != "complete" or not meta.get("save_all_images"):
        raise ValueError("Require a complete run with all images retained")
    cases = {(c["id"], c["seed"]): c for c in meta["cases"]}
    expected = {(key[0], key[1], g) for key in cases for g in ("A", "B")}
    rows = [json.loads(line) for line in (path / "records.jsonl").read_text().splitlines()]
    found = {(r["id"], r["seed"], r["group"]) for r in rows}
    if len(cases) != len(meta["cases"]) or found != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicate quality pairs")
    keyed = {}
    for row in rows:
        key = (row["id"], row["seed"])
        if row["prompt"] != cases[key]["prompt"]:
            raise ValueError("Prompt text differs from paired case")
        if not row.get("image"):
            raise ValueError("Image path is missing")
        with Image.open(path / row["image"]) as im:
            image = im.convert("RGB")
            if image.size != (meta["config"]["width"], meta["config"]["height"]):
                raise ValueError("Image size differs from generation config")
            if hashlib.sha256(image.tobytes()).hexdigest() != row["pixel_sha256"]:
                raise ValueError("Saved image pixel hash changed")
        keyed[row["id"], row["seed"], row["group"]] = row
    return meta, [(keyed[key[0], key[1], "A"], keyed[key[0], key[1], "B"]) for key in cases]


def score_pair(clip, processor, perceptual, ia, ib, prompt, device):
    import torch
    from torchvision.transforms.functional import pil_to_tensor

    if ia.size != ib.size:
        raise ValueError("Paired image resolutions differ")
    with torch.inference_mode():
        inputs = processor(
            text=[prompt] * 2, images=[ia, ib], padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(device)
        outputs = clip(**inputs)
        similarities = (outputs.image_embeds * outputs.text_embeds).sum(dim=-1)
        clip_scores = (100 * similarities).clamp(min=0).cpu().tolist()
        ta = pil_to_tensor(ia).unsqueeze(0).float().to(device) / 127.5 - 1
        tb = pil_to_tensor(ib).unsqueeze(0).float().to(device) / 127.5 - 1
        distance = perceptual(ta, tb).item()
        tokens = len(processor.tokenizer(prompt, truncation=False)["input_ids"])
    return {
        "clipscore_fp16": clip_scores[0],
        "clipscore_fp8": clip_scores[1],
        "lpips_fp8_vs_fp16": distance,
        "clip_text_truncated": tokens > 77,
    }
