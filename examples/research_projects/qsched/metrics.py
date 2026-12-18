"""CLIP-based JAQ for tuning, plus paired LPIPS for held-out evaluation."""

import torch
from PIL import Image, ImageDraw
from quality_metrics import CLIP_ID, CLIP_REVISION
from torchvision.transforms.functional import pil_to_tensor
from transformers import CLIPModel, CLIPProcessor


class ImageMetrics:
    def __init__(self, device="cuda"):
        self.device = device
        self.clip = (
            CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION, local_files_only=True).eval().to(self.device)
        )
        self.processor = CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION, local_files_only=True)
        self.perceptual = None
        self.anchors = self.text_features(["Good photo.", "Bad photo."])

    def text_features(self, prompts):
        inputs = self.processor(text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(
            self.device
        )
        features = self.clip.get_text_features(**inputs)
        return torch.nn.functional.normalize(features.pooler_output.float(), dim=-1)

    def score(self, images, text_features):
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        features = self.clip.get_image_features(**inputs)
        vectors = torch.nn.functional.normalize(features.pooler_output.float(), dim=-1)
        clip = (100 * (vectors * text_features).sum(-1)).clamp(min=0)
        iqa = (100 * vectors @ self.anchors.T).softmax(-1)[:, 0]
        jaq = clip / 100 + 2 * iqa
        return [
            {"clipscore": c, "clip_iqa": q, "jaq": j} for c, q, j in zip(clip.tolist(), iqa.tolist(), jaq.tolist())
        ]

    def lpips(self, reference, image):
        if self.perceptual is None:
            import lpips

            self.perceptual = lpips.LPIPS(net="alex", version="0.1").eval().to(self.device)
        a, b = (pil_to_tensor(x).unsqueeze(0).to(self.device).float() / 127.5 - 1 for x in (reference, image))
        return self.perceptual(a, b).item()


def panel(images, output):
    width = min(256, images[0][1].width)
    sheet = Image.new("RGB", (width * len(images), width + 30), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate(images):
        thumbnail = image.copy()
        thumbnail.thumbnail((width, width))
        draw.text((i * width + 5, 7), label, fill="black")
        sheet.paste(thumbnail, (i * width, 30))
    sheet.save(output)
