"""Lazy scoring keeps metric models outside the measured generation phase."""

import tempfile
from pathlib import Path

import numpy as np
import torch
from metrics import ImageMetrics
from official_baseline import PROJECT
from official_jaq import PreferenceJAQ


class FewStepMetrics:
    def __init__(self, preference=False):
        self.preference = preference
        self.clip = None
        self.jaq = None
        self.split = None
        self.aq_prompts = []

    def text_features(self, prompts):
        if self.clip is None:
            self.clip = ImageMetrics()
            self.jaq = PreferenceJAQ(PROJECT, "cuda")
        clip_features = self.clip.text_features(prompts)
        self.split = clip_features.shape[1]
        with torch.autocast("cuda"):
            hps_features = self.jaq.hps.encode_text(self.jaq.tokenizer(prompts).cuda(), normalize=True)
        return torch.cat([clip_features, hps_features.float()], dim=1)

    def score(self, images, text_features):
        rows = self.clip.score(images, text_features[:, : self.split])
        pixels = torch.stack([self.jaq.transforms(im) for im in images]).cuda()
        with torch.autocast("cuda"):
            visual = self.jaq.hps.encode_image(pixels, normalize=True)
            scores = (visual @ text_features[:, self.split :].T).diag().tolist()
        for row, hps in zip(rows, scores):
            row["hpsv2_1"] = hps
        return rows

    def calibration_scores(self, images, text_features, prompts):
        rows = self.score(images, text_features)
        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "aqmap.jpg"
            for row, image, prompt in zip(rows, images, prompts):
                image.save(jpg, format="JPEG")
                aq = float(np.mean(self.jaq.aqmap.evaluate_aqmap(str(jpg), prompt)))
                row["aqmap"] = aq
                row["jaq"] = aq + 2 * row["hpsv2_1"]
        return rows

    def lpips(self, reference, image):
        return self.clip.lpips(reference, image)
