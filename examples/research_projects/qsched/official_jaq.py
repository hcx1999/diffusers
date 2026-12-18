"""Paper SDXL-Turbo objective built from the released AQ-MAP and HPSv2 code."""

import importlib.util
import os
from pathlib import Path

import clip
import numpy as np
import spacy
import torch
from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer


HPS_REVISION = "697403c78157020a1ae59d23f111aa58ced35b0a"


class PreferenceJAQ:
    def __init__(self, project, device):
        from huggingface_hub import hf_hub_download

        self.device = device
        self.aq_checkpoint = project / "cache" / "qsched-official-assets" / "ViT-B-16.pt"
        if not self.aq_checkpoint.is_file():
            raise FileNotFoundError(self.aq_checkpoint)
        os.environ["NLTK_DATA"] = str(project / "cache" / "qsched-official-assets" / "nltk")
        path = project / "references" / "q-sched" / "src" / "metrics" / "aqmap.py"
        spec = importlib.util.spec_from_file_location("qsched_release_aqmap", path)
        self.aqmap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.aqmap)
        self.aqmap._device = device
        assets = str(self.aq_checkpoint.parent)
        self.aqmap._model, self.aqmap._preprocessor = clip.load("CS-ViT-B/16", device=device, download_root=assets)
        self.aqmap._model.eval()
        self.aqmap._nlp = spacy.load("en_core_web_sm")
        self.hps_checkpoint = Path(
            hf_hub_download("xswu/HPSv2", "HPS_v2.1_compressed.pt", revision=HPS_REVISION, local_files_only=True)
        )
        # The HPS checkpoint supplies the full state; check strictly before use.
        self.hps, _, self.transforms = create_model_and_transforms(
            "ViT-H-14",
            pretrained=None,
            precision="amp",
            device=device,
            output_dict=True,
            light_augmentation=True,
            aug_cfg={},
            with_score_predictor=False,
            with_region_predictor=False,
        )
        checkpoint = torch.load(self.hps_checkpoint, map_location="cpu", weights_only=True)
        self.hps.load_state_dict(checkpoint["state_dict"], strict=True)
        self.hps.eval()
        self.tokenizer = get_tokenizer("ViT-H-14")

    @torch.no_grad()
    def score(self, image, prompt, jpg_path):
        # The public search code uses a JPEG when evaluating AQ-MAP.
        image.save(jpg_path, format="JPEG")
        aq = float(np.mean(self.aqmap.evaluate_aqmap(str(jpg_path), prompt)))
        pixels = self.transforms(image).unsqueeze(0).to(self.device)
        text = self.tokenizer([prompt]).to(self.device)
        with torch.autocast("cuda", enabled=self.device == "cuda"):
            output = self.hps(pixels, text)
            hps = (output["image_features"] @ output["text_features"].T).item()
        return {"aqmap": aq, "hpsv2_1": hps, "jaq": aq + 2 * hps}
