"""Finite-sample FID on selected MJHQ reference images using pytorch-fid's encoder."""

import numpy as np
import torch
from PIL import Image
from pytorch_fid.inception import InceptionV3
from runtime import guard
from torchvision.transforms.functional import pil_to_tensor


def empirical_fid(x, y):
    """Exact Gaussian FID via low-rank sample factors, avoiding singular 2048² roots."""
    if len(x) <= 1 or len(y) <= 1:
        raise ValueError("FID needs at least two images per group")
    x, y = x.astype(np.float64), y.astype(np.float64)
    a, b = x.mean(0), y.mean(0)
    x = (x - a) / np.sqrt(len(x) - 1)
    y = (y - b) / np.sqrt(len(y) - 1)
    cross = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    return max(0.0, float(((a - b) ** 2).sum() + (x * x).sum() + (y * y).sum() - 2 * cross))


def features(model, paths, deadline):
    rows = []
    for i in range(0, len(paths), 16):
        deadline()
        guard()
        tensors = []
        for path in paths[i : i + 16]:
            with Image.open(path) as img:
                tensors.append(pil_to_tensor(img.convert("RGB")))
        batch = torch.stack(tensors).cuda().float() / 255
        rows.append(model(batch)[0].flatten(1).cpu().numpy())
    return np.concatenate(rows)


def score_stage(results, paths, cases, out, deadline):
    reference = [paths / f"{c['id']}.jpg" for c in cases]
    if missing := [str(p) for p in reference if not p.is_file()]:
        raise FileNotFoundError(f"Missing {len(missing)} exact MJHQ reference images, first: {missing[0]}")
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval().cuda()
    real = features(inception, reference, deadline)
    np.save(out / "mjhq_inception_2048.npy", real)
    for name, row in results.items():
        act = features(inception, [out / "images" / name / f"{c['id']}.png" for c in cases], deadline)
        np.save(out / f"{name}_inception_2048.npy", act)
        row["fid_subset"] = empirical_fid(real, act)
        row["fid_reference_count"] = len(reference)
