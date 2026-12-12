import copy
from pathlib import Path

import pytest
import torch
from calibration import calibrate
from dirotq_plugin import load_transformer, save_transformer
from reference import convert_reference, load_reference


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method", ["rtn", "gptq"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_whole_transformer_calibration_conversion_reload(tmp_path, method, device):
    from diffusers import PixArtTransformer2DModel

    torch.manual_seed(412)
    torch.set_num_threads(2)
    reference = load_reference(ROOT / "work/DiRotQ")
    cfg = reference.rotations.load_model_config("pixart-sigma")
    cfg = copy.deepcopy(cfg)
    cfg["dims"] = {"hidden": 128, "head": 32, "num_heads": 4, "intermediate": 512, "num_layers": 1}
    model = (
        PixArtTransformer2DModel(
            num_attention_heads=4,
            attention_head_dim=32,
            in_channels=4,
            out_channels=8,
            num_layers=1,
            cross_attention_dim=128,
            sample_size=8,
            patch_size=2,
            caption_channels=24,
        )
        .eval()
        .to(device)
    )
    cache = []
    for step in [900, 500, 100]:
        cache.append(
            (
                (),
                {
                    "hidden_states": torch.randn(2, 4, 8, 8, device=device),
                    "encoder_hidden_states": torch.randn(2, 5, 24, device=device),
                    "timestep": torch.tensor([step, step], device=device),
                    "added_cond_kwargs": {"resolution": None, "aspect_ratio": None},
                },
            )
        )
    packed = tmp_path / "packed" if method == "gptq" else None
    calibrate(model, cache, cfg, reference, method=method, packed_output=packed)
    if packed is not None:
        assert (packed / "codes.safetensors").is_file()
    with torch.no_grad():
        expected = model(**cache[0][1]).sample
    converted = convert_reference(model, reference)
    assert len(converted) == 8
    with torch.no_grad():
        actual = model(**cache[0][1]).sample
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    save_transformer(model, tmp_path / "checkpoint", {"test": method})
    restored = load_transformer(tmp_path / "checkpoint", device=device)
    with torch.no_grad():
        reloaded = restored(**cache[0][1]).sample
    torch.testing.assert_close(reloaded, expected, atol=0, rtol=0)
