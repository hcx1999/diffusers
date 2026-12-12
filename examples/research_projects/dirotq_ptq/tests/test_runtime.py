import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from dirotq_plugin import DiRotQLinear, load_transformer, save_transformer
from dirotq_plugin.runtime import quantize_activation
from reference import convert_reference, load_reference
from torch import nn


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def author():
    return load_reference(ROOT / "work/DiRotQ")


@pytest.mark.parametrize("kind", ["dense", "heads", "none", "w4a16"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_reference_forward(author, kind, dtype, device):
    torch.manual_seed(51)
    linear = nn.Linear(64, 17).to(device=device, dtype=dtype)
    wrapper = author.quant.ActQuantWrapper(linear)
    if kind == "dense":
        wrapper.rotation = torch.linalg.qr(torch.randn(64, 64))[0]
        high, group = 16, 16
    elif kind == "heads":
        wrapper.rotation_per_head = torch.linalg.qr(torch.randn(4, 16, 16))[0]
        wrapper.num_heads, wrapper.head_dim = 4, 16
        high, group = 3, 16
    else:
        high, group = 0, 16
    wrapper.quantizer.configure(bits=16 if kind == "w4a16" else 4, groupsize=group, sym=False, high_bits_length=high)
    reference_model = nn.Sequential(wrapper)
    author.quant.rtn_quantize_weights(reference_model, bits=4, groupsize=16)
    author.fast.preconvert_rotations_to_device(reference_model, device, dtype)
    plugin_model = copy.deepcopy(reference_model)
    convert_reference(plugin_model, author)
    for shape in [(2, 11, 64), (1, 7, 64)]:
        x = torch.randn(shape).to(device=device, dtype=dtype)
        expected = author.fast._fused_forward_fast(wrapper, x)
        actual = plugin_model(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_high_precision_tail_and_padding():
    x = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1000.0, -999.0]]])
    y = quantize_activation(x, 4, 4, 2)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y[..., -2:], x[..., -2:], atol=0, rtol=0)
    assert (y[..., :4] == 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("mixed_buffer_dtype", [False, True])
def test_save_reload_real_diffusers_model(tmp_path, dtype, mixed_buffer_dtype):
    from diffusers import PixArtTransformer2DModel

    torch.manual_seed(6)
    model = (
        PixArtTransformer2DModel(
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=4,
            out_channels=8,
            num_layers=1,
            cross_attention_dim=16,
            sample_size=8,
            patch_size=2,
            caption_channels=24,
        )
        .eval()
        .to(dtype)
    )
    if mixed_buffer_dtype:
        model.pos_embed.pos_embed = model.pos_embed.pos_embed.float() + 0.000123
    layer = model.transformer_blocks[0].attn1.to_q
    rotation = torch.linalg.qr(torch.randn(16, 16))[0]
    with torch.no_grad():
        layer.weight.copy_(layer.weight @ rotation.to(dtype))
    model.transformer_blocks[0].attn1.to_q = DiRotQLinear(layer, rotation, group_size=4, high_channels=4)
    args = {
        "hidden_states": torch.randn(1, 4, 8, 8).to(dtype),
        "encoder_hidden_states": torch.randn(1, 5, 24).to(dtype),
        "timestep": torch.tensor([300]),
        "added_cond_kwargs": {"resolution": None, "aspect_ratio": None},
    }
    with torch.no_grad():
        before = model(**args).sample
    checkpoint = tmp_path / "checkpoint"
    manifest = save_transformer(model, checkpoint, {"purpose": "tiny architecture serialization test"})
    restored = load_transformer(checkpoint)
    assert restored.pos_embed.pos_embed.dtype == model.pos_embed.pos_embed.dtype
    torch.testing.assert_close(restored.pos_embed.pos_embed, model.pos_embed.pos_embed, rtol=0, atol=0)
    with torch.no_grad():
        after = restored(**args).sample
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert manifest["packed_low_bit"] is False
    assert manifest["layers"]["transformer_blocks.0.attn1.to_q"]["actual_high_activation_fraction"] == 0.25
    if dtype == torch.float16:
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from dirotq_plugin import load_transformer; "
                "load_transformer(sys.argv[1]); assert 'utils.quant_utils' not in sys.modules",
                str(checkpoint),
            ],
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
    data = json.loads((checkpoint / "dirotq.json").read_text())
    data["layers"]["transformer_blocks.0.attn1.to_q"]["in_features"] = 17
    (checkpoint / "dirotq.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="shape mismatch"):
        load_transformer(checkpoint)
