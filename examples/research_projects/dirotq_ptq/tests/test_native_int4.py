import importlib.util
from pathlib import Path

import pytest
import torch
from dirotq_plugin.runtime import DiRotQLinear
from native_int4 import PackedW4A4Probe, load_packer


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("nunchaku") is None,
    reason="Requires the native CUDA backend",
)
@pytest.mark.parametrize("per_head", [False, True])
def test_native_asymmetric_groups_and_high_precision_tail(per_head):
    torch.manual_seed(17)
    device = "cuda"
    rows, outputs = 257, 128
    heads, width, high = (16, 72, 9) if per_head else (1, 128, 64)
    inputs = heads * width
    group = 63 if per_head else 64
    groups = heads
    codes = torch.randint(-8, 8, (outputs, groups * group), device=device, dtype=torch.int8)
    scales = torch.rand(outputs, groups, device=device) * 0.01 + 0.001
    low_weight = (codes.float() * scales.repeat_interleave(group, dim=1)).half()
    tail_weight = torch.randn(outputs, heads * high, device=device, dtype=torch.float16) * 0.05
    linear = torch.nn.Linear(inputs, outputs, device=device, dtype=torch.float16)
    with torch.no_grad():
        linear.weight.copy_(
            torch.cat(
                (low_weight.reshape(outputs, heads, group), tail_weight.reshape(outputs, heads, high)), dim=-1
            ).reshape(outputs, inputs)
        )
    if per_head:
        rotation = torch.linalg.qr(torch.randn(heads, width, width, device=device)).Q.half()
    else:
        rotation = torch.linalg.qr(torch.randn(inputs, inputs, device=device)).Q.half()
    layer = DiRotQLinear(linear, rotation, high_channels=high)
    packer = load_packer(Path(__file__).resolve().parents[1] / "work/DiRotQ")
    native = PackedW4A4Probe(layer, codes, scales, {"group_size": group}, packer)
    x = torch.randn(rows, inputs, device=device, dtype=torch.float16)
    x[0].zero_()
    with torch.no_grad():
        expected, actual = layer(x).float(), native(x).float()
        original_prepared = native.prepare(x)
        native.fused_activation = True
        fused_prepared = native.prepare(x)
        for original_tensor, fused_tensor in zip(original_prepared[:-1], fused_prepared[:-1]):
            torch.testing.assert_close(original_tensor, fused_tensor, atol=0, rtol=0)
        torch.testing.assert_close(native(x).float(), actual, atol=0, rtol=0)
    relative_rmse = ((expected - actual).square().mean() / expected.square().mean()).sqrt().item()
    assert torch.isfinite(actual).all()
    assert relative_rmse < 0.01
