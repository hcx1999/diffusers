import torch
from fbc_rescue import FBCRequest, StaticBlocks

from diffusers import SD3Transformer2DModel


def test_split_fbc_exact_misses_and_real_batch_boundary():
    torch.manual_seed(42)
    model = SD3Transformer2DModel(
        sample_size=4,
        patch_size=2,
        in_channels=4,
        out_channels=4,
        num_layers=3,
        attention_head_dim=4,
        num_attention_heads=2,
        joint_attention_dim=8,
        caption_projection_dim=8,
        pooled_projection_dim=8,
        pos_embed_max_size=4,
    ).eval()
    blocks = StaticBlocks(model, compile_graphs=False)
    request = FBCRequest(blocks, 0.08)
    feed = {
        "hidden_states": torch.randn(2, 4, 4, 4),
        "encoder_hidden_states": torch.randn(2, 3, 8),
        "pooled_projections": torch.randn(2, 8),
        "timestep": torch.full((2,), 700.0),
        "return_dict": False,
    }
    sliced = {k: v[-1:] if torch.is_tensor(v) else v for k, v in feed.items()}
    with torch.no_grad():
        expected = model(**feed)[0]
        torch.testing.assert_close(request(**feed)[0], expected)
        torch.testing.assert_close(request(**feed)[0], expected)
        torch.testing.assert_close(request(**sliced)[0], model(**sliced)[0])
    assert request.batches == [2, 2, 1]
    assert request.hits == [False, True, False]
