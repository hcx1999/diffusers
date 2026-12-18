import torch
from p0_sd3 import GuidanceReuse


def test_reuse_uses_conditional_batch_and_scale_minus_one():
    batches = []

    def model(**kwargs):
        latents = kwargs["hidden_states"]
        batches.append(len(latents))
        return (latents,)

    call = GuidanceReuse(model, interval=3, prefix=2, steps=6, scale=7.0)

    def invoke(uncond, cond):
        value = torch.tensor([[uncond], [cond]], dtype=torch.float16)
        return call(
            hidden_states=value,
            timestep=torch.tensor([1, 1]),
            encoder_hidden_states=value,
            pooled_projections=value,
            return_dict=False,
        )[0]

    invoke(1, 4)
    invoke(2, 5)
    output = invoke(0, 6)
    assert torch.equal(output, torch.full((2, 1), 24, dtype=torch.float16))
    invoke(0, 7)
    invoke(4, 8)
    invoke(5, 9)
    assert batches == [2, 2, 1, 1, 2, 2]
    assert call.batches == batches
