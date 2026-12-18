import pytest
import torch
from fp16_schedule import FewStepSchedule
from schedule import QSAncestralScheduler

from diffusers import EulerAncestralDiscreteScheduler


def test_neutral_one_step_matches_original_with_common_noise():
    original = EulerAncestralDiscreteScheduler(timestep_spacing="trailing")
    adapted = QSAncestralScheduler.from_config(original.config)
    adapted.program = FewStepSchedule.ones(1)
    original.set_timesteps(1)
    adapted.set_timesteps(1)
    x = torch.ones((1, 4, 2, 2), dtype=torch.float16)
    eps = torch.full_like(x, 0.125)
    output = []
    for scheduler in (original, adapted):
        t = scheduler.timesteps[0]
        scheduler.scale_model_input(x, t)
        output.append(scheduler.step(eps, t, x, generator=torch.Generator().manual_seed(42)).prev_sample)
    assert torch.equal(*output)


def test_one_step_time_can_move_but_multistep_starts_at_999():
    adapted = QSAncestralScheduler(timestep_spacing="trailing")
    adapted.program = FewStepSchedule.ones(1, (950,))
    adapted.set_timesteps(1)
    assert adapted.timesteps.tolist() == [950]
    assert adapted.sigmas[-1] == 0
    with pytest.raises(ValueError):
        FewStepSchedule.ones(2, (950, 450))
