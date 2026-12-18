import importlib.util
from pathlib import Path

import pytest
import torch
from schedule import QSAncestralScheduler, Schedule

from diffusers import EulerAncestralDiscreteScheduler


def test_neutral_step_is_bitwise_equal():
    base = EulerAncestralDiscreteScheduler(timestep_spacing="trailing")
    adapted = QSAncestralScheduler.from_config(base.config)
    adapted.program = Schedule.ones(4)
    base.set_timesteps(4)
    adapted.set_timesteps(4)
    x = torch.randn(1, 4, 8, 8, dtype=torch.float16)
    eps = torch.randn_like(x)
    for t in base.timesteps:
        base.scale_model_input(x, t)
        adapted.scale_model_input(x, t)
        a = base.step(eps, t, x, generator=torch.Generator().manual_seed(19)).prev_sample
        b = adapted.step(eps, t, x, generator=torch.Generator().manual_seed(19)).prev_sample
        assert torch.equal(a, b)
        x = a


def test_matches_released_non_neutral_update():
    path = (
        Path(__file__).resolve().parents[5]
        / "references/q-sched/src/sdxl_turbo/scheduling_euler_ancestral_discrete.py"
    )
    if not path.exists():
        pytest.skip("Optional upstream checkout unavailable")
    spec = importlib.util.spec_from_file_location("official_euler", path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    base = upstream.EulerAncestralDiscreteScheduler(timestep_spacing="trailing")
    adapted = QSAncestralScheduler(timestep_spacing="trailing")
    p = Schedule.linear([0.9, 1.09, 1.06, 0.94], 4)
    adapted.program = p
    base.sample_coeff = torch.tensor(p.sample)
    base.model_coeff = torch.tensor(p.model)
    base.set_timesteps(4)
    adapted.set_timesteps(4)
    x = torch.randn(1, 4, 8, 8, dtype=torch.float16)
    for t in base.timesteps:
        eps = torch.randn_like(x)
        base.scale_model_input(x, t)
        adapted.scale_model_input(x, t)
        a = base.step(eps, t, x, generator=torch.Generator().manual_seed(19)).prev_sample
        b = adapted.step(eps, t, x, generator=torch.Generator().manual_seed(19)).prev_sample
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        x = a


def test_custom_timesteps_are_ordered_and_change_sigmas():
    s = QSAncestralScheduler(timestep_spacing="trailing")
    s.program = Schedule.ones(3, (999, 620, 280))
    s.set_timesteps(3)
    assert s.timesteps.tolist() == [999, 620, 280]
    assert s.sigmas.shape == (4,)
    assert s.sigmas[-1] == 0
    assert torch.all(s.sigmas[:-1] > s.sigmas[1:])
    with pytest.raises(ValueError):
        Schedule.ones(3, (999, 620, 620))
