"""Q-Sched's Euler ancestral preconditioning, using the Diffusers solver."""

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from diffusers import EulerAncestralDiscreteScheduler


@dataclass(frozen=True)
class Schedule:
    sample: tuple
    model: tuple
    timesteps: tuple | None = None

    def __post_init__(self):
        n = len(self.sample)
        if n not in (2, 3, 4) or len(self.model) != n:
            raise ValueError("Expected matching two-, three- or four-step coefficients")
        if any(not math.isfinite(v) or not 0.8 <= v <= 1.2 for v in (*self.sample, *self.model)):
            raise ValueError("Coefficients must be finite and in [0.8, 1.2]")
        ts = self.timesteps
        if ts is not None and (
            len(ts) != n
            or ts[0] != 999
            or any(not isinstance(t, int) or not 0 <= t <= 999 for t in ts)
            or any(a <= b for a, b in zip(ts, ts[1:]))
        ):
            raise ValueError("Timesteps must start at 999 and strictly decrease in [0,999]")

    @classmethod
    def ones(cls, steps, timesteps=None):
        return cls((1.0,) * steps, (1.0,) * steps, timesteps)

    @classmethod
    def linear(cls, parameters, steps):
        s0, s1, m0, m1 = parameters
        return cls(tuple(np.linspace(s0, s1, steps)), tuple(np.linspace(m0, m1, steps)))

    def to_dict(self):
        return asdict(self)


class QSAncestralScheduler(EulerAncestralDiscreteScheduler):
    program = None

    def set_timesteps(self, num_inference_steps, device=None):
        super().set_timesteps(num_inference_steps, device=device)
        if self.program is None:
            return
        if len(self.program.sample) != num_inference_steps:
            raise ValueError("Step count does not match schedule")
        if self.program.timesteps is not None:
            ts = np.asarray(self.program.timesteps, dtype=np.float32)
            training_sigmas = ((1 - self.alphas_cumprod) / self.alphas_cumprod).sqrt().numpy()
            sigmas = np.interp(ts, np.arange(len(training_sigmas)), training_sigmas)
            self.timesteps = torch.from_numpy(ts).to(device)
            self.sigmas = torch.from_numpy(np.r_[sigmas, 0].astype(np.float32))

    def step(self, model_output, timestep, sample, generator=None, return_dict=True):
        if self.program is not None:
            i = self.step_index
            if i is None:
                self._init_step_index(timestep)
                i = self.step_index
            cx, ce = self.program.sample[i], self.program.model[i]
            if cx != 1:
                sample = sample.float() * cx
            if ce != 1:
                model_output = model_output * ce
        return super().step(model_output, timestep, sample, generator=generator, return_dict=return_dict)
