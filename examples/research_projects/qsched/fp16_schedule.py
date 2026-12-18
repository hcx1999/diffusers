"""Extend the local schedule validation to SDXL-Turbo's one-step endpoint."""

import math

from schedule import Schedule


class FewStepSchedule(Schedule):
    def __post_init__(self):
        if len(self.sample) != 1:
            return super().__post_init__()
        if len(self.model) != 1 or any(
            not math.isfinite(x) or not 0.8 <= x <= 1.2 for x in (*self.sample, *self.model)
        ):
            raise ValueError("One step requires one finite coefficient per term in [0.8,1.2]")
        if self.timesteps is not None and (
            len(self.timesteps) != 1 or type(self.timesteps[0]) is not int or not 0 <= self.timesteps[0] <= 999
        ):
            raise ValueError("One step requires a single integer training timestep in [0,999]")
