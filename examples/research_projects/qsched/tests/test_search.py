import numpy as np
import pytest
from distribution import empirical_fid
from search import default_timesteps


@pytest.mark.parametrize("steps, expected", [(4, (999, 749, 499, 249)), (3, (999, 666, 332)), (2, (999, 499))])
def test_trailing_timesteps(steps, expected):
    assert default_timesteps(steps) == expected


def test_fid_with_singular_covariance():
    cases = np.arange(24, dtype=float).reshape(4, 6)
    assert empirical_fid(cases, cases) == pytest.approx(0, abs=1e-10)
    assert empirical_fid(cases, cases + 2) == pytest.approx(24)
