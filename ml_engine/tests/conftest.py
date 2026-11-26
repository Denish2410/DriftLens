import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def normal_pair(rng):
    """Two independent samples from N(0, 1)."""
    return rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)


@pytest.fixture
def shifted_pair(rng):
    """Reference N(0, 1) vs current N(0.5, 1)."""
    return rng.normal(0, 1, 2000), rng.normal(0.5, 1, 2000)


@pytest.fixture
def mixed_frames(rng):
    n = 1500
    ref = pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "income": rng.lognormal(10, 0.5, n),
            "plan": rng.choice(["basic", "pro", "team"], n, p=[0.6, 0.3, 0.1]),
        }
    )
    cur = pd.DataFrame(
        {
            "age": rng.normal(40, 10, n),
            "income": rng.lognormal(10.4, 0.5, n),
            "plan": rng.choice(["basic", "pro", "team"], n, p=[0.3, 0.3, 0.4]),
        }
    )
    return ref, cur
