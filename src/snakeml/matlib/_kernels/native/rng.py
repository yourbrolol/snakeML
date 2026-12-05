"""Native random scalar generators."""

from __future__ import annotations

import math
import random

__all__ = ["normal"]


def normal(mean: float = 0.0, std: float = 1.0) -> float:
    """Return one Gaussian sample using the Box-Muller transform."""
    u1 = random.random()
    u2 = random.random()
    z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return mean + std * z
