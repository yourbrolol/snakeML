"""Compatibility entry point for the prototype kernel router.

The implementation now lives in :mod:`snakeml.matlib.ops` and :mod:`snakeml.matlib.router`.
"""

from .ops import *  # noqa: F403
from .ops import __all__
from .router import DEFAULT_KERNEL, direct_route, load_kernel, load_krnl

__all__ = list(__all__) + [
    "DEFAULT_KERNEL",
    "direct_route",
    "load_kernel",
    "load_krnl",
]
