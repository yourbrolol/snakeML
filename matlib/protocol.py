"""Compatibility alias for the flat public API.

Existing ``structs`` modules import ``matlib.protocol``; the new package keeps
that import path while routing all operations through the device kernels.
"""

from .ops import *  # noqa: F403
from .ops import __all__
