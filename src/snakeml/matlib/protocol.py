"""Compatibility alias for the flat public API.

Existing ``snakeml.structs`` modules import ``snakeml.matlib.protocol``; the new package keeps
that import path while routing all operations through the device kernels.
"""

from .ops import *  # noqa: F403
from .ops import __all__
