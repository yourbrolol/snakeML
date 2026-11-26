"""Math kernels for snakeML.

Public functions are flat and device-routed.  They accept native ``Array``
operands and generic ``ArrayLike`` operands; nested lists must be converted to
``Array`` by the caller.
"""

from .ops import *  # noqa: F403
from .ops import __all__
from .router import DEFAULT_KERNEL, direct_route, load_kernel

__all__ = list(__all__) + ["DEFAULT_KERNEL", "direct_route", "load_kernel"]
