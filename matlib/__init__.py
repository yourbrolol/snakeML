"""Math kernel library for snakeML.

Public functions are routed to an implementation for the operand type.
Nested lists use :mod:`matlib._list`, Array instances use
:mod:`matlib._array`, and representation-independent helpers live in
:mod:`matlib._gen`.

Note: re-exported names such as ``abs``, ``sum``, ``min`` and ``max``
intentionally shadow their builtins within this module.
"""

from .protocol import *  # noqa: F403
from .protocol import __all__

__all__ = list(__all__)
