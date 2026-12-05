"""Device-only dispatch for matlib's flat public functions."""

from __future__ import annotations

from functools import lru_cache, wraps
from importlib import import_module
from types import ModuleType
from typing import Any, Callable, TypeVar

DEFAULT_KERNEL = "native"
_KERNELS = {"native"}


@lru_cache(maxsize=None)
def load_kernel(name: str) -> ModuleType:
    """Import and cache one device kernel module."""
    if name not in _KERNELS:
        raise ValueError(f"unknown kernel {name!r}; available: {sorted(_KERNELS)}")
    return import_module(f"._kernels.{name}", __package__)


# Kept as an alias for the prototype spelling used in local development.
load_krnl = load_kernel


_F = TypeVar("_F", bound=Callable[..., Any])


def direct_route(func: _F) -> _F:
    """Route a public function to the kernel named by its ``kernel`` keyword.

    The device is read on every call, so changing the default or passing a
    different ``kernel`` never rebinds an already-imported public function.
    """

    @wraps(func)
    def wrapper(*args: Any, kernel: str = DEFAULT_KERNEL, **kwargs: Any) -> Any:
        module = load_kernel(kernel)
        return getattr(module, func.__name__)(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


__all__ = ["DEFAULT_KERNEL", "direct_route", "load_kernel", "load_krnl"]
