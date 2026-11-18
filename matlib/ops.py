import importlib
from functools import wraps
from types import ModuleType

device = "cpu"


_loaded: dict[str, ModuleType] = {}


# NEXT: add batch saving and processing


def _load_kernel(name: str):
    # WARN: might add significant overhead, reference to matlib_old for kernel loading logic.
    # NOTE: a unix-only supported path, consider using Path.
    return importlib.import_module(f".kernels.{name}", __package__)


def route(func, *, default: str = device):
    def decorator(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            if _loaded.get(default):
                kernel = _loaded[default]
            else:
                kernel = _load_kernel(default)
                _loaded[default] = kernel
            return function(kernel, *args, **kwargs)

        return wrapper

    if func is None:
        return decorator
    return decorator(func)


@route
def add(kernel, *args, **kwargs):
    return kernel.add(*args, **kwargs)
