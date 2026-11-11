"""Public math functions routed to an implementation by operand type."""

from __future__ import annotations

from typing import Any

from .router import route


@route
def broadcast(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.broadcast(*args, **kwargs)


@route
def elementwise(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.elementwise(*args, **kwargs)


@route
def cholesky(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.cholesky(*args, **kwargs)


@route
def cross(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.cross(*args, **kwargs)


@route
def det(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.det(*args, **kwargs)


@route
def inverse(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.inverse(*args, **kwargs)


@route
def matmul(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.matmul(*args, **kwargs)


@route
def matvec(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.matvec(*args, **kwargs)


@route
def outer(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.outer(*args, **kwargs)


@route
def permute(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.permute(*args, **kwargs)


@route
def solve(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.solve(*args, **kwargs)


@route
def tensordot(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.tensordot(*args, **kwargs)


@route
def transpose(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.transpose(*args, **kwargs)


@route
def concatenate(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.concatenate(*args, **kwargs)


@route
def flip(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.flip(*args, **kwargs)


@route
def split(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.split(*args, **kwargs)


@route
def stack(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.stack(*args, **kwargs)


@route
def unbind(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.unbind(*args, **kwargs)


@route
def abs(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.abs(*args, **kwargs)


@route
def acos(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.acos(*args, **kwargs)


@route
def asin(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.asin(*args, **kwargs)


@route
def atan(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.atan(*args, **kwargs)


@route
def cos(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.cos(*args, **kwargs)


@route
def cosh(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.cosh(*args, **kwargs)


@route
def exp(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.exp(*args, **kwargs)


@route
def log(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.log(*args, **kwargs)


@route
def sin(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.sin(*args, **kwargs)


@route
def sinh(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.sinh(*args, **kwargs)


@route
def sqrt(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.sqrt(*args, **kwargs)


@route
def tan(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.tan(*args, **kwargs)


@route
def tanh(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.tanh(*args, **kwargs)


@route
def log2(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.log2(*args, **kwargs)


@route
def log10(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.log10(*args, **kwargs)


@route
def square(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.square(*args, **kwargs)


@route
def floor(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.floor(*args, **kwargs)


@route
def ceil(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.ceil(*args, **kwargs)


@route
def round(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.round(*args, **kwargs)


@route
def clip(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.clip(*args, **kwargs)


@route
def sign(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.sign(*args, **kwargs)


@route(default="_gen")
def normal(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.normal(*args, **kwargs)


@route
def max(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.max(*args, **kwargs)


@route
def max_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.max_axis(*args, **kwargs)


@route
def mean(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.mean(*args, **kwargs)


@route
def mean_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.mean_axis(*args, **kwargs)


@route
def std(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.std(*args, **kwargs)


@route
def sum(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.sum(*args, **kwargs)


@route
def sum_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.sum_axis(*args, **kwargs)


@route
def variance(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.variance(*args, **kwargs)


@route
def variance_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.variance_axis(*args, **kwargs)


@route
def min(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.min(*args, **kwargs)


@route
def min_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.min_axis(*args, **kwargs)


@route
def prod(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.prod(*args, **kwargs)


@route
def prod_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.prod_axis(*args, **kwargs)


@route
def argmax(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.argmax(*args, **kwargs)


@route
def argmax_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.argmax_axis(*args, **kwargs)


@route
def argmin(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.argmin(*args, **kwargs)


@route
def argmin_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.argmin_axis(*args, **kwargs)


@route
def count_nonzero(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.count_nonzero(*args, **kwargs)


@route
def count_nonzero_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.count_nonzero_axis(*args, **kwargs)


@route
def norm(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.norm(*args, **kwargs)


@route
def norm_axis(module: Any, *args: Any, **kwargs: Any) -> Any:
    return module.norm_axis(*args, **kwargs)


__all__ = [
    "abs",
    "acos",
    "argmax",
    "argmax_axis",
    "argmin",
    "argmin_axis",
    "asin",
    "atan",
    "broadcast",
    "ceil",
    "cholesky",
    "clip",
    "concatenate",
    "cos",
    "cosh",
    "count_nonzero",
    "count_nonzero_axis",
    "cross",
    "det",
    "elementwise",
    "exp",
    "flip",
    "floor",
    "inverse",
    "log",
    "log2",
    "log10",
    "matmul",
    "matvec",
    "max",
    "max_axis",
    "mean",
    "mean_axis",
    "min",
    "min_axis",
    "norm",
    "norm_axis",
    "normal",
    "outer",
    "prod",
    "prod_axis",
    "permute",
    "round",
    "sign",
    "sin",
    "sinh",
    "solve",
    "split",
    "sqrt",
    "square",
    "stack",
    "std",
    "sum",
    "sum_axis",
    "tan",
    "tanh",
    "tensordot",
    "transpose",
    "unbind",
    "variance",
    "variance_axis",
]
