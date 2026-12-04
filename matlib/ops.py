"""Flat public math API.

Each function is routed to the selected device kernel on every call.  The
kernel's implementation decides how to complete the operation for native
``Array`` operands and for generic ``ArrayLike`` operands.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

from .router import direct_route

__all__ = [
    "abs",
    "acos",
    "add",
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
    "div",
    "elementwise",
    "eq",
    "exp",
    "flip",
    "floor",
    "floordiv",
    "ge",
    "gt",
    "inverse",
    "le",
    "lt",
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
    "mod",
    "mul",
    "ne",
    "normal",
    "norm",
    "norm_axis",
    "outer",
    "permute",
    "pow",
    "prod",
    "prod_axis",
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
    "sub",
    "sum",
    "sum_axis",
    "tan",
    "tanh",
    "tensordot",
    "transpose",
    "truediv",
    "unbind",
    "variance",
    "variance_axis",
]


@direct_route
def abs(a: Any) -> Any:
    """Element-wise absolute value."""


@direct_route
def acos(a: Any) -> Any:
    """Element-wise arccosine."""


@direct_route
def add(a: Any, b: Any) -> Any:
    """Element-wise addition."""


@direct_route
def sub(a: Any, b: Any) -> Any:
    """Element-wise subtraction."""


@direct_route
def mul(a: Any, b: Any) -> Any:
    """Element-wise multiplication."""


@direct_route
def div(a: Any, b: Any) -> Any:
    """Element-wise true division."""


@direct_route
def truediv(a: Any, b: Any) -> Any:
    """Alias for :func:`div`."""


@direct_route
def floordiv(a: Any, b: Any) -> Any:
    """Element-wise floor division."""


@direct_route
def pow(a: Any, b: Any) -> Any:
    """Element-wise exponentiation."""


@direct_route
def mod(a: Any, b: Any) -> Any:
    """Element-wise modulo."""


@direct_route
def eq(a: Any, b: Any) -> Any:
    """Element-wise equality."""


@direct_route
def ne(a: Any, b: Any) -> Any:
    """Element-wise inequality."""


@direct_route
def lt(a: Any, b: Any) -> Any:
    """Element-wise less-than comparison."""


@direct_route
def le(a: Any, b: Any) -> Any:
    """Element-wise less-than-or-equal comparison."""


@direct_route
def gt(a: Any, b: Any) -> Any:
    """Element-wise greater-than comparison."""


@direct_route
def ge(a: Any, b: Any) -> Any:
    """Element-wise greater-than-or-equal comparison."""


@direct_route
def argmax(a: Any) -> Any:
    """Flat index of the maximum value."""


@direct_route
def argmax_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Argmax along one axis."""


@direct_route
def argmin(a: Any) -> Any:
    """Flat index of the minimum value."""


@direct_route
def argmin_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Argmin along one axis."""


@direct_route
def asin(a: Any) -> Any:
    """Element-wise arcsine."""


@direct_route
def atan(a: Any) -> Any:
    """Element-wise arctangent."""


@direct_route
def broadcast(a: Any, b: Any) -> Tuple[Any, Any, str]:
    """Align two operands for matrix-style broadcasting."""


@direct_route
def ceil(a: Any) -> Any:
    """Element-wise ceiling."""


@direct_route
def cholesky(a: Any) -> Any:
    """Cholesky decomposition of a 2x2 positive-definite matrix."""


@direct_route
def clip(
    a: Any,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> Any:
    """Clamp elements into ``[min_value, max_value]``."""


@direct_route
def concatenate(arrays: Any, axis: int = 0) -> Any:
    """Join arrays along an existing axis."""


@direct_route
def cos(a: Any) -> Any:
    """Element-wise cosine."""


@direct_route
def cosh(a: Any) -> Any:
    """Element-wise hyperbolic cosine."""


@direct_route
def count_nonzero(a: Any) -> Any:
    """Count non-zero elements."""


@direct_route
def count_nonzero_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Count non-zero elements along one axis."""


@direct_route
def cross(a: Any, b: Any) -> Any:
    """Cross product of two 3-D vectors."""


@direct_route
def det(a: Any) -> Any:
    """Determinant of a square matrix."""


@direct_route
def elementwise(a: Any, b: Any, op: Callable[[Any, Any], Any]) -> Any:
    """Apply *op* element-wise with broadcasting."""


@direct_route
def exp(a: Any) -> Any:
    """Element-wise natural exponential."""


@direct_route
def flip(a: Any, axis: int) -> Any:
    """Reverse an axis."""


@direct_route
def floor(a: Any) -> Any:
    """Element-wise floor."""


@direct_route
def inverse(a: Any) -> Any:
    """Inverse of a 2x2 matrix."""


@direct_route
def log(a: Any) -> Any:
    """Element-wise natural logarithm."""


@direct_route
def log2(a: Any) -> Any:
    """Element-wise logarithm base 2."""


@direct_route
def log10(a: Any) -> Any:
    """Element-wise logarithm base 10."""


@direct_route
def matmul(a: Any, b: Any) -> Any:
    """Matrix/vector/scalar product."""


@direct_route
def matvec(a: Any, b: Any) -> Any:
    """Matrix-vector product."""


@direct_route
def max(a: Any) -> Any:
    """Largest element."""


@direct_route
def max_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Maximum along one axis."""


@direct_route
def mean(a: Any) -> Any:
    """Arithmetic mean of every element."""


@direct_route
def mean_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Mean along one axis."""


@direct_route
def min(a: Any) -> Any:
    """Smallest element."""


@direct_route
def min_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Minimum along one axis."""


@direct_route
def normal(mean: float = 0.0, std: float = 1.0) -> float:
    """Generate one Gaussian random scalar."""


@direct_route
def norm(a: Any) -> Any:
    """L2 norm of every element."""


@direct_route
def norm_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """L2 norm along one axis."""


@direct_route
def outer(a: Any, b: Any) -> Any:
    """Outer product of two flattened operands."""


@direct_route
def permute(a: Any, axes: Any) -> Any:
    """Permute the dimensions of an N-D array."""


@direct_route
def prod(a: Any) -> Any:
    """Product of every element."""


@direct_route
def prod_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Product along one axis."""


@direct_route
def round(a: Any, ndigits: Optional[int] = None) -> Any:
    """Element-wise rounding, half-to-even."""


@direct_route
def sign(a: Any) -> Any:
    """Element-wise sign."""


@direct_route
def sin(a: Any) -> Any:
    """Element-wise sine."""


@direct_route
def sinh(a: Any) -> Any:
    """Element-wise hyperbolic sine."""


@direct_route
def solve(a: Any, b: Any) -> Any:
    """Solve ``Ax = b`` for a 2x2 matrix."""


@direct_route
def split(a: Any, indices_or_sections: Union[int, Any], axis: int = 0) -> Any:
    """Split an array along an axis."""


@direct_route
def sqrt(a: Any) -> Any:
    """Element-wise square root."""


@direct_route
def square(a: Any) -> Any:
    """Element-wise square."""


@direct_route
def stack(arrays: Any, axis: int = 0) -> Any:
    """Join arrays along a new axis."""


@direct_route
def std(a: Any) -> Any:
    """Population standard deviation of every element."""


@direct_route
def sum(a: Any) -> Any:
    """Sum of every element."""


@direct_route
def sum_axis(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    """Sum along an axis, a tuple of axes, or every axis."""


@direct_route
def tan(a: Any) -> Any:
    """Element-wise tangent."""


@direct_route
def tanh(a: Any) -> Any:
    """Element-wise hyperbolic tangent."""


@direct_route
def tensordot(a: Any, b: Any, axes: Any = 2) -> Any:
    """Contract two tensors over the requested axes."""


@direct_route
def transpose(a: Any) -> Any:
    """Transpose a 2-D array."""


@direct_route
def unbind(a: Any, axis: int = 0) -> Any:
    """Remove an axis by returning every slice along it."""


@direct_route
def variance(a: Any) -> Any:
    """Population variance of every element."""


@direct_route
def variance_axis(a: Any, axis: int, keepdims: bool = False) -> Any:
    """Population variance along one axis."""
