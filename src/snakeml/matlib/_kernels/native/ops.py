"""Native element-wise unary kernels."""

from __future__ import annotations

import builtins
import math
from typing import Any, Callable, Optional

from snakeml.debug.errors import ValidationError

from .._common import as_operand, flat_values, is_array, wrap_result

__all__ = [
    "abs",
    "acos",
    "asin",
    "atan",
    "ceil",
    "clip",
    "cos",
    "cosh",
    "exp",
    "floor",
    "log",
    "log2",
    "log10",
    "round",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "square",
    "tan",
    "tanh",
]


def _apply_unary(array: Any, fn: Callable[[Any], Any]) -> Any:
    """Apply *fn* to every logical element of an Array or ArrayLike."""
    operand = as_operand(array)
    values, shape = flat_values(operand)
    return wrap_result(
        (fn(value) for value in values),
        shape,
        native=is_array(operand),
        prototype=operand,
    )


def acos(array: Any) -> Any:
    """Element-wise arccosine."""
    return _apply_unary(array, math.acos)


def asin(array: Any) -> Any:
    """Element-wise arcsine."""
    return _apply_unary(array, math.asin)


def atan(array: Any) -> Any:
    """Element-wise arctangent."""
    return _apply_unary(array, math.atan)


def abs(array: Any) -> Any:
    """Element-wise absolute value."""
    return _apply_unary(array, lambda x: x if x >= 0 else -x)


def ceil(array: Any) -> Any:
    """Element-wise ceiling."""
    return _apply_unary(array, math.ceil)


def clip(
    array: Any,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> Any:
    """Clamp every element into ``[min_value, max_value]``."""

    def _clip(value: Any) -> Any:
        if min_value is not None:
            value = max(value, min_value)
        if max_value is not None:
            value = min(value, max_value)
        return value

    return _apply_unary(array, _clip)


def cos(array: Any) -> Any:
    """Element-wise cosine."""
    return _apply_unary(array, math.cos)


def cosh(array: Any) -> Any:
    """Element-wise hyperbolic cosine."""
    return _apply_unary(array, math.cosh)


def exp(array: Any) -> Any:
    """Element-wise natural exponential."""
    return _apply_unary(array, math.exp)


def floor(array: Any) -> Any:
    """Element-wise floor."""
    return _apply_unary(array, math.floor)


def log(array: Any) -> Any:
    """Element-wise natural logarithm; rejects non-positive values."""

    def _safe_log(value: Any) -> Any:
        if value <= 0:
            raise ValidationError(f"log requires positive values, got {value}")
        return math.log(value)

    return _apply_unary(array, _safe_log)


def log2(array: Any) -> Any:
    """Element-wise logarithm base 2."""
    return _apply_unary(array, math.log2)


def log10(array: Any) -> Any:
    """Element-wise logarithm base 10."""
    return _apply_unary(array, math.log10)


def round(array: Any, ndigits: Optional[int] = None) -> Any:
    """Element-wise rounding, half-to-even."""
    return _apply_unary(
        array,
        lambda value: builtins.round(value, ndigits)
        if ndigits is not None
        else builtins.round(value),
    )


def sign(array: Any) -> Any:
    """Element-wise sign: ``1``, ``-1`` or ``0``."""
    return _apply_unary(array, lambda x: 1 if x > 0 else -1 if x < 0 else 0)


def sin(array: Any) -> Any:
    """Element-wise sine."""
    return _apply_unary(array, math.sin)


def sinh(array: Any) -> Any:
    """Element-wise hyperbolic sine."""
    return _apply_unary(array, math.sinh)


def sqrt(array: Any) -> Any:
    """Element-wise square root; rejects negative values."""

    def _safe_sqrt(value: Any) -> Any:
        if value < 0:
            raise ValidationError(f"sqrt requires non-negative values, got {value}")
        return math.sqrt(value)

    return _apply_unary(array, _safe_sqrt)


def square(array: Any) -> Any:
    """Element-wise square."""
    return _apply_unary(array, lambda x: x * x)


def tan(array: Any) -> Any:
    """Element-wise tangent."""
    return _apply_unary(array, math.tan)


def tanh(array: Any) -> Any:
    """Element-wise hyperbolic tangent."""
    return _apply_unary(array, math.tanh)
