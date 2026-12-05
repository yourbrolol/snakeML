"""Native broadcasting and binary element-wise kernels."""

from __future__ import annotations

import operator
from typing import Any, Callable, Tuple

from .._common import (
    array_view,
    as_operand,
    broadcast_shapes,
    coords_from_flat,
    flat_values,
    is_array,
    shape_of,
    size_of,
    source_flat_index,
    wrap_result,
)

__all__ = [
    "add",
    "broadcast",
    "div",
    "elementwise",
    "eq",
    "floordiv",
    "ge",
    "gt",
    "le",
    "lt",
    "mod",
    "mul",
    "ne",
    "pow",
    "sub",
    "truediv",
]


def _promote(value: Any, shape: Tuple[int, ...]) -> Any:
    """Return *value* with a reshaped leading/trailing axis."""
    if not is_array(value):
        return value.reshape(shape)

    old_shape = shape_of(value)
    if old_shape == shape:
        return value
    if not old_shape:
        strides = (1, 1)
    elif len(shape) == 2 and shape[0] == 1:
        stride = value.strides[0]
        strides = (old_shape[0] * stride, stride)
    else:
        stride = value.strides[0]
        strides = (stride, 1)
    return array_view(value, shape, strides)


def broadcast(a: Any, b: Any) -> Tuple[Any, Any, str]:
    """Align operands for matrix-style broadcasting.

    A 1-D left operand becomes a row, a 1-D right operand a column, and 0-D
    operands become ``(1, 1)``.  The returned tag describes how callers should
    project the result back.
    """
    left = as_operand(a)
    right = as_operand(b)
    a_shape = shape_of(left)
    b_shape = shape_of(right)
    a_is_1d = len(a_shape) == 1
    b_is_1d = len(b_shape) == 1

    if a_is_1d:
        left = _promote(left, (1, a_shape[0]))
    elif not a_shape:
        left = _promote(left, (1, 1))

    if b_is_1d:
        right = _promote(right, (b_shape[0], 1))
    elif not b_shape:
        right = _promote(right, (1, 1))

    if a_is_1d and b_is_1d:
        squeeze_type = "scalar"
    elif b_is_1d:
        squeeze_type = "column"
    elif a_is_1d:
        squeeze_type = "row"
    else:
        squeeze_type = "none"
    return left, right, squeeze_type


def elementwise(a: Any, b: Any, op: Callable[[Any, Any], Any]) -> Any:
    """Apply *op* to two operands with NumPy broadcasting."""
    left = as_operand(a)
    right = as_operand(b)
    a_values, a_shape = flat_values(left)
    b_values, b_shape = flat_values(right)
    out_shape = broadcast_shapes(a_shape, b_shape)

    native = is_array(left) or is_array(right)
    prototype = left if is_array(left) else right
    values = []
    for index in range(size_of(out_shape)):
        coords = coords_from_flat(index, out_shape)
        a_value = (
            a_values[source_flat_index(coords, out_shape, a_shape)]
            if a_shape
            else a_values[0]
        )
        b_value = (
            b_values[source_flat_index(coords, out_shape, b_shape)]
            if b_shape
            else b_values[0]
        )
        values.append(op(a_value, b_value))

    return wrap_result(values, out_shape, native=native, prototype=prototype)


def add(a: Any, b: Any) -> Any:
    """Element-wise addition."""
    return elementwise(a, b, operator.add)


def sub(a: Any, b: Any) -> Any:
    """Element-wise subtraction."""
    return elementwise(a, b, operator.sub)


def mul(a: Any, b: Any) -> Any:
    """Element-wise multiplication."""
    return elementwise(a, b, operator.mul)


def div(a: Any, b: Any) -> Any:
    """Element-wise true division."""
    return elementwise(a, b, operator.truediv)


def truediv(a: Any, b: Any) -> Any:
    """Alias for :func:`div`."""
    return div(a, b)


def floordiv(a: Any, b: Any) -> Any:
    """Element-wise floor division."""
    return elementwise(a, b, operator.floordiv)


def pow(a: Any, b: Any) -> Any:
    """Element-wise exponentiation."""
    return elementwise(a, b, operator.pow)


def mod(a: Any, b: Any) -> Any:
    """Element-wise modulo."""
    return elementwise(a, b, operator.mod)


def eq(a: Any, b: Any) -> Any:
    """Element-wise equality."""
    return elementwise(a, b, operator.eq)


def ne(a: Any, b: Any) -> Any:
    """Element-wise inequality."""
    return elementwise(a, b, operator.ne)


def lt(a: Any, b: Any) -> Any:
    """Element-wise less-than comparison."""
    return elementwise(a, b, operator.lt)


def le(a: Any, b: Any) -> Any:
    """Element-wise less-than-or-equal comparison."""
    return elementwise(a, b, operator.le)


def gt(a: Any, b: Any) -> Any:
    """Element-wise greater-than comparison."""
    return elementwise(a, b, operator.gt)


def ge(a: Any, b: Any) -> Any:
    """Element-wise greater-than-or-equal comparison."""
    return elementwise(a, b, operator.ge)
