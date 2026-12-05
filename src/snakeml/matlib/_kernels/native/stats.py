"""Native reduction kernels."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Optional, Tuple, Union

from snakeml.debug.errors import ValidationError

from .._common import (
    as_operand,
    flat_values,
    is_array,
    iter_indices,
    read_at,
    shape_of,
    wrap_result,
)

__all__ = [
    "argmax",
    "argmax_axis",
    "argmin",
    "argmin_axis",
    "count_nonzero",
    "count_nonzero_axis",
    "max",
    "max_axis",
    "mean",
    "mean_axis",
    "min",
    "min_axis",
    "norm",
    "norm_axis",
    "prod",
    "prod_axis",
    "std",
    "sum",
    "sum_axis",
    "variance",
    "variance_axis",
]


def _values(array: Any) -> list[Any]:
    """Return the logical values of an Array or ArrayLike operand."""
    return flat_values(as_operand(array))[0]


def _require_nonempty(values: list[Any], op: str) -> None:
    if not values:
        raise ValidationError(f"{op} of empty array")


def _sum_values(values: Iterable[Any]) -> Any:
    total = 0
    for value in values:
        total += value
    return total


def _mean_values(values: Iterable[Any]) -> float:
    materialized = list(values)
    _require_nonempty(materialized, "mean")
    return _sum_values(materialized) / len(materialized)


def _variance_values(values: Iterable[Any]) -> float:
    materialized = list(values)
    _require_nonempty(materialized, "variance")
    average = _mean_values(materialized)
    return _sum_values((value - average) ** 2 for value in materialized) / len(
        materialized
    )


def _std_values(values: Iterable[Any]) -> float:
    return math.sqrt(_variance_values(values))


def _max_values(values: Iterable[Any]) -> Any:
    materialized = list(values)
    _require_nonempty(materialized, "max")
    result = materialized[0]
    for value in materialized[1:]:
        if value > result:
            result = value
    return result


def _min_values(values: Iterable[Any]) -> Any:
    materialized = list(values)
    _require_nonempty(materialized, "min")
    result = materialized[0]
    for value in materialized[1:]:
        if value < result:
            result = value
    return result


def _prod_values(values: Iterable[Any]) -> Any:
    result = 1
    for value in values:
        result *= value
    return result


def _argmax_values(values: Iterable[Any]) -> int:
    materialized = list(values)
    _require_nonempty(materialized, "argmax")
    best_index, best_value = 0, materialized[0]
    for index, value in enumerate(materialized[1:], start=1):
        if value > best_value:
            best_index, best_value = index, value
    return best_index


def _argmin_values(values: Iterable[Any]) -> int:
    materialized = list(values)
    _require_nonempty(materialized, "argmin")
    best_index, best_value = 0, materialized[0]
    for index, value in enumerate(materialized[1:], start=1):
        if value < best_value:
            best_index, best_value = index, value
    return best_index


def _count_nonzero_values(values: Iterable[Any]) -> int:
    count = 0
    for value in values:
        if value != 0:
            count += 1
    return count


def _norm_values(values: Iterable[Any]) -> float:
    return math.sqrt(_sum_values(value * value for value in values))


def sum(array: Any) -> Any:
    """Return the sum of every element."""
    return _sum_values(_values(array))


def mean(array: Any) -> float:
    """Return the arithmetic mean of every element."""
    return _mean_values(_values(array))


def variance(array: Any) -> float:
    """Return the population variance of every element."""
    return _variance_values(_values(array))


def std(array: Any) -> float:
    """Return the population standard deviation of every element."""
    return _std_values(_values(array))


def max(array: Any) -> Any:
    """Return the largest element."""
    return _max_values(_values(array))


def min(array: Any) -> Any:
    """Return the smallest element."""
    return _min_values(_values(array))


def prod(array: Any) -> Any:
    """Return the product of every element."""
    return _prod_values(_values(array))


def argmax(array: Any) -> int:
    """Return the flat index of the first maximum value."""
    return _argmax_values(_values(array))


def argmin(array: Any) -> int:
    """Return the flat index of the first minimum value."""
    return _argmin_values(_values(array))


def count_nonzero(array: Any) -> int:
    """Count non-zero elements."""
    return _count_nonzero_values(_values(array))


def norm(array: Any) -> float:
    """Return the L2 norm of every element."""
    return _norm_values(_values(array))


def _reduce_axis(
    array: Any,
    axis: int,
    reduce_fn: Callable[[list[Any]], Any],
    keepdims: bool = False,
) -> Any:
    """Reduce one axis, reading coordinates through the appropriate branch."""
    operand = as_operand(array)
    shape = shape_of(operand)
    ndim = len(shape)
    if ndim == 0:
        return reduce_fn(flat_values(operand)[0])

    axis %= ndim
    if keepdims:
        out_shape = tuple(1 if i == axis else dim for i, dim in enumerate(shape))
    else:
        out_shape = tuple(dim for i, dim in enumerate(shape) if i != axis)

    if not out_shape:
        return reduce_fn(flat_values(operand)[0])

    out_values = []
    for out_coords in iter_indices(out_shape):
        collected = []
        for position in range(shape[axis]):
            if keepdims:
                in_coords = list(out_coords)
                in_coords[axis] = position
            else:
                in_coords = list(out_coords)
                in_coords.insert(axis, position)
            collected.append(read_at(operand, in_coords))
        out_values.append(reduce_fn(collected))

    return wrap_result(
        out_values, out_shape, native=is_array(operand), prototype=operand
    )


def sum_axis(
    array: Any,
    axis: Optional[Union[int, Tuple[int, ...]]] = None,
    keepdims: bool = False,
) -> Any:
    """Sum along an axis, a tuple of axes, or every axis when ``axis`` is None."""
    if axis is None:
        shape = shape_of(as_operand(array))
        result = array
        for position in reversed(range(len(shape))):
            result = _reduce_axis(result, position, _sum_values, keepdims=keepdims)
        return result
    if isinstance(axis, tuple):
        result = array
        for position in sorted(axis, reverse=True):
            result = _reduce_axis(result, position, _sum_values, keepdims=keepdims)
        return result
    return _reduce_axis(array, axis, _sum_values, keepdims=keepdims)


def mean_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Mean along one axis."""
    return _reduce_axis(array, axis, _mean_values, keepdims=keepdims)


def variance_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Population variance along one axis."""
    return _reduce_axis(array, axis, _variance_values, keepdims=keepdims)


def max_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Maximum along one axis."""
    return _reduce_axis(array, axis, _max_values, keepdims=keepdims)


def min_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Minimum along one axis."""
    return _reduce_axis(array, axis, _min_values, keepdims=keepdims)


def prod_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Product along one axis."""
    return _reduce_axis(array, axis, _prod_values, keepdims=keepdims)


def argmax_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Flat argmax along one axis."""
    return _reduce_axis(array, axis, _argmax_values, keepdims=keepdims)


def argmin_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Flat argmin along one axis."""
    return _reduce_axis(array, axis, _argmin_values, keepdims=keepdims)


def count_nonzero_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """Non-zero count along one axis."""
    return _reduce_axis(array, axis, _count_nonzero_values, keepdims=keepdims)


def norm_axis(array: Any, axis: int, keepdims: bool = False) -> Any:
    """L2 norm along one axis."""
    return _reduce_axis(array, axis, _norm_values, keepdims=keepdims)
