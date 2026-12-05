"""Native linear algebra kernels."""

from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple, Union

from snakeml.debug.errors import ShapeError, ValidationError

from .._common import (
    as_operand,
    coords_from_flat,
    flat_from_coords,
    flat_values,
    is_array,
    permuted_view,
    shape_of,
    size_of,
    wrap_result,
)

__all__ = [
    "cholesky",
    "cross",
    "det",
    "inverse",
    "matmul",
    "matvec",
    "outer",
    "permute",
    "solve",
    "tensordot",
    "transpose",
]


def _result(values: Sequence[Any], shape: Tuple[int, ...], *operands: Any) -> Any:
    """Wrap a result as an Array if any operand was native."""
    native = any(is_array(operand) for operand in operands)
    prototype = next((operand for operand in operands if is_array(operand)), None)
    return wrap_result(values, shape, native=native, prototype=prototype)


def _det_flat(values: Sequence[Any], n: int) -> Any:
    """Recursive determinant of row-major *values*."""
    if n == 0:
        return 0
    if n == 1:
        return values[0]
    if n == 2:
        return values[0] * values[3] - values[1] * values[2]

    determinant = 0
    for column in range(n):
        minor = [
            values[row * n + col]
            for row in range(1, n)
            for col in range(n)
            if col != column
        ]
        determinant += ((-1) ** column) * values[column] * _det_flat(minor, n - 1)
    return determinant


def det(array: Any) -> Any:
    """Determinant of a square matrix."""
    operand = as_operand(array)
    values, shape = flat_values(operand)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ShapeError("determinant is only defined for square matrices")
    return _det_flat(values, shape[0])


def inverse(array: Any) -> Any:
    """Inverse of a 2x2 matrix."""
    operand = as_operand(array)
    values, shape = flat_values(operand)
    if shape != (2, 2):
        raise ShapeError("inverse is only implemented for 2x2 arrays")

    a, b, c, d = values
    determinant = a * d - b * c
    if determinant == 0:
        raise ShapeError("matrix is singular")
    return _result(
        [d / determinant, -b / determinant, -c / determinant, a / determinant],
        (2, 2),
        operand,
    )


def cross(a: Any, b: Any) -> Any:
    """Cross product of two 3-D vectors."""
    left, right = as_operand(a), as_operand(b)
    a_values, a_shape = flat_values(left)
    b_values, b_shape = flat_values(right)
    if a_shape != (3,) or b_shape != (3,):
        raise ShapeError("cross product is only defined for 3D vectors")
    return _result(
        [
            a_values[1] * b_values[2] - a_values[2] * b_values[1],
            a_values[2] * b_values[0] - a_values[0] * b_values[2],
            a_values[0] * b_values[1] - a_values[1] * b_values[0],
        ],
        (3,),
        left,
        right,
    )


def solve(a: Any, b: Any) -> Any:
    """Solve ``Ax = b`` for a 2x2 matrix and 1-D right-hand side."""
    left, right = as_operand(a), as_operand(b)
    a_values, a_shape = flat_values(left)
    b_values, b_shape = flat_values(right)
    if a_shape != (2, 2):
        raise ShapeError("solve is only implemented for 2x2 arrays")

    a11, a12, a21, a22 = a_values
    determinant = a11 * a22 - a12 * a21
    if determinant == 0:
        raise ShapeError("matrix is singular")
    if len(b_shape) != 1 or len(b_values) < 2:
        raise ShapeError("solve currently only supports a 1D right-hand side")

    return _result(
        [
            (a22 * b_values[0] - a12 * b_values[1]) / determinant,
            (-a21 * b_values[0] + a11 * b_values[1]) / determinant,
        ],
        (2,),
        left,
        right,
    )


def transpose(array: Any) -> Any:
    """Transpose a 2-D array, returning a Buffer view for native Arrays."""
    operand = as_operand(array)
    shape = shape_of(operand)
    if len(shape) != 2:
        raise ShapeError("transpose is only defined for 2D arrays")

    view = permuted_view(operand, (1, 0))
    if view is not None:
        return view

    values, shape = flat_values(operand)
    rows, cols = shape
    return wrap_result(
        [values[row * cols + col] for col in range(cols) for row in range(rows)],
        (cols, rows),
        native=False,
    )


def permute(array: Any, axes: Sequence[int]) -> Any:
    """Permute the dimensions of an N-D array."""
    operand = as_operand(array)
    shape = shape_of(operand)
    axes = tuple(axes)
    ndim = len(shape)

    if len(axes) != ndim:
        raise ShapeError(f"permute axes must have length {ndim}, got {len(axes)}")
    if sorted(axes) != list(range(ndim)):
        raise ShapeError(f"permute axes must be a permutation of 0..{ndim - 1}")

    view = permuted_view(operand, axes)
    if view is not None:
        return view

    values, shape = flat_values(operand)
    new_shape = tuple(shape[axis] for axis in axes)
    result: List[Any] = []
    for out_index in range(size_of(new_shape)):
        out_coords = coords_from_flat(out_index, new_shape)
        in_coords = [0] * ndim
        for out_axis, old_axis in enumerate(axes):
            in_coords[old_axis] = out_coords[out_axis]
        result.append(values[flat_from_coords(in_coords, shape)])
    return wrap_result(result, new_shape, native=False)


def tensordot(
    a: Any,
    b: Any,
    axes: Union[int, Tuple[Sequence[int], Sequence[int]]] = 2,
) -> Any:
    """Contract two tensors over the requested axes."""
    left, right = as_operand(a), as_operand(b)
    a_values, a_shape = flat_values(left)
    b_values, b_shape = flat_values(right)
    a_ndim, b_ndim = len(a_shape), len(b_shape)

    axes_a: List[int]
    axes_b: List[int]
    if isinstance(axes, int):
        if axes < 0:
            raise ValidationError("axes must be >= 0")
        axes_a = list(range(a_ndim - axes, a_ndim))
        axes_b = list(range(axes))
    else:
        axes_a, axes_b = list(axes[0]), list(axes[1])

    axes_a = [axis % a_ndim for axis in axes_a]
    axes_b = [axis % b_ndim for axis in axes_b]
    if len(axes_a) != len(axes_b):
        raise ShapeError("Axes lengths differ.")

    free_a = [axis for axis in range(a_ndim) if axis not in axes_a]
    free_b = [axis for axis in range(b_ndim) if axis not in axes_b]
    out_shape = tuple(a_shape[axis] for axis in free_a) + tuple(
        b_shape[axis] for axis in free_b
    )
    contract_shape = tuple(a_shape[axis] for axis in axes_a)

    def contract(a_coords: List[int], b_coords: List[int]) -> Any:
        total = 0
        for contract_index in range(size_of(contract_shape)):
            position = coords_from_flat(contract_index, contract_shape)
            for axis, value in zip(axes_a, position):
                a_coords[axis] = value
            for axis, value in zip(axes_b, position):
                b_coords[axis] = value
            total += (
                a_values[flat_from_coords(a_coords, a_shape)]
                * b_values[flat_from_coords(b_coords, b_shape)]
            )
        return total

    if not out_shape:
        return contract([0] * a_ndim, [0] * b_ndim)

    result = []
    for out_index in range(size_of(out_shape)):
        out_coords = coords_from_flat(out_index, out_shape)
        a_free = out_coords[: len(free_a)]
        b_free = out_coords[len(free_a) :]
        a_coords, b_coords = [0] * a_ndim, [0] * b_ndim
        for axis, value in zip(free_a, a_free):
            a_coords[axis] = value
        for axis, value in zip(free_b, b_free):
            b_coords[axis] = value
        result.append(contract(a_coords, b_coords))
    return _result(result, out_shape, left, right)


def matvec(a: Any, b: Any) -> Any:
    """Matrix-vector product."""
    left, right = as_operand(a), as_operand(b)
    a_values, a_shape = flat_values(left)
    b_values, b_shape = flat_values(right)
    if len(a_shape) != 2 or len(b_shape) != 1 or a_shape[1] != b_shape[0]:
        raise ShapeError(f"Shapes {a_shape} and {b_shape} not aligned.")

    rows, cols = a_shape
    return _result(
        [
            sum(a_values[row * cols + col] * b_values[col] for col in range(cols))
            for row in range(rows)
        ],
        (rows,),
        left,
        right,
    )


def matmul(a: Any, b: Any) -> Any:
    """Matrix multiplication and vector/scalar dot products for ranks 0-2."""
    left, right = as_operand(a), as_operand(b)
    a_values, a_shape = flat_values(left)
    b_values, b_shape = flat_values(right)

    if not a_shape and not b_shape:
        return a_values[0] * b_values[0]
    if not b_shape:
        return _result((value * b_values[0] for value in a_values), a_shape, left)
    if not a_shape:
        return _result((value * a_values[0] for value in b_values), b_shape, right)

    if len(a_shape) == 1 and len(b_shape) == 1:
        return sum(x * y for x, y in zip(a_values, b_values))

    if len(a_shape) == 1 and len(b_shape) == 2:
        rows, cols = b_shape
        return _result(
            [
                sum(
                    a_values[row] * b_values[row * cols + col]
                    for row in range(min(len(a_values), rows))
                )
                for col in range(cols)
            ],
            (cols,),
            left,
            right,
        )

    if len(a_shape) == 2 and len(b_shape) == 1:
        rows, cols = a_shape
        return _result(
            [
                sum(
                    a_values[row * cols + col] * b_values[col]
                    for col in range(min(cols, len(b_values)))
                )
                for row in range(rows)
            ],
            (rows,),
            left,
            right,
        )

    if len(a_shape) == 2 and len(b_shape) == 2:
        rows, inner = a_shape
        inner_b, cols = b_shape
        if inner != inner_b:
            raise ShapeError(f"Matrix shapes not aligned: {inner} != {inner_b}")
        return _result(
            [
                sum(
                    a_values[row * inner + k] * b_values[k * cols + col]
                    for k in range(inner)
                )
                for row in range(rows)
                for col in range(cols)
            ],
            (rows, cols),
            left,
            right,
        )

    raise ShapeError(f"matmul is not implemented for shapes {a_shape} and {b_shape}")


def outer(a: Any, b: Any) -> Any:
    """Outer product of two flattened operands."""
    left, right = as_operand(a), as_operand(b)
    a_values, _ = flat_values(left)
    b_values, _ = flat_values(right)
    return _result(
        [x * y for x in a_values for y in b_values],
        (len(a_values), len(b_values)),
        left,
        right,
    )


def cholesky(array: Any) -> Any:
    """Cholesky decomposition of a 2x2 positive-definite matrix."""
    operand = as_operand(array)
    values, shape = flat_values(operand)
    if shape != (2, 2):
        raise ShapeError("cholesky is only implemented for 2x2 arrays")

    a11, _, a21, a22 = values
    if a11 <= 0 or (a22 - a21**2 / a11) <= 0:
        raise ShapeError("matrix is not positive-definite")

    l11 = math.sqrt(a11)
    l21 = a21 / l11
    l22 = math.sqrt(a22 - l21**2)
    return _result([l11, 0, l21, l22], (2, 2), operand)
