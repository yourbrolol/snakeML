"""Shared access helpers for the two kernel branches.

Every kernel works on either a Buffer-backed :class:`~snakeml.structs.Array` or a
generic ``ArrayLike``.  These helpers are the only place where that distinction
is made for reads, result construction and views; the individual kernels keep
their mathematical logic representation-independent.
"""

from __future__ import annotations

from itertools import product
from typing import Any, Iterable, Iterator, Optional, Sequence, Tuple

from snakeml.structs import Array, ArrayLike
from snakeml.structs.array.buffer import Buffer

Shape = Tuple[int, ...]


def is_array(value: Any) -> bool:
    """Return whether *value* is a native Buffer-backed Array."""
    return isinstance(value, Array)


def is_array_like(value: Any) -> bool:
    """Return whether *value* satisfies the public ArrayLike protocol."""
    return isinstance(value, ArrayLike)


def as_operand(value: Any, *, allow_scalar: bool = True) -> Any:
    """Normalize a scalar to a 0-d Array and reject non-ArrayLike inputs.

    Nested lists are deliberately not accepted: callers must construct an
    ``Array`` first.  After this helper, kernels only ever see ``Array`` or
    ``ArrayLike`` operands.
    """
    if isinstance(value, (Array, ArrayLike)):
        return value
    if allow_scalar and isinstance(value, (bool, int, float, complex)):
        return Array(value)
    raise TypeError(
        "matlib accepts Array or ArrayLike operands, got "
        f"{type(value).__name__}"
    )


def shape_of(value: Any) -> Shape:
    """Return the logical shape of an Array or ArrayLike."""
    return tuple(value.shape)


def size_of(shape: Sequence[int]) -> int:
    """Return the number of elements described by *shape*."""
    total = 1
    for dim in shape:
        total *= dim
    return total


def iter_indices(shape: Sequence[int]) -> Iterator[Tuple[int, ...]]:
    """Yield every C-order coordinate tuple for *shape*."""
    if not shape:
        yield ()
        return
    yield from product(*(range(dim) for dim in shape))


def coords_from_flat(index: int, shape: Sequence[int]) -> Tuple[int, ...]:
    """Convert a C-order flat index into multi-dimensional coordinates."""
    coords = [0] * len(shape)
    remaining = index
    for axis in range(len(shape) - 1, -1, -1):
        coords[axis] = remaining % shape[axis]
        remaining //= shape[axis]
    return tuple(coords)


def flat_from_coords(coords: Sequence[int], shape: Sequence[int]) -> int:
    """Convert multi-dimensional coordinates into a C-order flat index."""
    index = 0
    for coord, dim in zip(coords, shape):
        index = index * dim + coord
    return index


def read_at(value: Any, coords: Sequence[int]) -> Any:
    """Read one logical element, branching on the two supported representations."""
    if is_array(value):
        return value.data.buffer[value.view.physical_index(coords)]

    # A generic ArrayLike may wrap a native Array in ``data`` (as autograd
    # Values do) instead of exposing indexing itself.  Read through that
    # storage; otherwise rely on n-dimensional indexing.
    data = getattr(value, "data", None)
    if is_array(data):
        return data.data.buffer[data.view.physical_index(coords)]
    return value[tuple(coords)]


def flat_values(value: Any) -> Tuple[list[Any], Shape]:
    """Return ``(logical values in C order, shape)`` for an operand.

    The ``Array`` branch honours strides and offset, so non-contiguous views
    are read correctly.  The ``ArrayLike`` branch relies on n-dimensional
    indexing.
    """
    shape = shape_of(value)
    return [read_at(value, coords) for coords in iter_indices(shape)], shape


def restore_nested(values: Sequence[Any], shape: Sequence[int]) -> Any:
    """Rebuild nested lists from flat values and a logical shape."""
    flat = list(values)
    if not shape:
        return flat[0]

    def build(offset: int, dims: Sequence[int]) -> Any:
        if not dims:
            return flat[offset]
        size = dims[0]
        if len(dims) == 1:
            return list(flat[offset : offset + size])
        chunk = size_of(dims[1:])
        return [build(offset + i * chunk, dims[1:]) for i in range(size)]

    return build(0, shape)


def wrap_result(
    values: Iterable[Any],
    shape: Sequence[int],
    *,
    native: bool,
    prototype: Any = None,
) -> Any:
    """Build an Array for native operands, nested lists for generic ArrayLike."""
    flat = list(values)
    if native:
        cls = type(prototype) if is_array(prototype) else Array
        return cls(Buffer(flat), raw=True, shape=tuple(shape))
    return restore_nested(flat, shape)


def array_view(
    value: Any,
    shape: Sequence[int],
    strides: Optional[Sequence[int]] = None,
    offset: Optional[int] = None,
) -> Any:
    """Return an Array view sharing *value*'s Buffer, or ``None`` otherwise."""
    if not is_array(value):
        return None
    return type(value)(
        value.data,
        raw=True,
        shape=tuple(shape),
        strides=tuple(strides) if strides is not None else value.strides,
        offset=value.offset if offset is None else offset,
    )


def permuted_view(value: Any, axes: Sequence[int]) -> Any:
    """Return a stride-permuted Array view, or ``None`` for generic ArrayLike."""
    if not is_array(value):
        return None
    old_shape = shape_of(value)
    old_strides = tuple(value.strides)
    return array_view(
        value,
        tuple(old_shape[axis] for axis in axes),
        tuple(old_strides[axis] for axis in axes),
    )


def sliced_view(value: Any, axis: int, start: int, stop: int) -> Any:
    """Return an Array view of a slice along *axis*, or ``None``."""
    if not is_array(value):
        return None
    axis %= value.ndim
    shape = list(value.shape)
    shape[axis] = max(0, stop - start)
    offset = value.offset + start * value.strides[axis]
    return array_view(value, shape, value.strides, offset)


def dropped_axis_view(value: Any, axis: int, position: int) -> Any:
    """Return an Array view with *axis* fixed at *position* and removed."""
    if not is_array(value):
        return None
    axis %= value.ndim
    shape = tuple(dim for i, dim in enumerate(value.shape) if i != axis)
    strides = tuple(stride for i, stride in enumerate(value.strides) if i != axis)
    offset = value.offset + position * value.strides[axis]
    return array_view(value, shape, strides, offset)


def broadcast_shapes(a: Sequence[int], b: Sequence[int]) -> Shape:
    """Return the NumPy-style broadcast shape of *a* and *b*."""
    ndim = max(len(a), len(b))
    result: list[int] = []
    for offset in range(1, ndim + 1):
        dim_a = a[-offset] if offset <= len(a) else 1
        dim_b = b[-offset] if offset <= len(b) else 1
        if dim_a == dim_b or dim_a == 1 or dim_b == 1:
            result.append(max(dim_a, dim_b))
        else:
            raise ValueError("Shapes cannot be broadcast")
    return tuple(reversed(result))


def source_flat_index(
    coords: Sequence[int], out_shape: Sequence[int], src_shape: Sequence[int]
) -> int:
    """Map broadcast-result coordinates back to a source flat index."""
    if not src_shape:
        return 0
    offset = len(out_shape) - len(src_shape)
    src_coords = [
        0 if dim == 1 else coords[offset + axis]
        for axis, dim in enumerate(src_shape)
    ]
    return flat_from_coords(src_coords, src_shape)


__all__ = [
    "array_view",
    "as_operand",
    "broadcast_shapes",
    "coords_from_flat",
    "dropped_axis_view",
    "flat_from_coords",
    "flat_values",
    "is_array",
    "is_array_like",
    "iter_indices",
    "permuted_view",
    "read_at",
    "restore_nested",
    "shape_of",
    "size_of",
    "sliced_view",
    "source_flat_index",
    "wrap_result",
]
