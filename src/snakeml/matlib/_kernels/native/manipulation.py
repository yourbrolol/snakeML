"""Native shape manipulation kernels."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple, Union

from snakeml.debug.errors import ShapeError, ValidationError

from .._common import (
    array_view,
    as_operand,
    coords_from_flat,
    dropped_axis_view,
    flat_from_coords,
    flat_values,
    is_array,
    shape_of,
    size_of,
    sliced_view,
    wrap_result,
)

__all__ = ["concatenate", "flip", "split", "stack", "unbind"]


def _result(values: Sequence[Any], shape: Tuple[int, ...], arrays: Sequence[Any]) -> Any:
    """Wrap a result as an Array if any input was native."""
    native = any(is_array(array) for array in arrays)
    prototype = next((array for array in arrays if is_array(array)), None)
    return wrap_result(values, shape, native=native, prototype=prototype)


def concatenate(arrays: Sequence[Any], axis: int = 0) -> Any:
    """Join arrays along an existing axis."""
    operands = [as_operand(array) for array in arrays]
    if not operands:
        raise ValidationError("concatenate requires at least one array")

    shapes = [shape_of(array) for array in operands]
    ndim = len(shapes[0])
    axis_norm = axis % ndim
    reference = shapes[0]
    for candidate in shapes[1:]:
        if len(candidate) != ndim:
            raise ShapeError(
                "All arrays must have the same number of dimensions, "
                f"got {candidate} vs {reference}"
            )
        for index, (left, right) in enumerate(zip(reference, candidate)):
            if index != axis_norm and left != right:
                raise ShapeError(
                    f"All dimensions except axis {axis_norm} must match; "
                    f"got {candidate} vs {reference}"
                )

    total_axis_size = sum(candidate[axis_norm] for candidate in shapes)
    out_shape = tuple(
        total_axis_size if index == axis_norm else reference[index]
        for index in range(ndim)
    )

    result: List[Any] = [None] * size_of(out_shape)
    axis_offset = 0
    for array in operands:
        values, shape = flat_values(array)
        for src_index in range(size_of(shape)):
            coords = list(coords_from_flat(src_index, shape))
            coords[axis_norm] += axis_offset
            result[flat_from_coords(coords, out_shape)] = values[src_index]
        axis_offset += shape[axis_norm]

    return _result(result, out_shape, operands)


def flip(array: Any, axis: int) -> Any:
    """Reverse an axis, returning a negative-stride view for native Arrays."""
    operand = as_operand(array)
    shape = shape_of(operand)
    ndim = len(shape)
    axis_norm = axis % ndim

    if is_array(operand):
        strides = list(operand.strides)
        offset = operand.offset
        strides[axis_norm] = -strides[axis_norm]
        if shape[axis_norm]:
            offset += (shape[axis_norm] - 1) * operand.strides[axis_norm]
        view = array_view(operand, shape, strides, offset)
        if view is not None:
            return view

    values, shape = flat_values(operand)
    result: List[Any] = [None] * size_of(shape)
    for index in range(size_of(shape)):
        coords = list(coords_from_flat(index, shape))
        coords[axis_norm] = shape[axis_norm] - 1 - coords[axis_norm]
        result[index] = values[flat_from_coords(coords, shape)]
    return wrap_result(result, shape, native=False)


def stack(arrays: Sequence[Any], axis: int = 0) -> Any:
    """Join arrays along a new axis."""
    operands = [as_operand(array) for array in arrays]
    if not operands:
        raise ValidationError("stack requires at least one array")

    shapes = [shape_of(array) for array in operands]
    reference = shapes[0]
    for candidate in shapes[1:]:
        if candidate != reference:
            raise ShapeError(
                f"All arrays must have the same shape; got {candidate} vs {reference}"
            )

    count = len(operands)
    ndim_in = len(reference)
    axis_norm = axis % (ndim_in + 1)
    out_shape = reference[:axis_norm] + (count,) + reference[axis_norm:]

    result: List[Any] = [None] * size_of(out_shape)
    for position, array in enumerate(operands):
        values, shape = flat_values(array)
        for src_index in range(size_of(shape)):
            coords = list(coords_from_flat(src_index, shape))
            coords.insert(axis_norm, position)
            result[flat_from_coords(coords, out_shape)] = values[src_index]

    return _result(result, out_shape, operands)


def split(
    array: Any,
    indices_or_sections: Union[int, Sequence[int]],
    axis: int = 0,
) -> List[Any]:
    """Split an array into sections along an axis."""
    operand = as_operand(array)
    shape = shape_of(operand)
    ndim = len(shape)
    axis_norm = axis % ndim
    axis_size = shape[axis_norm]

    if isinstance(indices_or_sections, int):
        sections = indices_or_sections
        if sections <= 0:
            raise ValidationError(
                f"sections must be a positive integer, got {sections}"
            )
        if axis_size % sections != 0:
            raise ShapeError(
                f"Axis {axis_norm} has size {axis_size} which is not divisible "
                f"by {sections}"
            )
        step = axis_size // sections
        split_points = list(range(0, axis_size + 1, step))
    else:
        points = sorted(set(indices_or_sections))
        split_points = [0] + points + [axis_size]

    views = []
    for start, stop in zip(split_points, split_points[1:]):
        view = sliced_view(operand, axis_norm, start, stop)
        if view is None:
            break
        views.append(view)
    if len(views) == len(split_points) - 1:
        return views

    values, shape = flat_values(operand)
    results: List[Any] = []
    for start, stop in zip(split_points, split_points[1:]):
        section_size = stop - start
        section_shape = tuple(
            section_size if index == axis_norm else shape[index]
            for index in range(ndim)
        )
        section: List[Any] = [None] * size_of(section_shape)
        for section_index in range(size_of(section_shape)):
            coords = list(coords_from_flat(section_index, section_shape))
            coords[axis_norm] += start
            section[section_index] = values[flat_from_coords(coords, shape)]
        results.append(wrap_result(section, section_shape, native=False))
    return results


def unbind(array: Any, axis: int = 0) -> List[Any]:
    """Remove an axis by returning every slice along it."""
    operand = as_operand(array)
    shape = shape_of(operand)
    ndim = len(shape)
    axis_norm = axis % ndim
    axis_size = shape[axis_norm]
    out_shape = tuple(dim for i, dim in enumerate(shape) if i != axis_norm)

    if out_shape:
        views = []
        for position in range(axis_size):
            view = dropped_axis_view(operand, axis_norm, position)
            if view is None:
                break
            views.append(view)
        if len(views) == axis_size:
            return views

    values, shape = flat_values(operand)
    results: List[Any] = []
    for position in range(axis_size):
        if not out_shape:
            results.append(values[position])
            continue
        section: List[Any] = [None] * size_of(out_shape)
        for out_index in range(size_of(out_shape)):
            coords = list(coords_from_flat(out_index, out_shape))
            coords.insert(axis_norm, position)
            section[out_index] = values[flat_from_coords(coords, shape)]
        results.append(wrap_result(section, out_shape, native=False))
    return results
