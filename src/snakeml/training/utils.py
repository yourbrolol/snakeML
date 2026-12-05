"""Shared helpers for layer implementations.

Hosts :func:`im2col`, the image-to-column patch extractor backing
:class:`snakeml.training.layers.Conv2D`'s im2col-based convolution, and its inverse
:func:`col2im` used by the convolution backward pass.
"""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple

from snakeml.debug import describe, get_logger, operation_context, summarize_diagnostics
from snakeml.debug.validator import ensure_type
from snakeml.structs import Array

logger = get_logger(__name__)

__all__ = ["col2im", "im2col"]


def im2col(
    input: Any,
    kernel: Sequence[int],
    stride: Sequence[int],
) -> List[Any]:
    """Extract image patches according to kernel size and stride.

    Args:
        input: Image of shape ``(C, H, W)`` (patch extraction is
            channel-agnostic, spanning ``H`` and ``W`` only).
        kernel: Two-element ``[KH, KW]`` patch size.
        stride: Two-element ``[SH, SW]`` sampling stride for patch origins.

    Returns:
        A list of shape ``(C, KH, KW)`` patches ordered row-major over
        patch origins, or an empty list when the kernel is larger than
        the spatial extent of the input.
    """
    with operation_context("im2col", kernel=kernel, stride=stride):
        logger.debug("enter im2col; input=%s", summarize_diagnostics(input))
        try:
            ensure_type(
                input, object, name="input"
            )  # replace with Array type if available
            KH, KW = kernel
            SH, SW = stride
            H, W = input.shape[1], input.shape[2]  # assuming (C, H, W)
        except Exception as e:
            logger.error("input/setup validation failed: %s", e)
            raise

        patches = []
        y_max = H - KH + 1
        x_max = W - KW + 1
        if y_max <= 0 or x_max <= 0:
            logger.warning(
                "kernel larger than input: input_shape=%s, kernel=%s",
                describe(input.shape),
                kernel,
            )
            return []

        logger.debug(
            "iterating y in 0..%d step %d, x in 0..%d step %d",
            y_max - 1,
            SH,
            x_max - 1,
            SW,
        )
        for y in range(0, y_max, SH):
            for x in range(0, x_max, SW):
                patch = input[:, y : y + KH, x : x + KW]
                logger.debug(
                    "patch at y=%d x=%d -> %s", y, x, summarize_diagnostics(patch)
                )
                patches.append(patch)
        logger.info("extracted %d patches", len(patches))
        return patches


def col2im(
    patches: Any,
    input_shape: Sequence[int],
    kernel: Sequence[int],
    stride: Sequence[int],
) -> Array:
    """Scatter-add image patches back into a ``(C, H, W)`` gradient buffer.

    This is the adjoint of :func:`im2col`: every patch is added into the
    spatial window it was extracted from, so overlapping windows accumulate
    gradients exactly as the convolution forward pass produced them.

    Args:
        patches: Patch stack of shape ``(P, C, KH, KW)`` in the same
            row-major order that :func:`im2col` produced.
        input_shape: Original ``(C, H, W)`` image shape.
        kernel: Two-element ``[KH, KW]`` patch size.
        stride: Two-element ``[SH, SW]`` sampling stride for patch origins.

    Returns:
        Gradient array of shape ``input_shape``.
    """
    C, H, W = input_shape
    KH, KW = kernel
    SH, SW = stride
    result = Array.zeros((C, H, W))
    p = 0
    for y in range(0, H - KH + 1, SH):
        for x in range(0, W - KW + 1, SW):
            result[:, y : y + KH, x : x + KW] += patches[p]
            p += 1
    return result
