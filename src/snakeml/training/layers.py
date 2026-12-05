"""Neural network layers: the core differentiable building blocks.

:class:`Layer` defines the shared parameter/submodule plumbing; concrete
subclasses (:class:`Linear`, :class:`Conv2D`, :class:`MaxPool2D`)
implement ``forward``/``backward`` and populate ``grads`` for the
optimizers in :mod:`snakeml.training.optimizers`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from snakeml.autograd import Value
from snakeml.training.initializers import Constant
from snakeml.training.utils import col2im, im2col
from snakeml.debug import get_logger, operation_context
from snakeml.structs import Array, ArrayLike

logger = get_logger(__name__)

__all__ = ["Conv2D", "Layer", "Linear", "MaxPool2D"]


class Layer:
    """Base class for all neural network layers.

    Attributes:
        params: Trainable parameters, keyed by name.
        grads: Gradients matching ``params`` layout, populated by ``backward``.
        submodules: Child layers whose ``parameters()`` are collected per
            key path (``"name.param"``).
        input: Cached forward-pass input used by ``backward``.
        _grad_mode: ``"manual"`` before the first forward pass; ``"graph"``
            after parameters have been promoted to :class:`snakeml.autograd.Value`.
    """

    def __init__(self) -> None:
        self.params: Dict[str, Any] = {}
        self.grads: Dict[str, Any] = {}
        self.submodules: Dict[str, "Layer"] = {}
        self.input: Optional[Any] = None
        self._grad_mode = "manual"

    def forward(self, input_data: Any) -> Any:
        raise NotImplementedError

    def backward(self, output_grad: Any) -> Any:
        raise NotImplementedError

    def parameters(self) -> Dict[str, Any]:
        """Recursively collect all parameters from this layer and child submodules.

        Returns:
            A flat mapping of ``"<scope>.<name>"`` keys to parameter arrays.
        """
        params = dict(self.params)
        for name, module in self.submodules.items():
            params.update({f"{name}.{k}": v for k, v in module.parameters().items()})
        return params

    # ------------------------------------------------------------------
    # Graph helpers shared by every layer
    # ------------------------------------------------------------------
    @staticmethod
    def _data(value: Any) -> Any:
        """Unwrap a ``Value`` to its backing array, leaving other values alone."""
        return value.data if isinstance(value, Value) else value

    @classmethod
    def _as_value(cls, value: Any) -> Value:
        """Coerce a layer input into a graph-tracked ``Value``."""
        if isinstance(value, Value):
            return value
        if isinstance(value, ArrayLike):
            return Value(value)
        return Value(Array(value))

    def _promote_params(self) -> None:
        """Back trainable parameters with ``Value`` and bind gradient aliases.

        ``grads[key]`` points at ``param.grad`` so optimizers keep reading one
        gradient store while the graph path accumulates gradients directly.
        Nested parameter dicts (Attention's ``w.Q``/``w.K``/``w.V``) are
        promoted recursively. Non-array metadata such as Conv2D's
        ``strd``/``krnl`` is ignored.
        """
        def promote(params: Dict[str, Any], grads: Dict[str, Any]) -> None:
            for key, param in params.items():
                if isinstance(param, dict):
                    child = grads.get(key)
                    if not isinstance(child, dict):
                        child = {}
                        grads[key] = child
                    promote(param, child)
                elif hasattr(param, "shape"):
                    if not isinstance(param, Value):
                        param = Value(param, requires_grad=True)
                        params[key] = param
                    grads[key] = param.grad

        promote(self.params, self.grads)
        self._grad_mode = "graph"

    def _set_grad(self, key: str, grad: Any) -> None:
        """Store a manual gradient without replacing a live graph alias.

        ``key`` may be dotted (``"w.Q"``) for nested parameter dictionaries.
        """
        if isinstance(grad, Value):
            grad = grad.data
        if not hasattr(grad, "shape"):
            grad = Array(grad)

        container = self.grads
        parts = key.split(".")
        for part in parts[:-1]:
            child = container.get(part)
            if not isinstance(child, dict):
                child = {}
                container[part] = child
            container = child

        leaf = parts[-1]
        current = container.get(leaf)
        if current is None or current.shape != grad.shape:
            current = Array.zeros(grad.shape)
            container[leaf] = current
        else:
            current *= 0
        current += grad


class Linear(Layer):
    """Fully-connected (affine) layer: ``out = w @ input + b``.

    Attributes:
        params["w"]: Weight matrix of shape ``(output_dim, input_dim)``.
        params["b"]: Output-dimension bias vector.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        initializer: Optional[Any] = None,
    ) -> None:
        """Initialize weights via ``initializer`` (Xavier normal by default) and zero bias."""
        super().__init__()
        if initializer is None:
            from snakeml.training.initializers import XavierNormal

            initializer = XavierNormal()
        self.params["w"] = initializer([output_dim, input_dim], input_dim, output_dim)
        self.params["b"] = Constant()(0, [output_dim])

    def _analytic_grads(
        self, upstream: Any, input_data: Any
    ) -> Tuple[Dict[str, Any], Any]:
        """Return parameter gradients and the input gradient for one Linear output."""
        grad = upstream.data if isinstance(upstream, Value) else upstream
        if not isinstance(grad, ArrayLike):
            grad = Array(grad)

        x = input_data.data if isinstance(input_data, Value) else input_data
        if not isinstance(x, ArrayLike):
            x = Array(x)

        weight = self.params["w"]
        weight_data = weight.data if isinstance(weight, Value) else weight

        if grad.ndim == 1:
            d_w = grad.outer(x)
            d_b = grad
            d_x = weight_data.T.matmul(grad)
        else:
            d_w = grad.T.matmul(x)
            d_b = grad.sum(axis=0)
            d_x = grad.matmul(weight_data)
        return {"w": d_w, "b": d_b}, d_x

    def forward(self, input_data: Any) -> Value:
        """Compute the forward pass as one fused graph node.

        Args:
            input_data: Input vector/matrix; lists and arrays are wrapped in a
                ``Value``. Parameters are promoted to ``Value`` on first use.

        Returns:
            A ``Value`` holding ``w.matmul(input) + b``.
        """
        self._promote_params()
        x = self._as_value(input_data)
        self.input = x.data

        with operation_context(
            "linear.forward",
            input_shape=self.input.shape,
            weight_shape=self.params["w"].shape,
        ):
            logger.debug(
                "linear forward %s -> %s", self.params["w"].shape, self.input.shape
            )
            weight = self.params["w"]
            bias = self.params["b"]
            out_data = weight.data.matmul(x.data) + bias.data

            def _backward():
                param_grads, input_grad = self._analytic_grads(out.grad, x)
                weight.grad += param_grads["w"]
                bias.grad += param_grads["b"]
                x.grad += input_grad

            out = Value.from_op(out_data, (weight, x, bias), "Linear", _backward)
            return out

    def backward(self, loss_grad: Any) -> ArrayLike:
        """Compute manual gradients for weights, bias, and input.

        Graph training should use ``loss.backward()``; this method remains
        callable for the temporary manual compatibility path.

        Args:
            loss_grad: Upstream gradient of this layer's output.

        Returns:
            Gradient w.r.t. the layer input, ``w.T.matmul(grad)``.
        """
        param_grads, input_grad = self._analytic_grads(loss_grad, self.input)
        for key, grad in param_grads.items():
            self._set_grad(key, grad)
        logger.debug(
            "linear backward grad=%s", input_grad.shape, operation="linear.backward"
        )
        return input_grad


class Conv2D(Layer):
    """2D convolution implemented via :func:`snakeml.training.utils.im2col` + tensordot.

    Input is ``(C, H, W)``; output is ``(out_c, 1, out_h, out_w)``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        kernel: Sequence[int],
        stride: Sequence[int] = [1, 1],
        initializer: Optional[Any] = None,
    ) -> None:
        """Initialize 2D convolutional layer with weights, bias, kernel, and stride.

        Args:
            input_dim: Number of input channels.
            output_dim: Number of output channels (filters).
            kernel: Two-element ``[KH, KW]`` kernel size.
            stride: Two-element ``[SH, SW]`` stride.
            initializer: Weight initializer; falls back to Xavier normal.
        """
        super().__init__()
        if initializer is None:
            from snakeml.training.initializers import XavierNormal

            initializer = XavierNormal()
        self.params["w"] = initializer(
            [output_dim, input_dim, *kernel], input_dim, output_dim
        )
        self.params["b"] = Constant()(0, [output_dim])
        self.params["strd"] = stride
        self.params["krnl"] = kernel
        self.input = None

    def _analytic_grads(
        self, upstream: Any, patches: Array
    ) -> Tuple[Dict[str, Any], Array]:
        """Return Conv2D parameter gradients and the input gradient."""
        grad = self._data(upstream)
        if not isinstance(grad, Array):
            grad = Array(grad)

        weight = self.params["w"]
        weight_data = self._data(weight)
        out_c = weight_data.shape[0]
        batch = patches.shape[0]

        flat_grad = grad.reshape(out_c, batch)
        d_w = flat_grad.matmul(patches.reshape(batch, -1)).reshape(weight_data.shape)
        d_b = flat_grad.sum(axis=1)
        d_patches = (
            weight_data.reshape(out_c, -1)
            .T.matmul(flat_grad)
            .T.reshape(patches.shape)
        )
        d_x = col2im(
            d_patches,
            self.input.shape,
            self.params["krnl"],
            self.params["strd"],
        )
        return {"w": d_w, "b": d_b}, d_x

    def forward(self, input: Any) -> Value:
        """Compute 2D convolution forward pass over input patches.

        Args:
            input: Input ``Array`` (or list) of shape ``(C, H, W)``.

        Returns:
            A ``Value`` of shape ``(out_c, 1, out_h, out_w)`` where
            ``out_h = (H - KH) // SH + 1`` and ``out_w`` analogous.
        """
        self._promote_params()
        x = self._as_value(input)
        self.input = x.data

        with operation_context(
            "conv2d.forward",
            input_shape=self.input.shape,
            kernel=self.params["krnl"],
            stride=self.params["strd"],
        ):
            logger.debug(
                "conv2d forward",
                input_shape=self.input.shape,
                kernel=self.params["krnl"],
                stride=self.params["strd"],
            )
            KH, KW = self.params["krnl"]
            SH, SW = self.params["strd"]
            out_h = (self.input.shape[1] - KH) // SH + 1
            out_w = (self.input.shape[2] - KW) // SW + 1
            weight = self.params["w"]
            bias = self.params["b"]
            out_c = weight.shape[0]

            extracted = im2col(self.input, self.params["krnl"], self.params["strd"])
            patches = Array.stack(extracted, axis=0)
            self._patches = patches
            flat = weight.data.dot(patches, axes=[[1, 2, 3], [1, 2, 3]]) + bias.data
            out_data = flat.reshape(out_c, 1, out_h, out_w)
            logger.debug("conv2d output", output_shape=out_data.shape)

            def _backward():
                param_grads, input_grad = self._analytic_grads(out.grad, patches)
                weight.grad += param_grads["w"]
                bias.grad += param_grads["b"]
                x.grad += input_grad

            out = Value.from_op(out_data, (weight, x, bias), "Conv2D", _backward)
            return out

    def backward(self, grad: Any) -> Array:
        """Compute manual Conv2D parameter and input gradients.

        Graph training should use ``loss.backward()``; this method remains
        callable for the temporary manual compatibility path.

        Args:
            grad: Upstream gradient of shape ``(out_c, 1, out_h, out_w)``.

        Returns:
            Gradient w.r.t. the input.
        """
        param_grads, input_grad = self._analytic_grads(grad, self._patches)
        for key, value in param_grads.items():
            self._set_grad(key, value)
        logger.debug(
            "conv2d backward",
            grad_shape=getattr(grad, "shape", None),
            input_shape=getattr(self.input, "shape", None),
        )
        return input_grad


class MaxPool2D(Layer):
    """Placeholder max-pooling layer; pooling is not yet implemented."""


if __name__ == "__main__":
    model = Conv2D(1, 3, [2, 2], [1, 1])
    x = Array([[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]])
    logger.info("forward result %s", model.forward(x), operation="main")
