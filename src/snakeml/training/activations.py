"""Activation layers for snakeML neural networks.

Every activation derives from :class:`Activation` (itself a
:class:`snakeml.training.layers.Layer`) and exposes ``forward``/``backward`` pairs
operating element-wise on :class:`~snakeml.structs.Array` inputs.
"""

from __future__ import annotations

from math import pi, sqrt
from typing import Any, Optional, Union

from snakeml.autograd import Value
from snakeml.training.layers import Layer
from snakeml.debug import get_logger
from snakeml.debug.errors import ShapeError
from snakeml.structs import Array

logger = get_logger(__name__)

__all__ = [
    "Activation",
    "GELU",
    "LinearActivation",
    "ReLU",
    "Sigmoid",
    "Softmax",
    "Tanh",
]


class Activation(Layer):
    """Base class for activation layers.

    Attributes:
        name: Human-readable activation label.
        input: Cached forward-pass input used by ``backward``.
        output: Cached forward-pass output (when the backward pass needs it).
    """

    def __init__(self, name: str) -> None:
        """Base activation layer initializing name and input state."""
        super().__init__()
        self.name = name
        self.input: Optional[Any] = None
        self.output: Optional[Any] = None

    def forward(self, x: Any) -> Any:
        raise NotImplementedError

    def backward(self, x: Any) -> Any:
        raise NotImplementedError


class LinearActivation(Activation):
    """Identity activation layer."""

    def __init__(self) -> None:
        super().__init__("LinearActivation")

    def forward(self, x: Any) -> Any:
        """Pass input through without transformation, wrapped as a ``Value``."""
        value = self._as_value(x)
        self.input = value.data
        self.output = value.data
        self._grad_mode = "graph"
        logger.debug("linear activation forward", activation=self.name, value=x)
        return value

    def backward(self, x: Any) -> Any:
        """Pass gradient through without transformation."""
        logger.debug("linear activation backward", activation=self.name, value=x)
        return self._data(x)


class ReLU(Activation):
    """Rectified Linear Unit activation layer."""

    def __init__(self) -> None:
        super().__init__("ReLU")

    def forward(self, x: Any) -> Any:
        """Apply ReLU activation element-wise through the graph.

        Args:
            x: Input value or :class:`~snakeml.structs.Array`.

        Returns:
            A ``Value`` holding ``max(0, x)``.
        """
        value = self._as_value(x)
        self.input = value.data
        self._grad_mode = "graph"
        logger.debug("relu forward", value=x)
        out = value.relu()
        self.output = out.data
        return out

    def backward(self, grad: Any) -> Any:
        """Compute backward pass for ReLU activation.

        Args:
            grad: Upstream gradient.

        Returns:
            ``grad`` masked by ``input > 0``.
        """
        logger.debug("relu backward", grad=grad, input=self.input)
        return self._data(grad) * (self.input > 0)


class GELU(Activation):
    """Gaussian Error Linear Unit activation layer."""

    def __init__(self) -> None:
        super().__init__("GELU")

    def forward(self, x: Any) -> Any:
        """Apply GELU activation element-wise through native ``Value`` ops.

        Args:
            x: Input :class:`~snakeml.structs.Array`.

        Returns:
            A ``Value`` holding the GELU output, same shape as the input.
        """
        value = self._as_value(x)
        self.input = value.data
        self._grad_mode = "graph"
        logger.debug("gelu forward", value=x)
        u = sqrt(2 / pi) * (value + 0.044715 * value**3)
        out = 0.5 * value * (1 + u.tanh())
        self.output = out.data
        return out

    def backward(self, grad: Any) -> Any:
        """Compute backward pass for GELU activation.

        Uses the analytic derivative of the tanh approximation of GELU:
        ``0.5 * (1 + tanh(u)) + 0.5 * x * sech2(u) * k * (1 + 0.134145 * x**2)``.

        Args:
            grad: Upstream gradient.

        Returns:
            ``grad * dGELU/dx`` w.r.t. the cached input.
        """
        logger.debug("gelu backward", grad=grad, input=self.input)

        x = self.input
        k = (2 / pi) ** 0.5

        u = k * (x + 0.044715 * x**3)
        tanh_term = u.tanh()
        sech2_term = 1 - tanh_term**2

        gelu_grad = 0.5 * (1 + tanh_term) + 0.5 * x * sech2_term * k * (
            1 + 0.134145 * x**2
        )

        return self._data(grad) * gelu_grad


class Sigmoid(Activation):
    """Sigmoid activation layer."""

    def __init__(self) -> None:
        super().__init__("Sigmoid")

    def forward(self, x: Any) -> Any:
        """Apply Sigmoid activation element-wise through the graph.

        Args:
            x: Input :class:`~snakeml.structs.Array`.

        Returns:
            A ``Value`` holding ``1 / (1 + exp(-x))``.
        """
        value = self._as_value(x)
        self.input = value.data
        self._grad_mode = "graph"
        logger.debug("sigmoid forward", value=x)
        out = value.sigmoid()
        self.output = out.data
        return out

    def backward(self, grad: Any) -> Any:
        """Compute backward pass for Sigmoid activation.

        Args:
            grad: Upstream gradient.

        Returns:
            ``grad * output * (1 - output)`` using the cached forward output.
        """
        logger.debug("sigmoid backward", grad=grad, input=self.input)
        out = self.output
        return self._data(grad) * (out * (1 - out))


class Tanh(Activation):
    """Tanh activation layer."""

    def __init__(self) -> None:
        super().__init__("Tanh")

    def forward(self, x: Any) -> Any:
        """Apply Tanh activation element-wise through the graph.

        Args:
            x: Input :class:`~snakeml.structs.Array`.

        Returns:
            A ``Value`` holding the tanh output.
        """
        value = self._as_value(x)
        self.input = value.data
        self._grad_mode = "graph"
        logger.debug("tanh forward", value=x)
        out = value.tanh()
        self.output = out.data
        return out

    def backward(self, grad: Any) -> Any:
        """Compute backward pass for Tanh activation.

        Args:
            grad: Upstream gradient.

        Returns:
            ``grad * (1 - output^2)`` using the cached forward output.
        """
        logger.debug("tanh backward", grad=grad, input=self.input)
        return self._data(grad) * (1 - (self.output**2))


class Softmax(Activation):
    """Numerically stable softmax activation.

    Applies softmax along *axis* (default: last axis).
    Input / output shapes:
      * 1-D (C,)    → (C,)
      * 2-D (N, C)  → (N, C)  applied row-wise
    """

    def __init__(self) -> None:
        """Softmax activation layer."""
        super().__init__("Softmax")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _softmax_1d(row: Array) -> Array:
        """Numerically stable softmax on a 1-D ``Array``.

        Args:
            row: 1-D logits array.

        Returns:
            Probabilities summing to one along the row.
        """
        m = row.max()  # subtract max to prevent exp overflow
        e = (row - m).exp()
        return e / e.sum()

    @staticmethod
    def _grad_1d(p: Array, g: Array) -> Array:
        """Jacobian–vector product for a single softmax output.

        dx_i = p_i * (g_i - sum_j(g_j * p_j))

        Args:
            p: Softmax probabilities (forward output).
            g: Upstream gradient for this row.

        Returns:
            Gradient w.r.t. the input logits of this row.
        """
        return p * (g - (p * g).sum())

    @staticmethod
    def _softmax_data(x: Array, axis: int = -1) -> Array:
        """Apply numerically stable softmax to array data."""
        if x.ndim == 1:
            return Softmax._softmax_1d(x)
        if x.ndim == 2:
            return Array.stack(
                [Softmax._softmax_1d(row) for row in x.unbind(axis=0)],
                axis=0,
            )
        raise ShapeError(f"Softmax supports 1-D and 2-D inputs, got shape {x.shape}")

    @staticmethod
    def _grad_data(p: Array, grad: Array) -> Array:
        """Jacobian–vector product for array data, row-wise for 2-D inputs."""
        if not isinstance(grad, Array):
            grad = Array(grad)
        if p.ndim == 1:
            return Softmax._grad_1d(p, grad)
        return Array.stack(
            [
                Softmax._grad_1d(pi, gi)
                for pi, gi in zip(p.unbind(axis=0), grad.unbind(axis=0))
            ],
            axis=0,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def forward(self, x: Union[Array, Any], axis: int = -1) -> Any:
        """Apply softmax along *axis* as one fused graph node.

        Parameters
        ----------
        x : Array
            Logits of shape (C,) or (N, C).
        axis : int
            Axis along which softmax is computed (default -1, i.e. last).

        Returns
        -------
        Value  same shape as x.

        Raises:
            ShapeError: If ``x`` is neither 1-D nor 2-D.
        """
        value = self._as_value(x)
        self.input = value.data
        self._grad_mode = "graph"
        logger.debug("softmax forward", activation=self.name, shape=self.input.shape)

        out_data = self._softmax_data(self.input, axis)
        self.output = out_data
        logger.debug(
            "softmax forward done", activation=self.name, shape=out_data.shape
        )

        def _backward():
            value.grad += self._grad_data(out_data, out.grad)

        out = Value.from_op(out_data, (value,), "Softmax", _backward)
        return out

    def backward(self, grad: Union[Array, Any]) -> Array:
        """Compute manual gradient of softmax w.r.t. its input.

        Uses the compact Jacobian–vector product form instead of the full
        C×C Jacobian: dx = p * (g - dot(g, p))

        Parameters
        ----------
        grad : Array
            Upstream gradient, same shape as forward output.

        Returns
        -------
        Array  same shape as grad.
        """
        p = self.output
        logger.debug("softmax backward", activation=self.name)
        return self._grad_data(p, self._data(grad))
