"""Transformer-style building blocks: embeddings, normalization and attention.

Supplements :mod:`snakeml.training.layers` with pieces used by transformer
architectures: token/position :class:`Embedding`, :class:`LayerNorm`,
:class:`Residual` wrapping and scaled dot-product :class:`Attention`
with hand-derived backward passes.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

from snakeml.autograd import Value
from snakeml.training.activations import Softmax
from snakeml.training.optimizers import SGD
from snakeml.structs import Array

from .layers import Layer

__all__ = ["Attention", "Embedding", "LayerNorm", "PosEmbedding", "Residual"]


def _token_list(value: Any):
    """Normalize integer token inputs into a plain list."""
    if isinstance(value, Array):
        return [value.item()] if value.ndim == 0 else value.tolist()
    if isinstance(value, (list, tuple, range)):
        return list(value)
    return [value]


def _is_scalar_token(value: Any) -> bool:
    """Whether token input represents a single lookup rather than a sequence."""
    return not isinstance(value, (list, tuple, range, Array)) or (
        isinstance(value, Array) and value.ndim == 0
    )


class Embedding(Layer):
    """Token embedding: learned lookup table ``w`` indexed by integer tokens.

    Attributes:
        params["w"]: Embedding table of shape ``(vocab_size, d_model)``.
        grads["w"]: Scattered token gradients accumulated by ``backward``.
        _last_token: Fallback token index reused when the forward input
            is unavailable at backward time.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        table: Optional[Any] = None,
    ) -> None:
        """Build the table from ``table`` when given, else from ``Array.randn``."""
        super().__init__()
        if table is not None:
            self.params["w"] = Array.wraparray(table)
        else:
            self.params["w"] = Array.randn((vocab_size, d_model))
        self.grads["w"] = Array.zeros((vocab_size, d_model))

    def forward(self, x: Any) -> Any:
        """Look up rows of ``w`` for each token in ``x`` as a graph node.

        Args:
            x: Integer token indices (scalar or collection).

        Returns:
            A ``Value`` holding the embedding vectors corresponding to ``x``.
        """
        self._promote_params()
        self.input = x
        self._grad_mode = "graph"

        weight = self.params["w"]
        tokens = _token_list(x)
        scalar = _is_scalar_token(x)
        out_data = weight.data[tokens[0]] if scalar else weight.data[tokens]
        self.output = out_data

        def _backward():
            if scalar:
                weight.grad[tokens[0]] += out.grad
            else:
                for index, token in enumerate(tokens):
                    weight.grad[token] += out.grad[index]

        out = Value.from_op(out_data, (weight,), "Embedding", _backward)
        return out

    def backward(self, grad: Any) -> None:
        """Scatter manual upstream gradients into ``grads["w"]`` at the tokens.

        Args:
            grad: Upstream gradients, one per token in :attr:`input`.
                    When :attr:`input` is unwritable, falls back to
                    :attr:`_last_token` repeated, then to ``range(len(grad))``.

        Returns:
            ``None``; gradients accumulate on the layer.
        """
        grad = self._data(grad)
        scalar = False
        if self.input is not None:
            tokens = _token_list(self.input)
            scalar = _is_scalar_token(self.input)
        elif hasattr(self, "_last_token"):
            tokens = [self._last_token] * len(grad)
        else:
            tokens = list(range(len(grad)))
        self._last_token = tokens[-1] if tokens else 0

        if scalar:
            self.grads["w"][tokens[0]] += (
                grad if isinstance(grad, Array) else Array(grad)
            )
        else:
            for token, g in zip(tokens, grad):
                self.grads["w"][token] += (g if isinstance(g, Array) else Array(g))
        return None


class PosEmbedding(Layer):
    """Positional embedding: adds learned row ``w[pos]`` to the input.

    Attributes:
        params["w"]: Position table of shape ``(ctx_len, d_model)``.
        grads["w"]: Scattered position gradients accumulated by ``backward``.
    """

    def __init__(
        self,
        ctx_len: int,
        d_model: int,
        table: Optional[Any] = None,
    ) -> None:
        """Build the table from ``table`` when given, else from ``Array.randn``."""
        super().__init__()
        if table is not None:
            self.params["w"] = Array.wraparray(table)
        else:
            self.params["w"] = Array.randn((ctx_len, d_model))
        self.grads["w"] = Array.zeros((ctx_len, d_model))

    def forward(self, x: Any, pos_x: Any) -> Any:
        """Add learned positional embeddings to ``x`` as a graph node.

        Args:
            x: The activations to offset.
            pos_x: Integer position indices selecting table rows.

        Returns:
            A ``Value`` holding ``x + w[pos_x]``; ``pos_x`` is cached for
            ``backward``.
        """
        self._promote_params()
        value = self._as_value(x)
        self.input = pos_x
        self._grad_mode = "graph"

        weight = self.params["w"]
        positions = _token_list(pos_x)
        scalar = _is_scalar_token(pos_x)
        rows = weight.data[positions[0]] if scalar else weight.data[positions]
        out_data = value.data + rows
        self.output = out_data

        def _backward():
            if scalar:
                weight.grad[positions[0]] += out.grad
            else:
                for index, pos in enumerate(positions):
                    weight.grad[pos] += out.grad[index]
            value.grad += out.grad

        out = Value.from_op(
            out_data, (weight, value), "PosEmbedding", _backward
        )
        return out

    def backward(self, grad: Any) -> Any:
        """Scatter manual upstream gradients into ``grads["w"]`` at the positions.

        Args:
            grad: Upstream gradient with one entry per cached position.

        Returns:
            ``grad`` unchanged (positions are inputs, not parameters).
        """
        grad = self._data(grad)
        positions = _token_list(self.input)
        if _is_scalar_token(self.input):
            self.grads["w"][positions[0]] += (
                grad if isinstance(grad, Array) else Array(grad)
            )
        else:
            for pos, g in zip(positions, grad):
                self.grads["w"][pos] += (g if isinstance(g, Array) else Array(g))
        return grad


class LayerNorm(Layer):
    """Layer normalization over the last axis with learned scale/shift.

    Caches the normalized activations ``x_hat`` and inverse std so the
    backward pass can reuse the forward statistics.
    """

    def __init__(self, input_size: int) -> None:
        """Initialize ``w`` (scale) to ones and ``b`` (shift) to zeros."""
        super().__init__()
        self.params["w"] = Array.ones((input_size,))
        self.params["b"] = Array.zeros((input_size,))

    @staticmethod
    def _analytic_grads(
        upstream: Any,
        x_hat: Array,
        inv_std: Array,
        weight_data: Array,
    ) -> Tuple[Dict[str, Array], Array]:
        """Return LayerNorm parameter gradients and the input gradient."""
        grad = upstream.data if isinstance(upstream, Value) else upstream
        if not isinstance(grad, Array):
            grad = Array(grad)

        if grad.ndim <= 1:
            d_w = grad * x_hat
            d_b = grad
        else:
            axes = tuple(range(grad.ndim - 1))
            d_w = (grad * x_hat).sum(axis=axes)
            d_b = grad.sum(axis=axes)

        dx_hat = grad * weight_data
        mean1 = dx_hat.mean(axis=-1, keepdims=True)
        mean2 = (dx_hat * x_hat).mean(axis=-1, keepdims=True)
        d_x = inv_std * (dx_hat - mean1 - x_hat * mean2)
        return {"w": d_w, "b": d_b}, d_x

    def forward(self, input: Any, eps: float = 1e-5) -> Any:
        """Normalize the last axis and apply the affine transform as a graph node.

        Args:
            input: Input whose last axis is normalized.
            eps: Variance stabilizer inside the square root.

        Returns:
            A ``Value`` holding ``w * x_hat + b`` where
            ``x_hat = (x - mean) / sqrt(var + eps)``.
        """
        self._promote_params()
        value = self._as_value(input)
        self.input = value.data
        self._grad_mode = "graph"

        x = self.input
        self.eps = eps
        self.mean = x.mean(axis=-1, keepdims=True)
        self.var = ((x - self.mean) ** 2).mean(axis=-1, keepdims=True)
        self.inv_std = 1 / (self.var + eps).sqrt()
        self.x_hat = (x - self.mean) * self.inv_std

        weight = self.params["w"]
        bias = self.params["b"]
        x_hat, inv_std = self.x_hat, self.inv_std
        out_data = weight.data * x_hat + bias.data
        self.output = out_data

        def _backward():
            param_grads, input_grad = self._analytic_grads(
                out.grad, x_hat, inv_std, weight.data
            )
            weight.grad += param_grads["w"]
            bias.grad += param_grads["b"]
            value.grad += input_grad

        out = Value.from_op(
            out_data, (weight, bias, value), "LayerNorm", _backward
        )
        return out

    def backward(self, grad: Any) -> Any:
        """Compute manual parameter and input gradients for layer normalization.

        Graph training should use ``loss.backward()``; this method remains
        callable for the temporary manual compatibility path.

        Args:
            grad: Upstream gradient, same shape as the forward output.

        Returns:
            Gradient w.r.t. the (pre-normalization) input.
        """
        param_grads, input_grad = self._analytic_grads(
            grad,
            self.x_hat,
            self.inv_std,
            self._data(self.params["w"]),
        )
        for key, value in param_grads.items():
            self._set_grad(key, value)
        return input_grad


class Residual(Layer):
    """Residual wrapper adding ``fn(x)`` back onto the (raw) input.

    Attributes:
        fn: Wrapped layer whose output forms the residual branch.
    """

    def __init__(self, fn: Layer) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: Any, fx: Optional[Any] = None) -> Any:
        """Apply ``fn`` to ``x`` and return ``x + fx`` through the graph.

        Args:
            x: The residual stream.
            fx: Precomputed residual branch; computed via ``fn.forward(x)``
                when omitted.

        Returns:
            A ``Value`` holding ``x + fx``, the summed stream.
        """
        value = self._as_value(x)
        self.input = value.data
        self._grad_mode = "graph"
        if fx is None:
            fx = self.fn.forward(value)
        else:
            fx = self._as_value(fx)
        return value + fx

    def backward(self, grad: Any) -> Any:
        """Backprop through both residual branches for the manual path.

        Args:
            grad: Upstream gradient.

        Returns:
            ``grad + fn.backward(grad)`` — the identity branch plus the
            branch gradient.
        """
        grad = self._data(grad)
        return grad + self.fn.backward(grad)


class Attention(Layer):
    """Scaled dot-product (single-head) attention with hand-derived backward.

    Attributes:
        params["w"]: ``Q``/``K``/``V`` projection matrices ``(d_model, d_model)``.
        grads["w"]: Matching gradient dicts populated by ``backward``.
        d_model: Embedding dimensionality, used as the scale factor.
        softmax: Cached :class:`~snakeml.training.activations.Softmax` used on scores.
    """

    def __init__(self, window_size: int, d_model: int) -> None:
        """Initialize the (unused) window size and random Q/K/V projections."""
        super().__init__()
        self.params["w"] = {
            "Q": Array.randn((d_model, d_model)),
            "K": Array.randn((d_model, d_model)),
            "V": Array.randn((d_model, d_model)),
        }
        self.grads["w"] = {
            "Q": Array.zeros((d_model, d_model)),
            "K": Array.zeros((d_model, d_model)),
            "V": Array.zeros((d_model, d_model)),
        }
        self.d_model = d_model
        self.softmax = Softmax()

    @staticmethod
    def _analytic_grads(
        upstream: Any,
        X: Array,
        Q: Array,
        K: Array,
        V: Array,
        attention: Array,
        Wq: Array,
        Wk: Array,
        Wv: Array,
        scale: float,
    ) -> Tuple[Dict[str, Array], Array]:
        """Return attention projection gradients and the input gradient."""
        grad = upstream.data if isinstance(upstream, Value) else upstream
        if not isinstance(grad, Array):
            grad = Array(grad)

        dA = grad.matmul(V.T)
        dV = attention.T.matmul(grad)
        dS = Softmax._grad_data(attention, dA)
        dScores = dS / scale
        dQ = dScores.matmul(K)
        dK = dScores.T.matmul(Q)
        dX = (
            dQ.matmul(Wq.T)
            + dK.matmul(Wk.T)
            + dV.matmul(Wv.T)
        )
        return {
            "Q": X.T.matmul(dQ),
            "K": X.T.matmul(dK),
            "V": X.T.matmul(dV),
        }, dX

    def forward(self, X: Any) -> Any:
        """Compute the attention output ``softmax(QK^T / sqrt(d)) @ V``.

        Args:
            X: Input activations of shape ``(N, d_model)``.

        Returns:
            A ``Value`` holding the attended values of shape ``(N, d_model)``;
            intermediate ``Q, K, V, scores, attention`` are cached for the
            manual ``backward`` path.
        """
        self._promote_params()
        value = self._as_value(X)
        self.input = value.data
        self._grad_mode = "graph"

        W = self.params["w"]
        Wq, Wk, Wv = W["Q"], W["K"], W["V"]
        Q = value.data.matmul(Wq.data)
        K = value.data.matmul(Wk.data)
        V = value.data.matmul(Wv.data)
        scores = Q.matmul(K.T) / math.sqrt(self.d_model)
        attention = self.softmax._softmax_data(scores)
        out_data = attention.matmul(V)

        self.Q, self.K, self.V, self.scores, self.attention = (
            Q,
            K,
            V,
            scores,
            attention,
        )
        self.softmax.input = scores
        self.softmax.output = attention

        def _backward():
            param_grads, input_grad = self._analytic_grads(
                out.grad,
                value.data,
                Q,
                K,
                V,
                attention,
                Wq.data,
                Wk.data,
                Wv.data,
                math.sqrt(self.d_model),
            )
            Wq.grad += param_grads["Q"]
            Wk.grad += param_grads["K"]
            Wv.grad += param_grads["V"]
            value.grad += input_grad

        out = Value.from_op(
            out_data, (Wq, Wk, Wv, value), "Attention", _backward
        )
        return out

    def backward(self, grad: Any) -> Any:
        """Compute manual attention gradients for the temporary manual path.

        Populates ``grads["w"]`` for the ``Q``/``K``/``V`` projections and
        returns the gradient w.r.t. the input ``X``.

        Args:
            grad: Upstream gradient of the attended values.

        Returns:
            Gradient w.r.t. ``X``: the sum of the Q/K/V branch gradients.
        """
        W = self.params["w"]
        param_grads, input_grad = self._analytic_grads(
            grad,
            self.input,
            self.Q,
            self.K,
            self.V,
            self.attention,
            self._data(W["Q"]),
            self._data(W["K"]),
            self._data(W["V"]),
            math.sqrt(self.d_model),
        )
        for key, value in param_grads.items():
            self._set_grad(f"w.{key}", value)
        return input_grad


if __name__ == "__main__":
    att = Attention(3, 4)
    print(att.forward(Array.randn((3, 4))))
    print(att.backward(Array.randn((3, 4))))
