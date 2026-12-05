from __future__ import annotations

import math
from typing import Any, Optional

from snakeml.structs import Array


def _unbroadcast(grad: Any, target: Array) -> Array:
    target_shape = tuple(target.shape)
    if not isinstance(grad, Array):
        return Array.full(target_shape, grad)

    # Array.sum(axis=0) can collapse to a Python scalar, so re-wrap after
    # each reduction before inspecting ndim again.
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
        if not isinstance(grad, Array):
            grad = Array(grad)

    while grad.ndim < len(target_shape):
        grad = grad.unsqueeze(0)

    for axis, size in enumerate(target_shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
            if not isinstance(grad, Array):
                grad = Array(grad)
    return grad


def _reshape_like(grad: Array, target: Array) -> Array:
    if grad.shape != target.shape:
        return grad.reshape(target.shape)
    return grad


def _diag_matrix(values: Array, shape: tuple) -> Array:
    flat = list(values.flatten())
    rows, cols = shape
    return Array(
        [
            [flat[i] if i == j and i < len(flat) else 0 for j in range(cols)]
            for i in range(rows)
        ]
    )


def _diag_mask(shape: tuple) -> Array:
    rows, cols = shape
    return Array([[1 if i == j else 0 for j in range(cols)] for i in range(rows)])


def _expand_reduced(grad: Array, axis: Any, keepdims: bool) -> Array:
    if axis is None:
        return grad
    return grad if keepdims else grad.unsqueeze(axis)


def _extreme_backward(
    value: Any, out: Any, data: Any, axis: Any, keepdims: bool
) -> None:
    # Creates a mask where each 1 means that the element was chosen
    mask = value.data == data
    g = _expand_reduced(out.grad, axis, keepdims)
    count = mask.sum() if axis is None else mask.sum(axis=axis, keepdims=True)
    # Distributes the gradient over the mask, so only chosen values affect it
    value.grad += mask * (g / count)


class ValueMathOps:
    data: Array
    grad: Array
    requires_grad: bool
    _backward: Any

    # WARN: _backward might be taking some space in places where you don't need requires_grad. Later to be investigated.

    def _coerce(self, other: Any):
        """Wraps an Array into a ValueMathOps / Value."""
        if isinstance(other, ValueMathOps):
            return other
        cls: Any = self.__class__
        return cls(other if isinstance(other, Array) else Array(other))

    def _make(self, data: Any, children: tuple, op: str):
        """Creates a new class, with proper requires_grad."""
        cls: Any = self.__class__
        return cls(
            data,
            requires_grad=any(child.requires_grad for child in children),
            _children=children,
            _op=op,
        )

    def detach(self):
        """Return a value sharing ``data`` but detached from the graph."""
        return self.__class__(self.data, requires_grad=False, _op="detach")

    def _update_in_place(self, other: Any, op: Any):
        """Mutate ``data`` without recording a graph node.

        Intended for optimizer updates after ``backward()`` has already run.
        The stored gradient is cleared because it no longer describes the
        updated data.
        """
        other = self._coerce(other)
        self.data = op(self.data, other.data)
        # Zero in place so any layer.grads alias to this buffer stays live.
        self.grad *= 0
        return self

    def __iadd__(self, other):
        return self._update_in_place(other, lambda a, b: a + b)

    def __isub__(self, other):
        return self._update_in_place(other, lambda a, b: a - b)

    def __imul__(self, other):
        return self._update_in_place(other, lambda a, b: a * b)

    def __itruediv__(self, other):
        return self._update_in_place(other, lambda a, b: a / b)

    # ----------------------------------------------------------------- #
    # Arithmetic
    # ----------------------------------------------------------------- #

    def __add__(self, other):
        other = self._coerce(other)
        out = self._make(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data)
            other.grad += _unbroadcast(out.grad, other.data)

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        other = self._coerce(other)
        out = self._make(self.data - other.data, (self, other), "-")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data)
            other.grad -= _unbroadcast(out.grad, other.data)

        out._backward = _backward
        return out

    def __rsub__(self, other):
        return self._coerce(other).__sub__(self)

    def __mul__(self, other):
        other = self._coerce(other)
        out = self._make(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += _unbroadcast(other.data * out.grad, self.data)
            other.grad += _unbroadcast(self.data * out.grad, other.data)

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = self._coerce(other)
        out = self._make(self.data / other.data, (self, other), "/")

        def _backward():
            self.grad += _unbroadcast(out.grad / other.data, self.data)
            other.grad -= _unbroadcast(
                out.grad * self.data / (other.data**2), other.data
            )

        out._backward = _backward
        return out

    def __rtruediv__(self, other):
        return self._coerce(other).__truediv__(self)

    def __pow__(self, other):
        other = self._coerce(other)
        out = self._make(self.data**other.data, (self, other), "**")

        def _backward():
            self.grad += _unbroadcast(
                other.data * (self.data ** (other.data - 1)) * out.grad, self.data
            )
            if other.requires_grad:
                other.grad += _unbroadcast(
                    out.data * self.data.log() * out.grad, other.data
                )

        out._backward = _backward
        return out

    def __rpow__(self, other):
        return self._coerce(other).__pow__(self)

    def __neg__(self):
        out = self._make(-self.data, (self,), "neg")

        def _backward():
            self.grad -= out.grad

        out._backward = _backward
        return out

    def __abs__(self):
        out = self._make(abs(self.data), (self,), "abs")

        def _backward():
            self.grad += out.grad * self.data.sign()

        out._backward = _backward
        return out

    def abs(self):
        return self.__abs__()

    # ----------------------------------------------------------------- #
    # Unary math
    # ----------------------------------------------------------------- #

    def _unary(self, name: str, backward, op: str):
        out = self._make(getattr(self.data, name)(), (self,), op)

        def _backward():
            self.grad += backward(out) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        return self._unary("exp", lambda out: out.data, "exp")

    def log(self):
        return self._unary("log", lambda out: 1.0 / self.data, "log")

    def log2(self):
        return self._unary("log2", lambda out: 1.0 / (self.data * math.log(2)), "log2")

    def log10(self):
        return self._unary(
            "log10", lambda out: 1.0 / (self.data * math.log(10)), "log10"
        )

    def sqrt(self):
        return self._unary("sqrt", lambda out: 1.0 / (2.0 * out.data), "sqrt")

    def square(self):
        out = self._make(self.data.square(), (self,), "square")

        def _backward():
            self.grad += 2.0 * self.data * out.grad

        out._backward = _backward
        return out

    def sin(self):
        return self._unary("sin", lambda out: self.data.cos(), "sin")

    def cos(self):
        return self._unary("cos", lambda out: -self.data.sin(), "cos")

    def tan(self):
        return self._unary("tan", lambda out: 1.0 + out.data**2, "tan")

    def asin(self):
        return self._unary(
            "asin", lambda out: 1.0 / (1.0 - self.data**2).sqrt(), "asin"
        )

    def acos(self):
        return self._unary(
            "acos", lambda out: -1.0 / (1.0 - self.data**2).sqrt(), "acos"
        )

    def atan(self):
        return self._unary("atan", lambda out: 1.0 / (1.0 + self.data**2), "atan")

    def atan2(self, other):
        other = self._coerce(other)
        out = self._make(self.data.atan2(other.data), (self, other), "atan2")

        def _backward():
            denom = self.data**2 + other.data**2
            self.grad += _unbroadcast(out.grad * other.data / denom, self.data)
            other.grad -= _unbroadcast(out.grad * self.data / denom, other.data)

        out._backward = _backward
        return out

    def sinh(self):
        return self._unary("sinh", lambda out: self.data.cosh(), "sinh")

    def cosh(self):
        return self._unary("cosh", lambda out: self.data.sinh(), "cosh")

    def tanh(self):
        out = self._make(self.data.tanh(), (self,), "tanh")

        def _backward():
            self.grad += (1.0 - out.data**2) * out.grad

        out._backward = _backward
        return out

    # ----------------------------------------------------------------- #
    # Activations
    # ----------------------------------------------------------------- #

    def relu(self):
        out = self._make(self.data.clip(min_value=0), (self,), "relu")

        def _backward():
            self.grad += out.grad * (self.data > 0)

        out._backward = _backward
        return out

    def sigmoid(self):
        out = self._make(1.0 / (1.0 + (-self.data).exp()), (self,), "sigmoid")

        def _backward():
            self.grad += out.data * (1.0 - out.data) * out.grad

        out._backward = _backward
        return out

    # ----------------------------------------------------------------- #
    # Non-differentiable (zero gradient)
    # ----------------------------------------------------------------- #

    def floor(self):
        out = self._make(self.data.floor(), (self,), "floor")
        out._backward = lambda: None
        return out

    def ceil(self):
        out = self._make(self.data.ceil(), (self,), "ceil")
        out._backward = lambda: None
        return out

    def round(self, ndigits: Optional[int] = None):
        out = self._make(self.data.round(ndigits), (self,), "round")
        out._backward = lambda: None
        return out

    def __round__(self, ndigits: Optional[int] = None):
        return self.round(ndigits)

    def sign(self):
        out = self._make(self.data.sign(), (self,), "sign")
        out._backward = lambda: None
        return out

    def clip(
        self,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
    ):
        if min_value is None and max_value is None:
            raise ValueError("clip requires at least one bound")
        data = self.data.clip(min_value=min_value, max_value=max_value)
        out = self._make(data, (self,), "clip")

        def _backward():
            self.grad += out.grad * (self.data == data)

        out._backward = _backward
        return out

    # ----------------------------------------------------------------- #
    # Reductions
    # ----------------------------------------------------------------- #

    def sum(self, axis=None, keepdims=False):
        data = self.data.sum(axis=axis, keepdims=keepdims)
        out = self._make(data, (self,), "sum")

        def _backward():
            self.grad += _expand_reduced(out.grad, axis, keepdims)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        data = self.data.mean(axis=axis, keepdims=keepdims)
        out = self._make(data, (self,), "mean")

        def _backward():
            n = self.data.size if axis is None else self.data.shape[axis]

            self.grad += _expand_reduced(out.grad / n, axis, keepdims)

        out._backward = _backward
        return out

    # NOTE: _extreme_backward might waste computing power here

    def max(self, axis=None, keepdims=False):
        data = self.data.max(axis=axis, keepdims=keepdims)
        out = self._make(data, (self,), "max")

        out._backward = lambda: _extreme_backward(
            self, out=out, data=data, axis=axis, keepdims=keepdims
        )
        return out

    def min(self, axis=None, keepdims=False):
        data = self.data.min(axis=axis, keepdims=keepdims)
        out = self._make(data, (self,), "min")

        out._backward = lambda: _extreme_backward(
            self, out=out, data=data, axis=axis, keepdims=keepdims
        )
        return out

    def argmax(self, axis=None, keepdims=False):
        data = self.data.argmax(axis=axis, keepdims=keepdims)
        out = self._make(data, (self,), "argmax")

        out._backward = lambda: self.grad + out.grad
        return out

    def argmin(self, axis=None, keepdims=False):
        data = self.data.argmin(axis=axis, keepdims=keepdims)
        out = self._make(data, (self,), "argmin")

        out._backward = lambda: self.grad + out.grad
        return out

    # ----------------------------------------------------------------- #
    # Shape
    # ----------------------------------------------------------------- #

    def reshape(self, *shape):
        data = self.data.reshape(*shape)
        out = self._make(data, (self,), "reshape")
        # TODO: perhaps add a orig_shape var here since data could be mutated later

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def transpose(self, *axes):
        # NOTE: neg axes don't work. Rather a matlib error than autograd
        data = self.data.transpose(*axes)
        out = self._make(data, (self,), "transpose")

        def _backward():
            # Basically an argsort one liner
            dims = (
                axes[0]
                if len(axes) == 1 and isinstance(axes[0], (tuple, list))
                else axes
            )
            if not dims:
                dims = tuple(range(self.data.ndim - 1, -1, -1))
            inv_axes = tuple(dims.index(i) for i in range(len(dims)))
            self.grad += out.grad.transpose(inv_axes)

        out._backward = _backward
        return out

    def squeeze(self, axis=None):
        data = self.data.squeeze(axis)
        out = self._make(data, (self,), "squeeze")

        def _backward():
            if axis is None:
                dropped = (
                    index for index, dim in enumerate(self.data.shape) if dim == 1
                )
            else:
                dropped = axis
            self.grad += out.grad.unsqueeze(dropped)

        out._backward = _backward
        return out

    @property
    def T(self):
        """Transpose the last two axes."""
        out = self._make(self.data.T, (self,), "T")

        def _backward():
            self.grad += out.grad.T

        out._backward = _backward
        return out

    def flatten(self):
        """Flatten to one dimension, remembering the original shape."""
        out = self._make(self.data.flatten(), (self,), "flatten")

        def _backward():
            self.grad += out.grad.reshape(self.data.shape)

        out._backward = _backward
        return out

    def unsqueeze(self, axis):
        """Insert a length-one axis."""
        out = self._make(self.data.unsqueeze(axis), (self,), "unsqueeze")

        def _backward():
            self.grad += out.grad.squeeze(axis)

        out._backward = _backward
        return out

    def __getitem__(self, key):
        """Select elements, scattering gradients back to the selected slots."""
        out = self._make(self.data[key], (self,), "getitem")

        def _backward():
            self.grad[key] += out.grad

        out._backward = _backward
        return out

    # ----------------------------------------------------------------- #
    # Linear algebra
    # ----------------------------------------------------------------- #

    def __matmul__(self, other):
        other = self._coerce(other)
        out = self._make(self.data.matmul(other.data), (self, other), "@")

        def _backward():
            grad = out.grad
            a, b = self.data, other.data
            a_ndim, b_ndim = a.ndim, b.ndim

            # FIX: Opencode what the fuck are these if's???

            if a_ndim == 0 and b_ndim == 0:
                self.grad += grad * b
                other.grad += grad * a
            elif a_ndim == 0:
                self.grad += (grad * b).sum()
                other.grad += _unbroadcast(grad * a, b)
            elif b_ndim == 0:
                self.grad += _unbroadcast(grad * b, a)
                other.grad += (grad * a).sum()
            elif a_ndim == 1 and b_ndim == 1:
                self.grad += grad * b
                other.grad += grad * a
            elif a_ndim == 2 and b_ndim == 1:
                self.grad += grad.outer(b)
                other.grad += a.T.matmul(grad)
            elif a_ndim == 1 and b_ndim == 2:
                self.grad += b.matmul(grad)
                other.grad += a.outer(grad)
            elif a_ndim == 2 and b_ndim == 2:
                self.grad += grad.matmul(b.T)
                other.grad += a.T.matmul(grad)
            else:
                raise NotImplementedError(
                    f"matmul backward not implemented for ranks {a_ndim} and {b_ndim}"
                )

        out._backward = _backward
        return out

    def __rmatmul__(self, other):
        return self._coerce(other).__matmul__(self)

    def matmul(self, other):
        return self.__matmul__(other)

    def matvec(self, other):
        return self.__matmul__(other)

    def dot(self, other, axes=1):
        if axes != 1:
            raise NotImplementedError("dot only supports axes=1")
        return self.__matmul__(other)

    def inner(self, other):
        return self.dot(other)

    def outer(self, other):
        other = self._coerce(other)
        out = self._make(self.data.outer(other.data), (self, other), "outer")

        def _backward():
            grad = out.grad
            self.grad += _reshape_like(grad.matmul(other.data.flatten()), self.data)
            other.grad += _reshape_like(self.data.flatten().matmul(grad), other.data)

        out._backward = _backward
        return out

    def trace(self):
        out = self._make(self.data.trace(), (self,), "trace")

        def _backward():
            self.grad += out.grad * _diag_mask(self.data.shape)

        out._backward = _backward
        return out

    def diag(self):
        out = self._make(self.data.diag(), (self,), "diag")
        source_ndim = self.data.ndim

        def _backward():
            if source_ndim == 1:
                self.grad += out.grad.diagonal()
            else:
                self.grad += _diag_matrix(out.grad, self.data.shape)

        out._backward = _backward
        return out

    def diagonal(self):
        out = self._make(self.data.diagonal(), (self,), "diagonal")

        def _backward():
            self.grad += _diag_matrix(out.grad, self.data.shape)

        out._backward = _backward
        return out

    def inverse(self):
        data = 1.0 / self.data if self.data.ndim == 0 else self.data.inverse()
        out = self._make(data, (self,), "inverse")

        def _backward():
            if self.data.ndim == 0:
                self.grad -= out.grad / (self.data**2)
            else:
                transposed = out.data.T
                self.grad -= transposed.matmul(out.grad).matmul(transposed)

        out._backward = _backward
        return out

    def pinv(self):
        return self.inverse()

    def det(self):
        data = self.data if self.data.ndim == 0 else self.data.det()
        out = self._make(data, (self,), "det")

        def _backward():
            if self.data.ndim == 0 or self.data.shape == (1, 1):
                self.grad += out.grad
            else:
                self.grad += out.grad * out.data * self.data.inverse().T

        out._backward = _backward
        return out

    def solve(self, other):
        other = self._coerce(other)
        a, b = self.data, other.data
        data = b / a if a.ndim == 0 else a.solve(b)
        out = self._make(data, (self, other), "solve")

        def _backward():
            grad = out.grad
            inverse = 1.0 / a if a.ndim == 0 else a.inverse()
            db = _unbroadcast(inverse.T.matmul(grad), b)
            da = -db.outer(out.data)
            self.grad += _reshape_like(da, a)
            other.grad += db

        out._backward = _backward
        return out

    def cross(self, other):
        other = self._coerce(other)
        out = self._make(self.data.cross(other.data), (self, other), "cross")

        def _backward():
            self.grad += other.data.cross(out.grad)
            other.grad += out.grad.cross(self.data)

        out._backward = _backward
        return out

    # ----------------------------------------------------------------- #
    # Decompositions
    # ----------------------------------------------------------------- #

    # WARN: not entirely sure the thing my agent just wrote works, needs review

    def _as_matrix(self, data):
        return data if data.ndim >= 2 else data.reshape(1, 1)

    def cholesky(self):
        data = self._as_matrix(self.data)
        out = self._make(self.data.cholesky(), (self,), "cholesky")

        def _backward():
            L = self._as_matrix(out.data)
            gL = self._as_matrix(out.grad)
            s = L.T.matmul(gL)
            diag = _diag_matrix(s.diagonal(), L.shape)
            phi = (
                s * (Array.ones(L.shape) - Array.triu(Array.ones(L.shape), 1))
                - 0.5 * diag
            )
            Linv = L.inverse()
            grad_a = Linv.T.matmul(phi).matmul(Linv)
            grad_a = 0.5 * (grad_a + grad_a.T)
            self.grad += _reshape_like(grad_a, self.data)

        out._backward = _backward
        return out

    def svd(self):
        out = self._make(self.data.svd(), (self,), "svd")

        def _backward():
            # Universal SVD backward for out.data/out.grad as (U, S, Vh) or (U, S, V).
            U, S, Vh = out.data
            gU, gS, gVh = out.grad
            U = self._as_matrix(U)
            Vh = self._as_matrix(Vh)
            V = Vh.T
            gU = self._as_matrix(gU) if gU is not None else Array.zeros(U.shape)
            gVh = self._as_matrix(gVh) if gVh is not None else Array.zeros(Vh.shape)
            gV = gVh.T
            if isinstance(gS, Array):
                gS_mat = _diag_matrix(
                    gS if gS.ndim == 1 else gS.diagonal(), (U.shape[1], V.shape[1])
                )
            else:
                gS_mat = Array.zeros((U.shape[1], V.shape[1]))

            s = S if isinstance(S, Array) else Array(S)
            s_vec = s if s.ndim == 1 else s.diagonal()
            n = s_vec.shape[0] if s_vec.ndim == 1 else len(s_vec.tolist())
            s_list = s_vec.tolist() if hasattr(s_vec, "tolist") else list(s_vec)
            F = Array(
                [
                    [
                        0 if i == j else 1.0 / (s_list[j] ** 2 - s_list[i] ** 2)
                        for j in range(n)
                    ]
                    for i in range(n)
                ]
            )
            eye_k = _diag_mask((n, n))
            Ut_gU = U.T.matmul(gU)
            Vt_gV = V.T.matmul(gV)
            term_u = F * (Ut_gU - Ut_gU.T)
            term_v = F * (Vt_gV - Vt_gV.T)
            middle = gS_mat + (term_u + term_v) * _diag_matrix(s_vec, (n, n))
            grad_a = U.matmul(middle).matmul(V.T)
            skew = 0.5 * (Ut_gU - Ut_gU.T) - 0.5 * (Vt_gV - Vt_gV.T)
            grad_a += U.matmul(skew / _diag_matrix(s_vec, (n, n))).matmul(V.T)
            self.grad += _reshape_like(grad_a, self.data)

        out._backward = _backward
        return out

    def qr(self):
        out = self._make(self.data.qr(), (self,), "qr")

        def _backward():
            # Universal QR backward for out.data/out.grad as (Q, R).
            Q, R = out.data
            gQ, gR = out.grad
            Q = self._as_matrix(Q)
            R = self._as_matrix(R)
            gQ = self._as_matrix(gQ) if gQ is not None else Array.zeros(Q.shape)
            gR = self._as_matrix(gR) if gR is not None else Array.zeros(R.shape)
            M = R.matmul(gR.T) - gQ.T.matmul(Q)
            tril = M * (Array.ones(M.shape) - Array.triu(Array.ones(M.shape), 1))
            strict_lower = tril - _diag_matrix(tril.diagonal(), M.shape)
            copyltu = strict_lower - strict_lower.T
            rhs = gQ + Q.matmul(copyltu)
            grad_a = rhs.matmul(R.T.inverse())
            self.grad += _reshape_like(grad_a, self.data)

        out._backward = _backward
        return out

    def eig(self):
        out = self._make(self.data.eig(), (self,), "eig")

        def _backward():
            # Universal eig backward for out.data/out.grad as (w, V) with A V = V diag(w).
            w, V = out.data
            gw, gV = out.grad
            V = self._as_matrix(V)
            gV = self._as_matrix(gV) if gV is not None else Array.zeros(V.shape)
            w_arr = w if isinstance(w, Array) else Array(w)
            w_vec = w_arr if w_arr.ndim == 1 else w_arr.diagonal()
            n = V.shape[0]
            w_list = w_vec.tolist() if hasattr(w_vec, "tolist") else list(w_vec)
            F = Array(
                [
                    [0 if i == j else 1.0 / (w_list[j] - w_list[i]) for j in range(n)]
                    for i in range(n)
                ]
            )
            Vinv = V.inverse()
            gw_diag = _diag_matrix(gw if isinstance(gw, Array) else Array(gw), (n, n))
            mid = F * (V.T.matmul(gV)) + gw_diag
            grad_a = Vinv.T.matmul(mid).matmul(V.T)
            self.grad += _reshape_like(grad_a, self.data)

        out._backward = _backward
        return out
