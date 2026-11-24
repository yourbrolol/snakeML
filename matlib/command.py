"""Deferred, ArrayLike-compatible commands.

A :class:`Command` records an operation rather than performing it. ArrayLike
metadata and operators return further commands; nothing is computed until
:meth:`Command.realize` is called (or an operation that cannot be deferred,
such as indexing, forces it).

This is the minimal version: commands resolve themselves recursively. Kernel
dispatch and device routing belong in the executor described in
``dev/refactor_matlib.md``.
"""

from __future__ import annotations

import operator
from typing import Any, Callable

__all__ = ["Command"]


def _method(name: str) -> Callable[..., Any]:
    """Build a deferred call to ``obj.name(*args, **kwargs)``."""

    def call(obj: Any, *args: Any, **kwargs: Any) -> Any:
        return getattr(obj, name)(*args, **kwargs)

    call.__name__ = name
    return call


def _resolve(value: Any, memo: dict, visiting: set) -> Any:
    """Resolve ``value``, evaluating referenced commands in dependency order."""
    if not isinstance(value, Command):
        return value
    key = id(value)
    if key in memo:
        return memo[key]
    if key in visiting:
        raise ValueError("cyclic command graph")
    visiting.add(key)
    args = tuple(_resolve(arg, memo, visiting) for arg in value.args)
    kwargs = {name: _resolve(arg, memo, visiting) for name, arg in value.kwargs.items()}
    result = value.func(*args, **kwargs)
    visiting.discard(key)
    memo[key] = result
    return result


class Command:
    """A deferred operation that behaves like an :class:`ArrayLike`."""

    def __init__(
        self,
        func: Callable[..., Any],
        *args: Any,
        owner: list | None = None,
        **kwargs: Any,
    ) -> None:
        self.func = func
        self.args = args
        self.kwargs = kwargs
        #: The general list this command belongs to; chained commands share it.
        self.owner = [] if owner is None else owner
        self.owner.append(self)

    def __repr__(self) -> str:
        name = getattr(self.func, "__name__", type(self.func).__name__)
        return f"{name}: args: {self.args}, kwargs: {self.kwargs}"

    def _append(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> "Command":
        """Append a new deferred call to our owner list and return it.

        Passing ``self`` in ``args`` is what makes the new command depend on
        this one: ``realize()`` resolves it first, then calls ``func``.
        """
        return Command(func, *args, owner=self.owner, **kwargs)

    def realize(self) -> Any:
        """Execute this command and everything it references."""
        return _resolve(self, {}, set())

    # -- metadata: deferred by appending further commands ------------------ #

    @property
    def data(self) -> "Command":
        return self._append(operator.attrgetter("data"), self)

    @property
    def shape(self) -> "Command":
        return self._append(operator.attrgetter("shape"), self)

    @property
    def ndim(self) -> "Command":
        return self._append(operator.attrgetter("ndim"), self)

    @property
    def size(self) -> "Command":
        return self._append(operator.attrgetter("size"), self)

    @property
    def dtype(self) -> "Command":
        return self._append(operator.attrgetter("dtype"), self)

    # -- operations that cannot be deferred -------------------------------- #

    def __getitem__(self, key: Any) -> Any:
        return self.realize()[key]

    def __iter__(self) -> Any:
        return iter(self.realize())

    def __len__(self) -> int:
        return len(self.realize())

    def __bool__(self) -> bool:
        return bool(self.realize())

    def tolist(self) -> Any:
        return self.realize().tolist()


def _binary(func: Callable[..., Any]) -> Callable[["Command", Any], "Command"]:
    def method(self: "Command", other: Any) -> "Command":
        return self._append(func, self, other)

    return method


def _unary(name: str) -> Callable[["Command"], "Command"]:
    def method(self: "Command") -> "Command":
        return self._append(_method(name), self)

    return method


def _reduction(name: str) -> Callable[..., "Command"]:
    def method(
        self: "Command", axis: Any = None, keepdims: bool = False
    ) -> "Command":
        return self._append(_method(name), self, axis, keepdims)

    return method


def _binary_method(name: str) -> Callable[["Command", Any], "Command"]:
    def method(self: "Command", other: Any) -> "Command":
        return self._append(_method(name), self, other)

    return method


# -- arithmetic ------------------------------------------------------------ #

for _name, _func in {
    "__add__": operator.add,
    "__radd__": lambda a, b: operator.add(b, a),
    "__sub__": operator.sub,
    "__rsub__": lambda a, b: operator.sub(b, a),
    "__mul__": operator.mul,
    "__rmul__": lambda a, b: operator.mul(b, a),
    "__truediv__": operator.truediv,
    "__rtruediv__": lambda a, b: operator.truediv(b, a),
    "__pow__": operator.pow,
    "__rpow__": lambda a, b: operator.pow(b, a),
    "__matmul__": operator.matmul,
    "__rmatmul__": lambda a, b: operator.matmul(b, a),
}.items():
    setattr(Command, _name, _binary(_func))

Command.__neg__ = _unary("__neg__")
Command.__abs__ = _unary("__abs__")
Command.abs = _unary("abs")

# -- unary math ------------------------------------------------------------ #

for _name in (
    "exp",
    "log",
    "log2",
    "log10",
    "sqrt",
    "square",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "floor",
    "ceil",
    "sign",
    "trace",
):
    setattr(Command, _name, _unary(_name))


def _round(self: "Command", ndigits: Any = None) -> "Command":
    return self._append(_method("round"), self, ndigits)


Command.round = _round

# -- reductions ------------------------------------------------------------ #

for _name in ("sum", "mean", "max"):
    setattr(Command, _name, _reduction(_name))

# -- shape manipulation ---------------------------------------------------- #


def _reshape(self: "Command", *shape: Any) -> "Command":
    return self._append(_method("reshape"), self, *shape)


def _transpose(self: "Command", *axes: Any) -> "Command":
    return self._append(_method("transpose"), self, *axes)


def _squeeze(self: "Command", axis: Any = None) -> "Command":
    return self._append(_method("squeeze"), self, axis)


Command.reshape = _reshape
Command.transpose = _transpose
Command.squeeze = _squeeze

# -- linear algebra -------------------------------------------------------- #

for _name in ("matmul", "matvec", "inner", "outer"):
    setattr(Command, _name, _binary_method(_name))


def _dot(self: "Command", other: Any, axes: Any = 1) -> "Command":
    return self._append(_method("dot"), self, other, axes=axes)


Command.dot = _dot


if __name__ == "__main__":
    def add(a, b):
        return Command(operator.add, a, b)

    cmd = add(1, 2)
    print(cmd)
    print(cmd.realize())
    print((cmd + cmd).realize())
