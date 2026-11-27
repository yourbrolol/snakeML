from structs import Array

from .mixins import ValueMixins


class Value(ValueMixins):
    def __init__(
        self,
        data,
        requires_grad: bool = False,
        _children: tuple = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = data if isinstance(data, Array) else Array(data)
        self.grad = Array.zeros(self.data.shape)
        self._backward = lambda: None
        self.requires_grad = requires_grad
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def _topological_nodes(self):
        """Return every node reachable from this one, parents last."""
        # TODO: swap recursion for while loop because stackoverflow exists
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        return topo

    def backward(self, seed=None):
        """Accumulate gradients backwards from this value.

        Args:
            seed: Starting gradient for this value. Defaults to ones matching
                ``self.shape``. Scalars are broadcast; an ``Array`` must match
                the value's shape. The seed replaces this value's stored
                gradient, while parent gradients accumulate across calls until
                ``zero_grad()`` is used.
        """
        if seed is None:
            seed_grad = Array.ones(self.data.shape)
        elif isinstance(seed, Array):
            if seed.shape != self.data.shape:
                raise ValueError(
                    f"seed shape {seed.shape} does not match value shape "
                    f"{self.data.shape}"
                )
            seed_grad = seed
        else:
            seed_grad = Array.full(self.data.shape, seed)

        self.grad = seed_grad
        for node in reversed(self._topological_nodes()):
            if node.requires_grad:
                node._backward()

    def zero_grad(self):
        """Clear stored gradients on this value and every reachable parent."""
        for node in self._topological_nodes():
            node.grad = Array.zeros(node.data.shape)

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> str:
        return self.data.dtype

    def __repr__(self) -> str:
        return f"Value(data={self.data})"


if __name__ == "__main__":
    x, w, b = Value(1, False), Value(3, True), Value(5, True)
    y = w * x + b
    y.backward()
    print(w.grad, x.grad, b.grad)
