from structs import Array

from .mixins import ValueMixins


class Value(ValueMixins):
    def __init__(
        self,
        data,
        requires_grad: bool = False,
        seed: float = 0,
        _children: tuple = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = data if isinstance(data, Array) else Array(data)
        self.grad = Array.full(self.data.shape, seed)
        self._backward = lambda: None
        self.requires_grad = requires_grad
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def backward(self):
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

        self.grad = Array.ones(self.data.shape)
        for node in reversed(topo):
            if node.requires_grad:
                node._backward()

    def zero_grad(self, seed: float = 0):
        self.grad = Array.full(self.data.shape, seed)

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
