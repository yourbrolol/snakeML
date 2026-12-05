# Quick start

## Install

```bash
git clone https://github.com/yourbrolol/SnakeML.git
cd SnakeML
python -m pip install .
```

Dependencies: **none** (`pytest` for running tests).

## Train your first model

Everything lives in plain packages — add the repo root to your path (or `pip install -e .`) and go:

```python
from structs import Array
from training import Sequential, Linear, ReLU
from training.criterions import MSE
from training.optimizers import Adam

# tiny regression problem: y = x0 + x1
X = [
    [0, 0], [0, 1], [1, 0], [1, 1], [2, 3], [4, 1],
]
Y = [[0], [1], [1], [2], [5], [5]]

model = Sequential([Linear(2, 4), ReLU(), Linear(4, 1)])
opt = Adam(model.layers, lr=0.01)
crit = MSE()

for step in range(500):
    opt.zero_grad()
    y_pred = model.forward(X)          # returns a Value graph
    loss = crit.forward(y_pred, Array(Y))
    loss.backward()                    # walk the graph
    opt.step()

print(model.forward([3, 4]).data)   # ~ [[7]]
```

!!! note
    Pass `model.layers` — not `model` — to the optimizer. `Sequential` doesn't
    implement `params`/`grads`; the optimizer reads them off each `Layer`.

## Graph training

Forward passes are graph-first: every layer returns an `autograd.Value`, even
when you pass a plain `Array` or list. Parameters are promoted to
`Value(requires_grad=True)` on first use, and `layer.grads[key]` aliases
`param.grad`, so optimizers read one gradient store.

```python
from autograd import Value
from training import Linear
from training.criterions import MSE
from training.optimizers import SGD

model = Linear(2, 1)
opt = SGD([model], lr=0.01)
crit = MSE()

x = Value([1.0, 2.0])
y = Array([3.0])

for _ in range(10):
    opt.zero_grad()
    pred = model.forward(x)
    loss = crit.forward(pred, y)
    loss.backward()
    opt.step()
```

Handwritten `layer.backward(...)` methods remain callable during the
transition, but they are no longer wired into `Sequential` or the training
loop. `Sequential.backward(...)` raises; use `loss.backward()`.

## What just happened

1. `model.forward(X)` walks the layers left-to-right, building a graph.
2. `loss.backward()` walks that graph backwards and accumulates parameter and input gradients.
3. `opt.step()` updates `params[key] -= lr * grad` (recursively, so nested dicts work too).
4. `opt.zero_grad()` clears each layer's gradient buffers in place at the top of every iteration, keeping the graph aliases valid.

## Using the Array

`Array` behaves like a mini NumPy: NumPy-style indexing, broadcasting arithmetic, reshaping, reductions, linalg:

```python
from structs import Array

a = Array([[1, 2], [3, 4]])
a.shape          # (2, 2)
a[1, 0]          # 3
a[:, 1]          # Array([[2], [4]])
a + a            # elementwise, NumPy-style broadcasting
a.matmul(a)      # batched matrix multiply
a.sum(axis=0)    # Array([4, 6])
a.reshape(-1)    # Array([[1], [2], [3], [4]])
Array.zeros((2, 3))
Array.randn((2, 2))
```

## Contribute

Contribute to SnakeML today on GitHub! See the repo's `tests/` for runnable examples and [Quick start (dev)](quickstart-dev.md) for the internals tour.
