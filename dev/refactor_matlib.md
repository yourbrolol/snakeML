# matlib refactor — design spec

This is the design for the new `matlib` test package. `matlib_old` stays as-is; it is the reference for *kernel loading*, not for dispatch philosophy. This document is a spec only — no implementation is requested here.

## 1. Context and current state

- New `matlib` currently contains only `ops.py` (a `route` decorator, `_loaded` cache, one dummy `add`), `kernels/native/ops.py` (dummy `add`), an empty `matlib/__init__.py`, and no `kernels/__init__.py`.
- Callers depend on a **flat API**: `matlib.exp(x)`, `matlib.matmul(a, b)`, `from matlib import normal`. See `structs/array/*.py` and `training/{activations,initializers}.py`. Flat functions must remain.
- `ArrayLike` (`structs/arraylike.py`) is an ndarray protocol: `data`, `shape`, `ndim`, `size`, `dtype`, operators, and ndarray methods. It carries **no differentiability obligation**.

## 2. Locked decisions

- Everything is an `ArrayLike`. Input is never dispatch-selected by representation.
- Each kernel primitive has exactly **two completion branches**: native `Array` (Buffer-backed) and generic `ArrayLike` (ndim-indexable, internal storage may not be a Buffer).
- No general kernel. ndim-0 and shape-`(1,)` values still go through `Array` — no separate scalar path.
- Device is the only dispatch axis. Kernels live in `kernels/`; users add/remove one by dropping in a folder and changing a device variable. No auto-discovery in v1.
- `Command` is Promise-like and **deferred by default**; `now=True` gives immediate execution.
- `Command` **behaves like an `ArrayLike`** (transparent promise): metadata and operators are proxied by appending commands, not by computing.
- Commands may reference earlier commands' results — **references only**, resolved at realize time.
- The general list is a list (or custom class) containing lists of Commands for independent work. Sublists inherit the parent's device if realized; no override.
- `realize()` routes the whole structure to the kernel.
- Realization **executes**: the whole command list is handed to the device kernel, which maps general ops to its own primitives and runs them — sequentially on CPU, in bulk on GPU (later). The user never has to care for this.
- Cache: `_loaded[device] = (module, execution_list)`, built once on first use. The general list is the op vocabulary; each kernel's execution list is its realization table over that vocabulary.
- Device variable is read **per call**, never captured at decoration time (the old static-default bug).

## 3. Components

- `matlib/ops.py` — flat public functions. Each builds a `Command`, places it on a list, and returns it; `now=True` realizes a one-command list immediately and returns the value.
- `matlib/commands.py` — `Command` record and the general-list container.
- `matlib/executor.py` — `execute(commands, device=...)`, the `_loaded` cache, and `realize()`.
- `matlib/kernels/<device>/` — primitives plus that device's `execution_list` and a single `run(commands)` entry point.
- `matlib/kernels/__init__.py` — explicit package and the device registry/variable.
(add or remove as needed)

## 4. Command semantics (derived rules)

- Fields: `op`, `args`, `kwargs`, metadata (`shape`, `ndim`, `size`, `dtype`), and owning list.
- An arg may be another `Command`; at realize time, referenced commands are resolved first (dependency order within the list). Cycles are invalid. (could have declared it an graph but not for v1)
- `shape`/`ndim`/`size`/`dtype` and all `ArrayLike` operators/methods append further commands and return new commands.
- Operations that cannot be deferred (`tolist()`, indexing, truthiness, iteration) force realization of that command first, then delegate to the concrete result.
- `_wrap_result` in `structs/array/utils_helpers/buffer_core.py` passes non-list values through, so Array methods will naturally return `Command` objects. This is intended.

## 5. Kernel contract

- `execution_list`: mapping from general op name (e.g. `"transpose"`) to device primitives. One general op may expand into several primitives.
- `run(commands)`: receives the full list (including sublists), realizes commands in dependency order, then executes. CPU executes sequentially; GPU bulk execution is a later concern.
- Each primitive starts with the single `Array` vs `ArrayLike` branch. There are no shared/general kernels.

## 6. Non-goals for v1

Full UOp graph IR, fusion, result memoization, cross-device routing, GPU bulk path, extra-module discovery beyond the drop-in file, cross-list references.

## 7. Tests

Only module-loading behavior: one import per device, cache reuse, execution-list completeness against the general vocabulary, unknown-device handling. Operations remain tested through `Array`.

Stale imports must be repointed when the new API lands:
- `from matlib import protocol as matlib` in `structs/array/{ops,stats,shape}.py` and `structs/array/utils_helpers/buffer_combine.py`
- `matlib._array` / `matlib._list` in `tests/test_array_kernels.py`

## 8. Suggested implementation order

1. Package skeleton, device registry, cache, kernel contract.
2. `Command` and the general-list container (including sublists and references).
3. Flat API with `now=True`, re-exported from `matlib/__init__.py`.
4. Port the native kernel ops with the two-branch rule; grow `execution_list` with the API.
5. Repoint stale imports.
6. Module-loading tests.
(also change as needed)
