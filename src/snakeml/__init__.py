"""snakeML: a small machine learning engine written in pure Python.

The public API lives in the subpackages:

- :mod:`snakeml.structs` - the ``Array`` data structure.
- :mod:`snakeml.autograd` - the ``Value`` autograd type.
- :mod:`snakeml.matlib` - array math kernels.
- :mod:`snakeml.training` - layers, activations, losses and optimizers.
- :mod:`snakeml.debug` - logging, validation and diagnostics helpers.

This module intentionally re-exports nothing, to avoid import cycles between
the subpackages at package-import time.
"""

__version__ = "0.1.0"
