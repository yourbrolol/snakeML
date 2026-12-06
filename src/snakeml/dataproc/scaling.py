"""Feature scaling for :class:`~snakeml.dataproc.dataset.Dataset`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from .dataset import Dataset

_SCALAR = "scalar"
_SEQUENCE = "sequence"
_MAPPING = "mapping"


def _is_numeric(value: Any) -> bool:
    """Return True for int/float values, treating bools as non-numeric."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _normalize_method(method: str) -> str:
    normalized = method.lower().replace("-", "").replace("_", "")
    if normalized == "standard":
        return "standard"
    if normalized in {"minmax", "minmaxscale"}:
        return "minmax"
    raise ValueError(
        f"unsupported scaling method {method!r}; expected 'standard' or 'minmax'"
    )


def _detect_row_kind(rows: list[Any]) -> str:
    kinds: set[str] = set()
    for row in rows:
        if isinstance(row, dict):
            kinds.add(_MAPPING)
        elif isinstance(row, (list, tuple)):
            kinds.add(_SEQUENCE)
        elif _is_numeric(row):
            kinds.add(_SCALAR)
        else:
            raise TypeError(
                "scaling requires numeric values, mappings, or sequences; "
                f"got {type(row).__name__}"
            )

    if len(kinds) != 1:
        raise TypeError("dataset rows must all have the same scaling shape")
    return kinds.pop()


def _get_value(row: Any, column: Any, kind: str) -> Any:
    if kind == _SCALAR:
        return row
    return row[column]


def _available_columns(rows: list[Any], kind: str) -> tuple[Any, ...]:
    if kind == _SCALAR:
        return (None,)

    if kind == _MAPPING:
        columns: list[Any] = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        return tuple(columns)

    lengths = {len(row) for row in rows}
    if len(lengths) != 1:
        raise ValueError("sequence rows must all have the same length to be scaled")
    return tuple(range(lengths.pop()))


def _column_is_numeric(rows: list[Any], column: Any, kind: str) -> bool:
    for row in rows:
        try:
            value = _get_value(row, column, kind)
        except (KeyError, IndexError):
            return False
        if not _is_numeric(value):
            return False
    return True


def _normalize_columns(columns: Any) -> tuple[Any, ...]:
    if isinstance(columns, (str, bytes)):
        return (columns,)
    if isinstance(columns, int) and not isinstance(columns, bool):
        return (columns,)
    return tuple(columns)


def _resolve_columns(rows: list[Any], kind: str, columns: Any) -> tuple[Any, ...]:
    available = _available_columns(rows, kind)

    if columns is None:
        selected = tuple(
            column for column in available if _column_is_numeric(rows, column, kind)
        )
        if not selected:
            raise ValueError("dataset has no numeric columns to scale")
        return selected

    selected = _normalize_columns(columns)
    if not selected:
        raise ValueError("columns must contain at least one column")

    for column in selected:
        if column not in available:
            raise ValueError(f"unknown scaling column {column!r}")
        if not _column_is_numeric(rows, column, kind):
            raise TypeError(f"column {column!r} contains non-numeric values")
    return selected


class Scaler:
    """A fitted, per-column linear scaler for dataset rows.

    Scaling uses ``(value - offset) / scale`` and descaling applies the inverse
    ``value * scale + offset``. ``method`` only changes how the offset and scale
    are fitted:

    - ``"standard"``: offset is the column mean and scale is its population
      standard deviation, producing zero-mean/unit-variance features.
    - ``"minmax"``: offset is the column minimum and scale is its range,
      producing values in ``[0, 1]``.

    Constant columns are mapped to zero (their scale is set to 1 to avoid
    dividing by zero). Non-numeric columns are left untouched when ``columns``
    is inferred; selecting a non-numeric column explicitly raises ``TypeError``.

    Use :meth:`Dataset.fit_scaler` or :meth:`Dataset.scale` to create a scaler;
    the constructor is mainly for reconstructing a scaler from saved values.
    """

    def __init__(
        self,
        offsets: dict[Any, float],
        scales: dict[Any, float],
        *,
        columns: Iterable[Any],
        method: str,
        kind: str,
    ) -> None:
        self.offsets = dict(offsets)
        self.scales = dict(scales)
        self.columns = tuple(columns)
        self.method = _normalize_method(method)
        self._kind = kind

    @classmethod
    def fit(
        cls,
        dataset: Iterable[Any] | Dataset[Any],
        *,
        method: str = "standard",
        columns: Any = None,
        epsilon: float = 1e-12,
    ) -> Scaler:
        """Fit a scaler on ``dataset``.

        Args:
            dataset: An iterable of rows, usually a :class:`Dataset`. It is
                materialized because statistics need a full pass over the data.
            method: ``"standard"`` (z-score) or ``"minmax"``.
            columns: Column names (dict rows) or indices (sequence rows) to
                scale. When omitted, every numeric column is selected. A
                single string or integer is treated as one column.
            epsilon: Threshold below which a fitted scale is considered zero.
                Constant columns receive a scale of 1 so scaling stays finite.

        Returns:
            A fitted :class:`Scaler`.

        Raises:
            ValueError: If the dataset is empty, has no numeric columns, or a
                requested column is unknown.
            TypeError: If rows have inconsistent shapes or a requested column is
                non-numeric.
        """
        normalized_method = _normalize_method(method)
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or epsilon < 0
        ):
            raise ValueError("epsilon must be a non-negative number")

        rows = list(dataset)
        if not rows:
            raise ValueError("cannot fit a Scaler on an empty dataset")

        kind = _detect_row_kind(rows)
        selected = _resolve_columns(rows, kind, columns)

        offsets: dict[Any, float] = {}
        scales: dict[Any, float] = {}
        for column in selected:
            values = [float(_get_value(row, column, kind)) for row in rows]

            if normalized_method == "standard":
                offset = math.fsum(values) / len(values)
                variance = math.fsum((value - offset) ** 2 for value in values) / len(
                    values
                )
                scale = math.sqrt(variance)
            else:
                offset = min(values)
                scale = max(values) - offset

            if not math.isfinite(offset) or not math.isfinite(scale):
                raise ValueError(f"column {column!r} contains non-finite values")
            if scale <= epsilon:
                scale = 1.0

            offsets[column] = offset
            scales[column] = scale

        return cls(
            offsets,
            scales,
            columns=selected,
            method=normalized_method,
            kind=kind,
        )

    def _scale_value(self, column: Any, value: Any, *, inverse: bool) -> float:
        if not _is_numeric(value):
            raise TypeError(
                f"cannot scale non-numeric value {value!r} in column {column!r}"
            )
        offset = self.offsets[column]
        scale = self.scales[column]
        if inverse:
            return float(value) * scale + offset
        return (float(value) - offset) / scale

    def transform(self, item: Any) -> Any:
        """Scale one row (or scalar) using the fitted parameters."""
        if self._kind == _SCALAR:
            return self._scale_value(None, item, inverse=False)

        if self._kind == _MAPPING:
            if not isinstance(item, dict):
                raise TypeError("expected a dict row for this Scaler")
            result = dict(item)
            for column in self.columns:
                if column not in item:
                    raise ValueError(f"row is missing scaled column {column!r}")
                result[column] = self._scale_value(column, item[column], inverse=False)
            return result

        if not isinstance(item, (list, tuple)):
            raise TypeError("expected a sequence row for this Scaler")
        values = list(item)
        for column in self.columns:
            if column >= len(values):
                raise ValueError(f"row is missing scaled index {column!r}")
            values[column] = self._scale_value(column, values[column], inverse=False)
        return tuple(values) if isinstance(item, tuple) else values

    def inverse_transform(self, item: Any) -> Any:
        """Undo scaling on one row (or scalar)."""
        if self._kind == _SCALAR:
            return self._scale_value(None, item, inverse=True)

        if self._kind == _MAPPING:
            if not isinstance(item, dict):
                raise TypeError("expected a dict row for this Scaler")
            result = dict(item)
            for column in self.columns:
                if column not in item:
                    raise ValueError(f"row is missing scaled column {column!r}")
                result[column] = self._scale_value(column, item[column], inverse=True)
            return result

        if not isinstance(item, (list, tuple)):
            raise TypeError("expected a sequence row for this Scaler")
        values = list(item)
        for column in self.columns:
            if column >= len(values):
                raise ValueError(f"row is missing scaled index {column!r}")
            values[column] = self._scale_value(column, values[column], inverse=True)
        return tuple(values) if isinstance(item, tuple) else values

    def descale(self, item: Any) -> Any:
        """Alias for :meth:`inverse_transform`."""
        return self.inverse_transform(item)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(method={self.method!r}, "
            f"columns={self.columns!r})"
        )
