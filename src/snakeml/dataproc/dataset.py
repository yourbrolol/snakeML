from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generic,
    Iterable,
    Iterator,
    TypeVar,
    overload,
)

from .readers import iter_csv

if TYPE_CHECKING:
    from .scaling import Scaler

T = TypeVar("T")


class Dataset(Generic[T]):
    """A list-like dataset that reads from a source lazily and caches rows.

    The dataset pulls items from ``source`` only when they are needed (for
    example during iteration or indexed access). Once an item has been read, it
    is stored in memory and subsequent access does not read it again.

    Args:
        source: An iterable of items. Iterators/generators are consumed lazily;
            concrete sequences are copied into the cache immediately.
    """

    def __init__(self, source: Iterable[T] = ()):
        self._cache: list[T] = []
        self._source: Iterator[T] | None = None
        self._exhausted: bool = False
        self._scaler: Scaler | None = None

        if isinstance(source, list):
            # Already materialized: keep an independent cache copy.
            self._cache = list(source)
            self._exhausted = True
        elif isinstance(source, tuple):
            self._cache = list(source)
            self._exhausted = True
        else:
            self._source = iter(source)

    @classmethod
    def from_csv(
        cls,
        path: str,
        *,
        delimiter: str = ",",
        quotechar: str = '"',
        encoding: str = "utf-8",
        has_header: bool = False,
        skip_rows: int = 0,
        strip: bool = False,
        skip_empty: bool = False,
        convert: bool | Callable[[str], Any] | None = False,
    ) -> "Dataset[list[Any] | dict[str, Any]]":
        """Create a dataset that lazily reads rows from a CSV file.

        The file is read on demand as the dataset is iterated or indexed. Rows
        that have been read are kept in memory.

        Args:
            path: Path to the CSV file.
            delimiter: Field delimiter.
            quotechar: Quote character used by the CSV dialect.
            encoding: Text encoding used when opening the file.
            has_header: When True, yield dict rows keyed by the header.
            skip_rows: Number of initial rows to skip before reading.
            strip: When True, strip whitespace from each field.
            skip_empty: When True, skip empty rows.
            convert: Optional value conversion applied at iteration time (after
                stripping/normalization). Use ``True`` for built-in autoconversion
                (int/float/string), or pass a callable ``callable(str) -> Any``.

        Returns:
            A lazily-loaded :class:`Dataset`.
        """
        return cls(
            iter_csv(
                path,
                delimiter=delimiter,
                quotechar=quotechar,
                encoding=encoding,
                has_header=has_header,
                skip_rows=skip_rows,
                strip=strip,
                skip_empty=skip_empty,
                convert=convert,
            )
        )

    def _ensure_index(self, index: int) -> None:
        """Read from the source until ``index`` is available or source ends."""
        if self._exhausted or index < len(self._cache):
            return
        assert self._source is not None
        while len(self._cache) <= index:
            try:
                self._cache.append(next(self._source))
            except StopIteration:
                self._exhausted = True
                self._source = None
                return

    def _consume_all(self) -> None:
        """Read and cache all remaining items from the source."""
        if self._exhausted:
            return
        assert self._source is not None
        for item in self._source:
            self._cache.append(item)
        self._exhausted = True
        self._source = None

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> list[T]: ...

    def __getitem__(self, index: int | slice) -> T | list[T]:
        if isinstance(index, slice):
            # Slices need known bounds; materialize so behavior matches a list.
            self._consume_all()
            return self._cache[index]

        if not isinstance(index, int):
            raise TypeError(f"Dataset indices must be integers or slices, not {type(index).__name__}")

        if index < 0:
            self._consume_all()
            return self._cache[index]

        self._ensure_index(index)
        if index >= len(self._cache):
            raise IndexError("Dataset index out of range")
        return self._cache[index]

    def __len__(self) -> int:
        self._consume_all()
        return len(self._cache)

    def __iter__(self) -> Iterator[T]:
        # Yield cached items first, then continue reading lazily.
        index = 0
        while True:
            if index < len(self._cache):
                yield self._cache[index]
                index += 1
                continue

            if self._exhausted:
                return

            previous_size = len(self._cache)
            self._ensure_index(index)
            if len(self._cache) == previous_size:
                # Source exhausted; no item at this index.
                return
            yield self._cache[index]
            index += 1

    def __repr__(self) -> str:
        status = "exhausted" if self._exhausted else "lazy"
        return f"{self.__class__.__name__}(cached={len(self._cache)}, status={status!r})"

    def __bool__(self) -> bool:
        if self._cache:
            return True
        if self._exhausted:
            return False
        self._ensure_index(0)
        return len(self._cache) > 0

    def map(self, fn: Callable[[T], Any]) -> "Dataset[Any]":
        """Return a lazy dataset with ``fn`` applied to each item.

        The mapping is applied on demand as items are consumed.
        """
        def _mapped() -> Iterator[Any]:
            for item in self:
                yield fn(item)

        return Dataset(_mapped())

    def filter(self, predicate: Callable[[T], bool]) -> "Dataset[T]":
        """Return a lazy dataset containing items where ``predicate(item)`` is true."""
        def _filtered() -> Iterator[T]:
            for item in self:
                if predicate(item):
                    yield item

        return Dataset(_filtered())

    def column(self, key: Any) -> "Dataset[Any]":
        """Return a lazy dataset selecting ``key`` from each row.

        Useful for dict rows (``key`` is a column name) or sequence rows
        (``key`` is an index).
        """
        return self.map(lambda row: row[key])

    def select(self, *keys: Any) -> "Dataset[Any]":
        """Return a lazy dataset projecting selected columns from each row.

        For dict rows, keys are column names. For sequence rows, keys are
        indexes. When one key is provided, each item is the selected value.
        When multiple keys are provided, each item is a list of selected values.
        """
        if len(keys) == 0:
            raise ValueError("select() requires at least one key")
        if len(keys) == 1 and isinstance(keys[0], (list, tuple)):
            keys = tuple(keys[0])
        if len(keys) == 1:
            key = keys[0]
            return self.map(lambda row: row[key])
        return self.map(lambda row: [row[key] for key in keys])

    def batch(self, size: int, *, drop_last: bool = False) -> "Dataset[list[T]]":
        """Return a lazy dataset of batches (lists of items).

        Args:
            size: Number of items per batch. Must be positive.
            drop_last: When True, drop the final batch if it is smaller than
                ``size``.
        """
        if not isinstance(size, int) or size <= 0:
            raise ValueError("batch size must be a positive integer")

        def _batched() -> Iterator[list[T]]:
            chunk: list[T] = []
            for item in self:
                chunk.append(item)
                if len(chunk) == size:
                    yield chunk
                    chunk = []
            if chunk and not drop_last:
                yield chunk

        return Dataset(_batched())

    def shuffle(self, *, seed: int | None = None) -> "Dataset[T]":
        """Return a new dataset with items in shuffled order.

        This materializes the dataset because shuffling requires full access.
        """
        import random

        items = list(self)
        random.Random(seed).shuffle(items)
        return Dataset(items)

    @property
    def scaler(self) -> "Scaler | None":
        """The scaler attached by :meth:`scale`, if any."""
        return self._scaler

    def fit_scaler(
        self,
        *,
        method: str = "standard",
        columns: Any = None,
        epsilon: float = 1e-12,
    ) -> "Scaler":
        """Fit a scaler on this dataset without transforming it.

        This materializes the dataset because fitting requires statistics over
        every row.

        Args:
            method: ``"standard"`` for z-score scaling (subtract the mean,
                divide by the population standard deviation) or ``"minmax"``
                for scaling into ``[0, 1]``.
            columns: Column names for dict rows or indices for sequence rows.
                When omitted, every numeric column is scaled. A single string
                or integer selects one column.
            epsilon: Scale threshold below which a column is treated as
                constant. Constant columns are mapped to zero instead of
                dividing by zero.

        Returns:
            A fitted :class:`~snakeml.dataproc.scaling.Scaler`.
        """
        from .scaling import Scaler

        return Scaler.fit(
            self,
            method=method,
            columns=columns,
            epsilon=epsilon,
        )

    def scale(
        self,
        *,
        method: str = "standard",
        columns: Any = None,
        epsilon: float = 1e-12,
        scaler: "Scaler | None" = None,
    ) -> "Dataset[Any]":
        """Return a lazily transformed dataset with numeric columns scaled.

        Scaling keeps features on comparable ranges so gradients do not
        explode when columns use very different units (for example square
        metres, room counts, and prices). The fitted scaler is attached to the
        returned dataset as :attr:`scaler`, so :meth:`descale` can restore the
        original values.

        The source dataset is materialized once to compute the statistics;
        transformed rows are produced on demand. To reuse training statistics
        on a test split, fit once and pass the result as ``scaler``.

        Args:
            method: ``"standard"`` for z-score scaling or ``"minmax"`` for
                scaling into ``[0, 1]``. Ignored when ``scaler`` is provided.
            columns: Column names for dict rows or indices for sequence rows.
                When omitted, every numeric column is scaled. Non-numeric
                columns are left untouched unless explicitly selected. Ignored
                when ``scaler`` is provided.
            epsilon: Scale threshold below which a column is treated as
                constant. Ignored when ``scaler`` is provided.
            scaler: An already fitted scaler to apply. Use this to transform a
                test set with statistics learned from the training set.

        Returns:
            A new :class:`Dataset` with scaled rows.

        Example:
            >>> scaled = Dataset([[1.0], [2.0], [3.0]]).scale()
            >>> scaled.scaler.inverse_transform([0.0])
            [2.0]
        """
        if scaler is None:
            scaler = self.fit_scaler(
                method=method,
                columns=columns,
                epsilon=epsilon,
            )
        scaled = self.map(scaler.transform)
        scaled._scaler = scaler
        return scaled

    def descale(self, scaler: "Scaler | None" = None) -> "Dataset[Any]":
        """Return a lazily transformed dataset with scaling undone.

        Args:
            scaler: Scaler to invert. When omitted, the scaler attached by
                :meth:`scale` is used.

        Returns:
            A new :class:`Dataset` with the original values restored.

        Raises:
            ValueError: If no scaler is attached and none is provided.

        Example:
            >>> scaled = Dataset([1.0, 2.0, 3.0]).scale(method="minmax")
            >>> list(scaled.descale())
            [1.0, 2.0, 3.0]
        """
        if scaler is None:
            scaler = self._scaler
        if scaler is None:
            raise ValueError(
                "descale requires a fitted scaler; call scale() first or pass "
                "a scaler explicitly"
            )
        return self.map(scaler.inverse_transform)

    def to_array(self) -> Any:
        """Materialize the dataset into a ``snakeml.structs.Array``.

        Returns:
            An :class:`~snakeml.structs.array.array.Array` containing the
            dataset items.
        """
        from snakeml.structs import Array

        return Array(list(self))
