from __future__ import annotations

from typing import Any, Callable, Generic, Iterable, Iterator, TypeVar, overload

from .readers import iter_csv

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
