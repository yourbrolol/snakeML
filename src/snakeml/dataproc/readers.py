from __future__ import annotations

import csv
from typing import Any, Callable, Iterator


def autoconvert(value: str) -> Any:
    """Convert a CSV field string to a basic Python type.

    Conversion is intentionally simple:
    - tries ``int`` for integer-looking values
    - then tries ``float`` for numeric values
    - otherwise returns the original string

    The input is trimmed for detection, but non-numeric strings are returned as
    the original value.
    """
    text = value.strip()
    if text == "":
        return value

    try:
        if _looks_like_int(text):
            return int(text)
    except ValueError:
        pass

    try:
        return float(text)
    except ValueError:
        return value


def _looks_like_int(text: str) -> bool:
    if text.startswith(("+", "-")):
        text = text[1:]
    return text.isdigit()


def _resolve_converter(
    convert: bool | Callable[[str], Any] | None,
) -> Callable[[str], Any] | None:
    if convert is None or convert is False:
        return None
    if convert is True:
        return autoconvert
    if callable(convert):
        return convert
    raise TypeError("convert must be a bool, callable, or None")


def iter_csv(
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
) -> Iterator[list[Any] | dict[str, Any]]:
    """Yield rows from a CSV file lazily.

    Args:
        path: Path to the CSV file.
        delimiter: Field delimiter.
        quotechar: Quote character used by the CSV dialect.
        encoding: Text encoding used when opening the file.
        has_header: When True, the first non-skipped row is treated as a header
            and each subsequent row is yielded as a dict keyed by column name.
            When False, rows are yielded as lists of field values.
        skip_rows: Number of initial rows to skip before reading the header/data.
        strip: When True, strip leading/trailing whitespace from each field.
        skip_empty: When True, skip rows with no fields or only empty fields.
        convert: Optional value conversion applied at iteration time (after
            stripping/normalization). Use ``True`` for built-in autoconversion
            (int/float/string), or pass a callable ``callable(str) -> Any``.

    Yields:
        A list of values for each data row, or a dict when ``has_header`` is
        enabled.
    """
    converter = _resolve_converter(convert)

    with open(path, newline="", encoding=encoding) as handle:
        # Skip leading rows before the CSV reader sees them.
        for _ in range(skip_rows):
            next(handle, None)

        reader = csv.reader(handle, delimiter=delimiter, quotechar=quotechar)

        header: list[str] | None = None
        if has_header:
            for row in reader:
                row = _normalize_row(row, strip=strip)
                if skip_empty and _is_empty_row(row):
                    continue
                header = row
                break
            if header is None:
                return

        for row in reader:
            row = _normalize_row(row, strip=strip)
            if skip_empty and _is_empty_row(row):
                continue
            values = _convert_row(row, converter)
            if header is None:
                yield values
            else:
                yield _row_to_dict(header, values)


def read_csv(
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
) -> list[list[Any] | dict[str, Any]]:
    """Read a CSV file eagerly and return all rows as a list.

    This is a convenience wrapper around :func:`iter_csv`.
    """
    return list(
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


def _normalize_row(row: list[str], *, strip: bool) -> list[str]:
    if not strip:
        return row
    return [field.strip() for field in row]


def _is_empty_row(row: list[str]) -> bool:
    return len(row) == 0 or all(field == "" for field in row)


def _convert_row(
    row: list[str], converter: Callable[[str], Any] | None
) -> list[Any]:
    if converter is None:
        return row
    return [converter(field) for field in row]


def _row_to_dict(header: list[str], row: list[Any]) -> dict[str, Any]:
    """Map a data row to the header.

    Missing trailing fields are filled with empty strings. Extra fields beyond
    the header are stored under generated ``_extra_{index}`` keys so no data is
    silently dropped.
    """
    record: dict[str, Any] = {}
    for index, name in enumerate(header):
        record[name] = row[index] if index < len(row) else ""
    for index in range(len(header), len(row)):
        record[f"_extra_{index - len(header)}"] = row[index]
    return record
