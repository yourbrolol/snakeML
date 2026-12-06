from __future__ import annotations

import csv
from typing import Iterator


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
) -> Iterator[list[str] | dict[str, str]]:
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

    Yields:
        A list of strings for each data row, or a dict when ``has_header`` is
        enabled.
    """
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
            if header is None:
                yield row
            else:
                yield _row_to_dict(header, row)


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
) -> list[list[str] | dict[str, str]]:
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
        )
    )


def _normalize_row(row: list[str], *, strip: bool) -> list[str]:
    if not strip:
        return row
    return [field.strip() for field in row]


def _is_empty_row(row: list[str]) -> bool:
    return len(row) == 0 or all(field == "" for field in row)


def _row_to_dict(header: list[str], row: list[str]) -> dict[str, str]:
    """Map a data row to the header.

    Missing trailing fields are filled with empty strings. Extra fields beyond
    the header are stored under generated ``_extra_{index}`` keys so no data is
    silently dropped.
    """
    record: dict[str, str] = {}
    for index, name in enumerate(header):
        record[name] = row[index] if index < len(row) else ""
    for index in range(len(header), len(row)):
        record[f"_extra_{index - len(header)}"] = row[index]
    return record
