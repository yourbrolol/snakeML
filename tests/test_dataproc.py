import tempfile
import unittest
from pathlib import Path

from snakeml.dataproc import Dataset, iter_csv, read_csv


class IterCsvTests(unittest.TestCase):
    def _write_csv(self, content: str) -> str:
        handle = tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", newline="")
        try:
            handle.write(content)
            return handle.name
        finally:
            handle.close()

    def test_iter_csv_reads_rows_lazily(self):
        path = self._write_csv("a,b\n1,2\n3,4\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        rows = iter_csv(path)

        self.assertEqual(next(rows), ["a", "b"])
        self.assertEqual(next(rows), ["1", "2"])
        self.assertEqual(next(rows), ["3", "4"])
        with self.assertRaises(StopIteration):
            next(rows)

    def test_iter_csv_with_header_returns_dicts(self):
        path = self._write_csv("name;age\nAlice;30\nBob;25\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        rows = list(iter_csv(path, delimiter=";", has_header=True))

        self.assertEqual(rows, [
            {"name": "Alice", "age": "30"},
            {"name": "Bob", "age": "25"},
        ])

    def test_iter_csv_strip_skip_empty_and_skip_rows(self):
        path = self._write_csv("# comment\nname, age\n\n Alice , 30 \n,\nBob,25\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        rows = list(
            iter_csv(
                path,
                has_header=True,
                skip_rows=1,
                strip=True,
                skip_empty=True,
            )
        )

        self.assertEqual(rows, [
            {"name": "Alice", "age": "30"},
            {"name": "Bob", "age": "25"},
        ])

    def test_read_csv_returns_all_rows(self):
        path = self._write_csv("a,b\n1,2\n3,4\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        rows = read_csv(path)

        self.assertEqual(rows, [["a", "b"], ["1", "2"], ["3", "4"]])


class DatasetTests(unittest.TestCase):
    def _write_csv(self, content: str) -> str:
        handle = tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", newline="")
        try:
            handle.write(content)
            return handle.name
        finally:
            handle.close()

    def test_from_csv_is_lazy_and_caches_rows(self):
        path = self._write_csv("name,age\nAlice,30\nBob,25\nCara,22\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        ds = Dataset.from_csv(path, has_header=True)

        self.assertEqual(len(ds._cache), 0)
        self.assertFalse(ds._exhausted)

        first = next(iter(ds))
        self.assertEqual(first, {"name": "Alice", "age": "30"})
        self.assertEqual(len(ds._cache), 1)
        self.assertFalse(ds._exhausted)

        # Accessing an index reads only up to that index.
        self.assertEqual(ds[1]["name"], "Bob")
        self.assertEqual(len(ds._cache), 2)
        self.assertFalse(ds._exhausted)

        # Full materialization happens when needed.
        self.assertEqual(len(ds), 3)
        self.assertTrue(ds._exhausted)
        self.assertEqual(ds[-1], {"name": "Cara", "age": "22"})

    def test_dataset_acts_like_a_list(self):
        ds = Dataset([1, 2, 3, 4])

        self.assertEqual(len(ds), 4)
        self.assertEqual(ds[0], 1)
        self.assertEqual(ds[-1], 4)
        self.assertEqual(ds[1:3], [2, 3])
        self.assertEqual(list(ds), [1, 2, 3, 4])
        self.assertTrue(ds)

    def test_dataset_iteration_is_lazy_for_generators(self):
        reads = []

        def source():
            for value in [10, 20, 30]:
                reads.append(value)
                yield value

        ds = Dataset(source())
        iterator = iter(ds)

        self.assertEqual(next(iterator), 10)
        self.assertEqual(reads, [10])
        self.assertEqual(len(ds._cache), 1)

        self.assertEqual(next(iterator), 20)
        self.assertEqual(reads, [10, 20])

        # Cached values are reused; iterating again does not re-read source.
        self.assertEqual(list(ds), [10, 20, 30])
        self.assertEqual(reads, [10, 20, 30])
        self.assertEqual(list(ds), [10, 20, 30])
        self.assertEqual(reads, [10, 20, 30])

    def test_empty_dataset(self):
        ds = Dataset([])
        self.assertEqual(len(ds), 0)
        self.assertFalse(ds)
        self.assertEqual(list(ds), [])
        with self.assertRaises(IndexError):
            _ = ds[0]

    def test_index_out_of_range(self):
        ds = Dataset([1, 2])
        with self.assertRaises(IndexError):
            _ = ds[2]
        with self.assertRaises(IndexError):
            _ = ds[-3]

    def test_from_csv_without_header_returns_lists(self):
        path = self._write_csv("a;b\n1;2\n3;4\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        ds = Dataset.from_csv(path, delimiter=";")

        self.assertEqual(ds[0], ["a", "b"])
        self.assertEqual(ds[1], ["1", "2"])
        self.assertEqual(list(ds), [["a", "b"], ["1", "2"], ["3", "4"]])
