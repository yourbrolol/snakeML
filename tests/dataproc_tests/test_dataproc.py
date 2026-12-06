import tempfile
import unittest
from pathlib import Path

from snakeml.dataproc import Dataset, autoconvert, iter_csv, read_csv, train_test_split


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


class TrainTestSplitTests(unittest.TestCase):
    def test_split_sizes_with_fraction(self):
        ds = Dataset(list(range(10)))

        train, test = train_test_split(ds, test_size=0.2, shuffle=False)

        self.assertEqual(list(train), [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(list(test), [8, 9])
        self.assertEqual(len(train) + len(test), len(ds))

    def test_split_sizes_with_int(self):
        ds = Dataset(list(range(5)))

        train, test = train_test_split(ds, test_size=2, shuffle=False)

        self.assertEqual(list(train), [0, 1, 2])
        self.assertEqual(list(test), [3, 4])

    def test_shuffle_is_reproducible_with_seed(self):
        ds = Dataset(list(range(20)))

        train_a, test_a = train_test_split(ds, test_size=0.25, shuffle=True, seed=42)
        train_b, test_b = train_test_split(ds, test_size=0.25, shuffle=True, seed=42)

        self.assertEqual(list(train_a), list(train_b))
        self.assertEqual(list(test_a), list(test_b))
        self.assertCountEqual(list(train_a) + list(test_a), list(range(20)))

    def test_split_works_on_lazy_csv_dataset(self):
        handle = tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", newline="")
        try:
            handle.write("x,y\n0,1\n1,3\n2,5\n3,7\n4,9\n")
            path = handle.name
        finally:
            handle.close()
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        ds = Dataset.from_csv(path, has_header=True)
        train, test = train_test_split(ds, test_size=2, shuffle=False, seed=0)

        self.assertEqual(len(test), 2)
        self.assertEqual(len(train), 3)
        self.assertEqual(train[0], {"x": "0", "y": "1"})
        self.assertEqual(test[0], {"x": "3", "y": "7"})
        self.assertTrue(all(isinstance(row, dict) for row in train))

    def test_invalid_test_size_raises(self):
        ds = Dataset([1, 2, 3])
        with self.assertRaises(ValueError):
            train_test_split(ds, test_size=1.5)
        with self.assertRaises(ValueError):
            train_test_split(ds, test_size=5)


class ConvertTests(unittest.TestCase):
    def _write_csv(self, content: str) -> str:
        handle = tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", newline="")
        try:
            handle.write(content)
            return handle.name
        finally:
            handle.close()

    def test_autoconvert_basic_types(self):
        self.assertEqual(autoconvert("42"), 42)
        self.assertEqual(autoconvert("-3"), -3)
        self.assertEqual(autoconvert("3.14"), 3.14)
        self.assertEqual(autoconvert("1e3"), 1000.0)
        self.assertEqual(autoconvert("hello"), "hello")
        self.assertEqual(autoconvert(""), "")

    def test_iter_csv_convert_dict_rows_at_iteration_time(self):
        path = self._write_csv("x,y,label\n1,2.5,foo\n-3,4.0,bar\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        rows = iter_csv(path, has_header=True, convert=True)

        first = next(rows)
        self.assertEqual(first, {"x": 1, "y": 2.5, "label": "foo"})
        self.assertIsInstance(first["x"], int)
        self.assertIsInstance(first["y"], float)

    def test_dataset_from_csv_convert_with_strip(self):
        path = self._write_csv("x ; y\n 1 ; 2 \n 3 ; 4 \n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        ds = Dataset.from_csv(path, delimiter=";", has_header=True, strip=True, convert=True)

        self.assertEqual(ds[0], {"x": 1, "y": 2})
        self.assertEqual(ds[1], {"x": 3, "y": 4})

    def test_custom_convert_callable(self):
        path = self._write_csv("a,b\n1,2\n3,4\n")
        self.addCleanup(lambda: Path(path).unlink(missing_ok=True))

        rows = read_csv(path, has_header=True, convert=lambda v: int(v) * 10)

        self.assertEqual(rows, [{"a": 10, "b": 20}, {"a": 30, "b": 40}])


class DatasetTransformTests(unittest.TestCase):
    def test_map_is_lazy(self):
        reads = []

        def source():
            for value in [1, 2, 3]:
                reads.append(value)
                yield value

        ds = Dataset(source()).map(lambda x: x * 10)

        self.assertEqual(reads, [])
        self.assertEqual(ds[0], 10)
        self.assertEqual(reads, [1])
        self.assertEqual(list(ds), [10, 20, 30])
        self.assertEqual(reads, [1, 2, 3])

    def test_filter_select_column(self):
        ds = Dataset([
            {"x": 0, "y": 1},
            {"x": 1, "y": 3},
            {"x": 2, "y": 5},
        ])

        filtered = ds.filter(lambda row: row["x"] > 0)
        self.assertEqual(list(filtered), [{"x": 1, "y": 3}, {"x": 2, "y": 5}])

        self.assertEqual(list(ds.select("x")), [0, 1, 2])
        self.assertEqual(list(ds.select("x", "y")), [[0, 1], [1, 3], [2, 5]])
        self.assertEqual(list(ds.column("y")), [1, 3, 5])

    def test_batch_lazy_and_drop_last(self):
        ds = Dataset(range(5))
        batches = ds.batch(2)

        self.assertEqual(batches[0], [0, 1])
        self.assertEqual(len(batches._cache), 1)  # lazy
        self.assertEqual(list(batches), [[0, 1], [2, 3], [4]])

        dropped = Dataset(range(5)).batch(2, drop_last=True)
        self.assertEqual(list(dropped), [[0, 1], [2, 3]])

    def test_shuffle_materializes_and_uses_seed(self):
        ds = Dataset([1, 2, 3, 4, 5])
        a = ds.shuffle(seed=42)
        b = ds.shuffle(seed=42)
        c = ds.shuffle(seed=1)

        self.assertEqual(list(a), list(b))
        self.assertNotEqual(list(a), list(c))
        self.assertCountEqual(list(a), [1, 2, 3, 4, 5])

    def test_to_array(self):
        from snakeml.structs import Array

        ds = Dataset([
            {"x": 0, "y": 1},
            {"x": 1, "y": 3},
            {"x": 2, "y": 5},
        ])
        xs = ds.select("x").to_array()
        xys = ds.select("x", "y").to_array()

        self.assertIsInstance(xs, Array)
        self.assertEqual(xs.shape, (3,))
        self.assertEqual(xys.shape, (3, 2))
        self.assertEqual(xys[0].tolist(), [0, 1])
