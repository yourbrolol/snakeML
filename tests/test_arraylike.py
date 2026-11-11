import unittest

from basic.criterions import MSE
from structs import Array, ArrayLike
from autograd.main import Value


class ArrayLikeTests(unittest.TestCase):
    def test_array_satisfies_protocol(self):
        self.assertIsInstance(Array([1.0, 2.0]), ArrayLike)

    def test_value_satisfies_protocol(self):
        self.assertIsInstance(Value([1.0, 2.0]), ArrayLike)

    def test_nested_list_is_not_arraylike(self):
        self.assertNotIsInstance([[1.0, 2.0]], ArrayLike)

    def test_value_metadata_delegates_to_data(self):
        value = Value([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(value.shape, (2, 2))
        self.assertEqual(value.ndim, 2)
        self.assertEqual(value.size, 4)
        self.assertEqual(value.dtype, "float")

    def test_mse_keeps_value_operands_on_the_graph(self):
        loss = MSE().forward(Value([1.0, 2.0]), Value([0.0, 0.0]))
        self.assertIsInstance(loss, Value)
