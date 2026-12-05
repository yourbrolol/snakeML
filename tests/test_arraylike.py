import unittest

from snakeml.training.criterions import MSE
from snakeml.structs import Array, ArrayLike
from snakeml.autograd.main import Value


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

    def test_array_operating_on_value_unwraps_to_array(self):
        result = Array([1.0, 2.0]) + Value([3.0, 4.0])
        self.assertIsInstance(result, Array)
        self.assertEqual(result.tolist(), [4.0, 6.0])
        self.assertEqual(
            Array([[1.0, 0.0], [0.0, 1.0]]).matmul(Value([3.0, 4.0])).tolist(),
            [3.0, 4.0],
        )

    def test_value_operating_on_array_stays_value(self):
        result = Value([1.0, 2.0]) + Array([3.0, 4.0])
        self.assertIsInstance(result, Value)

    def test_array_and_list_operands_are_rejected(self):
        with self.assertRaises(TypeError):
            Array([1.0, 2.0]) + [3.0, 4.0]
        with self.assertRaises(TypeError):
            [1.0, 2.0] + Array([3.0, 4.0])
