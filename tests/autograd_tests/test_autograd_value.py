import unittest

from snakeml.autograd import Value
from snakeml.structs import Array


class ValueCoreTests(unittest.TestCase):
    def test_value_is_exported_from_autograd(self):
        self.assertIsInstance(Value([1.0, 2.0]), Value)

    def test_intermediate_node_keeps_graph_metadata(self):
        x = Value([1.0, 2.0], requires_grad=True)
        y = x * 2

        self.assertEqual(y._op, "*")
        self.assertIn(x, y._prev)
        self.assertEqual(y.grad.tolist(), [0.0, 0.0])

    def test_backward_accepts_seed_and_accumulates_in_parents(self):
        x = Value([1.0, 2.0], requires_grad=True)
        y = x * 2

        y.backward(seed=3)
        self.assertEqual(x.grad.tolist(), [6.0, 6.0])

        y.backward()
        self.assertEqual(x.grad.tolist(), [8.0, 8.0])

    def test_array_seed_must_match_value_shape(self):
        x = Value([1.0, 2.0], requires_grad=True)

        with self.assertRaises(ValueError):
            x.backward(seed=Array.ones((1, 3)))

    def test_zero_grad_clears_reachable_graph(self):
        x = Value([1.0, 2.0], requires_grad=True)
        y = x * 2
        y.backward()

        y.zero_grad()

        self.assertEqual(y.grad.tolist(), [0.0, 0.0])
        self.assertEqual(x.grad.tolist(), [0.0, 0.0])

    def test_detach_shares_data_without_graph(self):
        x = Value([[1.0, 2.0]], requires_grad=True)
        detached = x.detach()

        self.assertIs(detached.data, x.data)
        self.assertFalse(detached.requires_grad)
        self.assertEqual(detached._prev, set())
        self.assertEqual(detached.shape, x.shape)

    def test_in_place_update_mutates_data_and_clears_grad(self):
        p = Value([1.0, 2.0], requires_grad=True)
        (p * 3).backward()
        self.assertEqual(p.grad.tolist(), [3.0, 3.0])

        p -= Value([0.5, 0.5])

        self.assertEqual(p.data.tolist(), [0.5, 1.5])
        self.assertEqual(p.grad.tolist(), [0.0, 0.0])

    def test_transpose_backward(self):
        x = Value([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        y = x.T

        y.backward(seed=Array([[1.0, 2.0], [3.0, 4.0]]))

        self.assertEqual(y.shape, (2, 2))
        self.assertEqual(x.grad.tolist(), [[1.0, 3.0], [2.0, 4.0]])

    def test_flatten_backward(self):
        x = Value([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        y = x.flatten()

        y.backward(seed=Array([1.0, 2.0, 3.0, 4.0]))

        self.assertEqual(y.shape, (4,))
        self.assertEqual(x.grad.tolist(), [[1.0, 2.0], [3.0, 4.0]])

    def test_unsqueeze_backward(self):
        x = Value([1.0, 2.0], requires_grad=True)
        y = x.unsqueeze(-1)

        y.backward(seed=Array([[1.0], [2.0]]))

        self.assertEqual(y.shape, (2, 1))
        self.assertEqual(x.grad.tolist(), [1.0, 2.0])

    def test_getitem_backward(self):
        x = Value([1.0, 2.0, 3.0], requires_grad=True)
        first = x[1]
        tail = x[1:]

        first.backward(seed=4.0)
        tail.backward(seed=Array([1.0, 2.0]))

        self.assertEqual(first.data.tolist(), 2.0)
        self.assertEqual(tail.data.tolist(), [2.0, 3.0])
        self.assertEqual(x.grad.tolist(), [0.0, 5.0, 2.0])


if __name__ == "__main__":
    unittest.main()
