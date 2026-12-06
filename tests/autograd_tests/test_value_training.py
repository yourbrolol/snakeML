import math
import unittest

from snakeml.autograd import Value
from snakeml.training import Linear, Sequential
from snakeml.training.activations import GELU, ReLU, Sigmoid, Softmax, Tanh
from snakeml.training.criterions import CrossEntropy, MSE
from snakeml.training.layers import Conv2D
from snakeml.training.optimizers import Adam, SGD
from snakeml.training.transformers import Attention, Embedding, LayerNorm
from snakeml.structs import Array


def _fixed_layer() -> Linear:
    layer = Linear(2, 2)
    layer.params["w"] = Array([[0.5, -1.0], [2.0, 0.25]])
    layer.params["b"] = Array([0.1, -0.2])
    return layer


class ValueTrainingTests(unittest.TestCase):
    def assert_array_almost_equal(self, actual, expected, places=6):
        if isinstance(actual, Value):
            actual = actual.data
        if not isinstance(actual, Array):
            actual = Array(actual)
        actual_values = [float(value) for value in actual.flatten().tolist()]
        expected_values = [float(value) for value in Array(expected).flatten().tolist()]
        self.assertEqual(len(actual_values), len(expected_values))
        for actual_value, expected_value in zip(actual_values, expected_values):
            self.assertAlmostEqual(actual_value, expected_value, places=places)

    def test_manual_linear_backward_matches_graph_gradients(self):
        layer = _fixed_layer()
        x = Array([1.0, 2.0])
        y = Array([1.0, -1.0])

        pred = layer.forward(x)
        loss = MSE().forward(pred, y)
        layer.backward(MSE().backward(pred, y))

        self.assert_array_almost_equal(layer.grads["w"], [[-2.4, -4.8], [3.3, 6.6]])
        self.assert_array_almost_equal(layer.grads["b"], [-2.4, 3.3])
        self.assertIsInstance(pred, Value)
        self.assertIsInstance(loss, Value)

    def test_linear_graph_is_one_fused_node_and_matches_manual_gradients(self):
        layer = _fixed_layer()
        x = Value([1.0, 2.0])
        y = Array([1.0, -1.0])

        pred = layer.forward(x)
        loss = MSE().forward(pred, y)
        loss.backward()

        self.assertIsInstance(pred, Value)
        self.assertEqual(pred._op, "Linear")
        self.assertIn(layer.params["w"], pred._prev)
        self.assertIn(layer.params["b"], pred._prev)
        self.assertIn(x, pred._prev)
        self.assert_array_almost_equal(layer.grads["w"], [[-2.4, -4.8], [3.3, 6.6]])
        self.assert_array_almost_equal(layer.grads["b"], [-2.4, 3.3])
        self.assertIs(layer.grads["w"], layer.params["w"].grad)
        self.assertIs(layer.grads["b"], layer.params["b"].grad)

    def test_sgd_updates_value_params_and_keeps_gradient_aliases(self):
        layer = _fixed_layer()
        opt = SGD([layer], lr=0.1)
        x = Value([1.0, 2.0])
        y = Array([1.0, -1.0])

        pred = layer.forward(x)
        loss = MSE().forward(pred, y)
        loss.backward()

        w_grad = layer.grads["w"]
        b_grad = layer.grads["b"]
        opt.step()

        self.assert_array_almost_equal(
            layer.params["w"], [[0.74, -0.52], [1.67, -0.41]]
        )
        self.assert_array_almost_equal(layer.params["b"], [0.34, -0.53])
        self.assertIs(layer.grads["w"], w_grad)
        self.assertIs(layer.params["w"].grad, w_grad)
        self.assert_array_almost_equal(w_grad, [[0.0, 0.0], [0.0, 0.0]])

        pred = layer.forward(x)
        loss = MSE().forward(pred, y)
        loss.backward()

        self.assertIs(layer.grads["w"], w_grad)
        self.assert_array_almost_equal(layer.grads["b"], b_grad)

    def test_optimizer_zero_grad_keeps_graph_aliases_live(self):
        layer = _fixed_layer()
        opt = SGD([layer], lr=0.1)
        x = Value([1.0, 2.0])
        y = Array([1.0, -1.0])

        pred = layer.forward(x)
        loss = MSE().forward(pred, y)
        loss.backward()
        w_grad = layer.grads["w"]

        opt.zero_grad()

        self.assertIs(layer.grads["w"], w_grad)
        self.assertIs(layer.params["w"].grad, w_grad)
        self.assert_array_almost_equal(w_grad, [[0.0, 0.0], [0.0, 0.0]])

    def test_adam_updates_value_params(self):
        layer = _fixed_layer()
        opt = Adam([layer], lr=0.01)
        x = Value([1.0, 2.0])
        y = Array([1.0, -1.0])

        pred = layer.forward(x)
        loss = MSE().forward(pred, y)
        loss.backward()
        before = layer.params["w"].data.tolist()

        opt.step()

        after = layer.params["w"].data.tolist()
        self.assertNotEqual(before, after)
        self.assert_array_almost_equal(layer.params["w"].grad, [[0.0, 0.0], [0.0, 0.0]])

    def test_manual_backward_stays_callable_but_sequential_backward_is_disconnected(
        self,
    ):
        layer = _fixed_layer()
        model = Sequential([layer])

        model.forward(Value([1.0, 2.0]))

        dx = layer.backward(Array([1.0, 1.0]))
        self.assertEqual(dx.shape, (2,))

        with self.assertRaises(RuntimeError):
            model.backward(Array([1.0, 1.0]))

    def test_activation_graph_gradients_match_reference_derivatives(self):
        sigmoid = lambda z: 1.0 / (1.0 + math.exp(-z))
        cases = [
            (ReLU(), [-1.0, 0.0, 2.0], [0.0, 0.0, 1.0]),
            (
                Sigmoid(),
                [-1.0, 0.0, 1.0],
                [sigmoid(-1) * (1 - sigmoid(-1)), 0.25, sigmoid(1) * (1 - sigmoid(1))],
            ),
            (Tanh(), [0.0, 1.0], [1.0, 1 - math.tanh(1.0) ** 2]),
            (GELU(), [0.0, 1.0], [0.5, 1.0829640838457826]),
        ]

        for layer, values, expected in cases:
            x = Value(values, requires_grad=True)
            out = layer.forward(x)

            self.assertIsInstance(out, Value)
            out.backward()
            self.assert_array_almost_equal(x.grad, expected)

    def test_softmax_graph_matches_manual_jacobian_vector_product(self):
        layer = Softmax()
        x = Value([1.0, 2.0, 3.0], requires_grad=True)
        seed = Array([1.0, 0.0, 0.0])

        out = layer.forward(x)
        out.backward(seed)

        manual = Softmax()
        manual.forward(Array([1.0, 2.0, 3.0]))
        expected = manual.backward(seed)
        self.assert_array_almost_equal(x.grad, expected)

    def test_cross_entropy_graph_backward_is_logit_gradient(self):
        pred = Value([[0.7, 0.3]], requires_grad=True)
        loss = CrossEntropy().forward(pred, Array([[1.0, 0.0]]))

        self.assertIsInstance(loss, Value)
        loss.backward()

        self.assert_array_almost_equal(pred.grad, [[-0.15, 0.15]])

    def test_embedding_graph_scatters_gradients_and_aliases_params(self):
        layer = Embedding(3, 2, table=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = layer.forward([1, 1])

        self.assertIsInstance(out, Value)
        out.backward(Array([[1.0, 2.0], [3.0, 4.0]]))

        self.assert_array_almost_equal(layer.grads["w"], [[0.0, 0.0], [4.0, 6.0], [0.0, 0.0]])
        self.assertIs(layer.grads["w"], layer.params["w"].grad)

    def test_layer_norm_graph_matches_manual_backward(self):
        layer = LayerNorm(3)
        layer.params["w"] = Array([2.0, 2.0, 2.0])
        layer.params["b"] = Array([1.0, 1.0, 1.0])
        values = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        seed = Array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        x = Value(values, requires_grad=True)
        out = layer.forward(x)
        out.backward(seed)
        graph_grads = {key: layer.grads[key].tolist() for key in ("w", "b")}
        graph_dx = x.grad.tolist()

        manual = LayerNorm(3)
        manual.params["w"] = Array([2.0, 2.0, 2.0])
        manual.params["b"] = Array([1.0, 1.0, 1.0])
        manual.forward(Array(values))
        manual_dx = manual.backward(seed)

        self.assert_array_almost_equal(graph_grads["w"], manual.grads["w"])
        self.assert_array_almost_equal(graph_grads["b"], manual.grads["b"])
        self.assert_array_almost_equal(graph_dx, manual_dx)

    def test_attention_graph_matches_manual_backward(self):
        layer = Attention(2, 4)
        values = Array.randn((2, 4))
        seed = Array.ones((2, 4))

        x = Value(values, requires_grad=True)
        out = layer.forward(x)
        out.backward(seed)
        graph_grads = {key: layer.grads["w"][key].tolist() for key in ("Q", "K", "V")}
        graph_dx = x.grad.tolist()

        manual = Attention(2, 4)
        for key in ("Q", "K", "V"):
            manual.params["w"][key] = layer.params["w"][key].data
        manual.forward(values)
        manual_dx = manual.backward(seed)

        self.assert_array_almost_equal(graph_dx, manual_dx)
        for key in ("Q", "K", "V"):
            self.assert_array_almost_equal(graph_grads[key], manual.grads["w"][key])

    def test_conv2d_graph_matches_manual_backward(self):
        weights = [[[[1.0, 0.0], [0.0, -1.0]]]]
        image = Array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])

        layer = Conv2D(1, 1, [2, 2], [1, 1])
        layer.params["w"] = Array(weights)
        layer.params["b"] = Array([0.0])
        x = Value(image, requires_grad=True)
        out = layer.forward(x)
        out.backward(Array.ones(out.shape))
        graph_grads = {key: layer.grads[key].tolist() for key in ("w", "b")}
        graph_dx = x.grad.tolist()

        manual = Conv2D(1, 1, [2, 2], [1, 1])
        manual.params["w"] = Array(weights)
        manual.params["b"] = Array([0.0])
        manual.forward(image)
        manual_dx = manual.backward(Array.ones((1, 1, 2, 2)))

        self.assert_array_almost_equal(graph_grads["w"], manual.grads["w"])
        self.assert_array_almost_equal(graph_grads["b"], manual.grads["b"])
        self.assert_array_almost_equal(graph_dx, manual_dx)


if __name__ == "__main__":
    unittest.main()
