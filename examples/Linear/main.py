from snakeml.dataproc import Dataset, train_test_split
from snakeml.training.criterions import MSE
from snakeml.training.layers import Linear
from snakeml.training.nn import Sequential
from snakeml.training.optimizers import Adam

model = Sequential([Linear(1, 1)])
criterion = MSE()
optimizer = Adam(model.layers, lr=0.01)

ds = Dataset.from_csv(
    "examples/Linear/dataset.csv", delimiter=",", skip_rows=1, convert=True
)
train_ds, test_ds = train_test_split(ds, test_size=0.2, shuffle=True)

epochs = 100
for i in range(epochs):
    for x, y in train_ds:
        y_pred = model.forward([x])
        loss = criterion.forward(y_pred, [y])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        grad = criterion.backward(y_pred, [y])

        print(f"Iteration {i + 1}/{epochs}:")
        print(f"{x} -> {y_pred}")
        print(f"Loss: {loss}, grad: {grad}")
        print("-----------")
