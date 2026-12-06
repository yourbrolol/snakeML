import math

from snakeml.dataproc import Dataset, train_test_split
from snakeml.debug import configure
from snakeml.training.activations import ReLU
from snakeml.training.criterions import MSE
from snakeml.training.layers import Linear
from snakeml.training.nn import Sequential
from snakeml.training.optimizers import Adam

# Keep the example output focused on training and predictions.
configure(level="warning")

FEATURES = ("area_m2", "rooms", "floor_ratio", "year_built", "renovated")
TARGET = "price_usd"

ds = Dataset.from_csv(
    "examples/MLP/dataset.csv",
    delimiter=",",
    has_header=True,
    convert=True,
)
train_ds, test_ds = train_test_split(ds, test_size=0.2, shuffle=True, seed=42)

# Fit scaling on the training split only, then reuse the same statistics on
# the test split. Scaling the target as well keeps the loss (and therefore the
# gradients) in a stable range.
train_x = train_ds.select(*FEATURES).scale()
train_y = train_ds.column(TARGET).scale()
test_x = test_ds.select(*FEATURES).scale(scaler=train_x.scaler)
test_y = test_ds.column(TARGET).scale(scaler=train_y.scaler)

model = Sequential([Linear(5, 32), ReLU(), Linear(32, 16), ReLU(), Linear(16, 1)])
criterion = MSE()
optimizer = Adam(model.layers, lr=0.01)

epochs = 100
n_train = len(train_x)
for epoch in range(epochs):
    total_loss = 0.0
    for x, y in zip(train_x, train_y):
        y_pred = model.forward(x)
        loss = criterion.forward(y_pred, [y])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())

    if epoch == 0 or (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1:3d}/{epochs}: train MSE (scaled) = {total_loss / n_train:.6f}"
        )

print("\nTest predictions (in real price units):")
print(f"{'actual':>12} {'predicted':>12} {'abs error':>12}")

test_scaled_error = 0.0
test_real_error = 0.0
for x, y_scaled, row in zip(test_x, test_y, test_ds):
    predicted_scaled = model.forward(x).item()
    predicted = test_y.scaler.inverse_transform(predicted_scaled)
    actual = row[TARGET]

    test_scaled_error += (predicted_scaled - y_scaled) ** 2
    test_real_error += (predicted - actual) ** 2

    print(f"{actual:12.2f} {predicted:12.2f} {abs(predicted - actual):12.2f}")

n_test = len(test_x)
print(f"\nTest MSE (scaled): {test_scaled_error / n_test:.6f}")
print(f"Test RMSE (real units): {math.sqrt(test_real_error / n_test):.2f}")
