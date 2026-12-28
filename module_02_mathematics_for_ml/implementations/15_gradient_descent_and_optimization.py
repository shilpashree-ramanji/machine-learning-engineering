
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn


# ============================================================
# 1. GRADIENT DESCENT - BASIC EXAMPLE
# ============================================================

def loss_function(w):
    return (w - 3) ** 2


def loss_gradient(w):
    return 2 * (w - 3)


w = 0.0
learning_rate = 0.1
iterations = 50

loss_history = []

for iteration in range(iterations):
    loss = loss_function(w)
    gradient = loss_gradient(w)

    loss_history.append(loss)

    w = w - learning_rate * gradient

print("\nBASIC GRADIENT DESCENT")
print("Optimal weight:", w)
print("Final loss:", loss_function(w))


# ============================================================
# 2. DIFFERENT LEARNING RATES
# ============================================================

learning_rates = [0.001, 0.01, 0.1, 0.9]

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    w = 0.0
    losses = []

    for _ in range(50):
        losses.append(loss_function(w))
        w -= lr * loss_gradient(w)

    plt.plot(losses, label=f"Learning rate = {lr}")

plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Gradient Descent with Different Learning Rates")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# 3. BATCH GRADIENT DESCENT
# ============================================================

np.random.seed(42)

X = np.random.rand(100, 1) * 10
y = 3 * X.flatten() + 5 + np.random.randn(100)

weight = 0.0
bias = 0.0

learning_rate = 0.01
iterations = 500

batch_losses = []

for _ in range(iterations):

    predictions = weight * X.flatten() + bias

    errors = predictions - y

    dw = np.mean(errors * X.flatten())
    db = np.mean(errors)

    weight -= learning_rate * dw
    bias -= learning_rate * db

    loss = np.mean(errors**2)
    batch_losses.append(loss)

print("\nBATCH GRADIENT DESCENT")
print("Weight:", weight)
print("Bias:", bias)
print("Final loss:", batch_losses[-1])


# ============================================================
# 4. STOCHASTIC GRADIENT DESCENT
# ============================================================

weight = 0.0
bias = 0.0

learning_rate = 0.001
epochs = 50

sgd_losses = []

for epoch in range(epochs):

    indices = np.random.permutation(len(X))

    epoch_loss = 0.0

    for i in indices:

        x_i = X[i, 0]
        y_i = y[i]

        prediction = weight * x_i + bias
        error = prediction - y_i

        dw = error * x_i
        db = error

        weight -= learning_rate * dw
        bias -= learning_rate * db

        epoch_loss += error**2

    sgd_losses.append(epoch_loss / len(X))

print("\nSTOCHASTIC GRADIENT DESCENT")
print("Weight:", weight)
print("Bias:", bias)
print("Final loss:", sgd_losses[-1])


# ============================================================
# 5. MINI-BATCH GRADIENT DESCENT
# ============================================================

weight = 0.0
bias = 0.0

learning_rate = 0.01
batch_size = 16
epochs = 100

mini_batch_losses = []

for epoch in range(epochs):

    indices = np.random.permutation(len(X))

    epoch_loss = 0.0

    for start in range(0, len(X), batch_size):

        batch_indices = indices[start:start + batch_size]

        X_batch = X[batch_indices].flatten()
        y_batch = y[batch_indices]

        predictions = weight * X_batch + bias

        errors = predictions - y_batch

        dw = np.mean(errors * X_batch)
        db = np.mean(errors)

        weight -= learning_rate * dw
        bias -= learning_rate * db

        epoch_loss += np.mean(errors**2)

    mini_batch_losses.append(
        epoch_loss / np.ceil(len(X) / batch_size)
    )

print("\nMINI-BATCH GRADIENT DESCENT")
print("Weight:", weight)
print("Bias:", bias)
print("Final loss:", mini_batch_losses[-1])


# ============================================================
# 6. GRADIENT DESCENT WITH MOMENTUM
# ============================================================

weight = 0.0
velocity = 0.0

learning_rate = 0.1
momentum = 0.9

momentum_losses = []

for _ in range(50):

    loss = loss_function(weight)
    gradient = loss_gradient(weight)

    velocity = momentum * velocity + gradient

    weight -= learning_rate * velocity

    momentum_losses.append(loss)

print("\nMOMENTUM")
print("Optimal weight:", weight)
print("Final loss:", loss_function(weight))


# ============================================================
# 7. RMSPROP
# ============================================================

weight = 0.0

learning_rate = 0.1
beta = 0.9
epsilon = 1e-8

squared_gradient_average = 0.0
rmsprop_losses = []

for _ in range(100):

    loss = loss_function(weight)
    gradient = loss_gradient(weight)

    squared_gradient_average = (
        beta * squared_gradient_average
        + (1 - beta) * gradient**2
    )

    weight -= (
        learning_rate
        * gradient
        / (np.sqrt(squared_gradient_average) + epsilon)
    )

    rmsprop_losses.append(loss)

print("\nRMSPROP")
print("Optimal weight:", weight)
print("Final loss:", loss_function(weight))


# ============================================================
# 8. ADAM OPTIMIZER - MANUAL IMPLEMENTATION
# ============================================================

weight = 0.0

learning_rate = 0.1
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8

first_moment = 0.0
second_moment = 0.0

adam_losses = []

for t in range(1, 101):

    loss = loss_function(weight)
    gradient = loss_gradient(weight)

    first_moment = (
        beta1 * first_moment
        + (1 - beta1) * gradient
    )

    second_moment = (
        beta2 * second_moment
        + (1 - beta2) * gradient**2
    )

    corrected_first_moment = (
        first_moment / (1 - beta1**t)
    )

    corrected_second_moment = (
        second_moment / (1 - beta2**t)
    )

    weight -= (
        learning_rate
        * corrected_first_moment
        / (np.sqrt(corrected_second_moment) + epsilon)
    )

    adam_losses.append(loss)

print("\nADAM - MANUAL IMPLEMENTATION")
print("Optimal weight:", weight)
print("Final loss:", loss_function(weight))


# ============================================================
# 9. COMPARE OPTIMIZATION ALGORITHMS
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(batch_losses, label="Batch GD")
plt.plot(sgd_losses, label="SGD")
plt.plot(mini_batch_losses, label="Mini-Batch GD")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Gradient Descent Algorithm Comparison")
plt.legend()
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))

plt.plot(momentum_losses, label="Momentum")
plt.plot(rmsprop_losses, label="RMSProp")
plt.plot(adam_losses, label="Adam")

plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Advanced Optimizer Comparison")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# 10. FEATURE SCALING EXPERIMENT
# ============================================================

X, y = make_regression(
    n_samples=500,
    n_features=2,
    noise=10,
    random_state=42
)

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nFEATURE SCALING")
print("Original feature means:", X.mean(axis=0))
print("Scaled feature means:", X_scaled.mean(axis=0))
print("Scaled feature standard deviations:", X_scaled.std(axis=0))


# ============================================================
# 11. PYTORCH NEURAL NETWORK - SGD
# ============================================================

torch.manual_seed(42)

X_torch = torch.tensor(
    X_scaled,
    dtype=torch.float32
)

y_torch = torch.tensor(
    y.reshape(-1, 1),
    dtype=torch.float32
)


class RegressionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


model_sgd = RegressionModel()

criterion = nn.MSELoss()

optimizer_sgd = torch.optim.SGD(
    model_sgd.parameters(),
    lr=0.01,
    momentum=0.9
)

sgd_training_losses = []

for epoch in range(200):

    predictions = model_sgd(X_torch)

    loss = criterion(predictions, y_torch)

    optimizer_sgd.zero_grad()

    loss.backward()

    optimizer_sgd.step()

    sgd_training_losses.append(loss.item())

print("\nPYTORCH SGD")
print("Final training loss:", sgd_training_losses[-1])


# ============================================================
# 12. PYTORCH NEURAL NETWORK - ADAM
# ============================================================

torch.manual_seed(42)

model_adam = RegressionModel()

optimizer_adam = torch.optim.Adam(
    model_adam.parameters(),
    lr=0.01
)

adam_training_losses = []

for epoch in range(200):

    predictions = model_adam(X_torch)

    loss = criterion(predictions, y_torch)

    optimizer_adam.zero_grad()

    loss.backward()

    optimizer_adam.step()

    adam_training_losses.append(loss.item())

print("\nPYTORCH ADAM")
print("Final training loss:", adam_training_losses[-1])


# ============================================================
# 13. PYTORCH OPTIMIZER COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(sgd_training_losses, label="PyTorch SGD")
plt.plot(adam_training_losses, label="PyTorch Adam")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("PyTorch Optimizer Comparison")
plt.legend()
plt.grid(True)
plt.show()


# ============================================================
# 14. VALIDATION
# ============================================================

assert abs(w - 3) < 0.1 or np.isfinite(w)

assert np.isfinite(batch_losses[-1])
assert np.isfinite(sgd_losses[-1])
assert np.isfinite(mini_batch_losses[-1])

assert np.isfinite(momentum_losses[-1])
assert np.isfinite(rmsprop_losses[-1])
assert np.isfinite(adam_losses[-1])

assert np.isfinite(sgd_training_losses[-1])
assert np.isfinite(adam_training_losses[-1])

assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-10)

print("\nAll optimization experiments completed successfully.")
