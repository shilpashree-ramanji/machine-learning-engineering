# step1 : Define training data
import numpy as np

#House size is 100 sq. ft. units
X = np.array([5, 8, 10, 12, 15], dtype = float)

# House price in lakhs
y = np.array([25, 40, 50, 60, 75], dtype = float)

# step2 : Initialise model parameters
# Initial Parameters

w = 0.0
b = 0.0

learning_rate = 0.0001
epochs = 1000
n = len(X)

# Implement the training loop


for epoch in range(epochs):
    # Forward pass: Make predictions
    y_pred = w * X + b

    # Calculate Error
    error = y_pred - y

    # Calculate MSE Loss
    loss = np.mean(error ** 2)

    # Calculate Gradients
    dw = (2 / n) * np.sum(error * X)
    db = (2 / n) * np.sum(error)

    # Update parameterss
    w = w - learning_rate * dw
    b = b - learning_rate * db

    if epoch % 100 == 0:
        print(
            f"Epoch : {epoch}, "
            f" Loss : {loss:.4f}, "
            f"Weight : {w:.4f}, "
            f"Bias : {b:.4f}"
        )

print("\n Final Parameters")
print("Weight: ", w)