# Lesson 04 — How Machine Learning Models Learn

## 1. Introduction

Machine Learning models learn by identifying patterns and relationships in training data.

But how does a model actually learn?

A model starts with initial parameter values, makes predictions, measures prediction errors, and adjusts its parameters to reduce those errors.

This process is repeated until the model learns a suitable relationship between input features and target values.

The key concepts covered in this lesson are:

- Model parameters
- Prediction
- Loss function
- Cost function
- Gradient Descent
- Learning rate
- Epochs
- Model convergence

---

## 2. Understanding the Learning Process

Consider a house price prediction problem.

We have historical data:

| House Size (100 sq. ft.) | Price (₹ Lakhs) |
|---:|---:|
| 5 | 25 |
| 8 | 40 |
| 10 | 50 |
| 12 | 60 |
| 15 | 75 |

Our objective is to train a model that predicts house prices based on house size.

### Step 1: Define the Model

For a simple Linear Regression problem, we use:

\[
\hat{y}=wx+b
\]

Where:

- `x` = Input feature (house size)
- `w` = Weight or coefficient
- `b` = Bias or intercept
- `ŷ` = Predicted price

The model initially does not know the correct values of `w` and `b`.

It must learn them from the training data.

### Step 2: Initialize Parameters

Suppose the model starts with:

\[
w=1,\quad b=0
\]

For an input of 5:

\[
\hat{y}=1(5)+0=5
\]

Actual price = 25 lakhs.

Predicted price = 5 lakhs.

The prediction error is large.

### Step 3: Calculate the Loss

The loss function measures how far the model's prediction is from the actual target.

A commonly used loss function for regression is Mean Squared Error (MSE).

\[
MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

Where:

- `n` = Number of samples
- `y` = Actual values
- `ŷ` = Predicted values

A larger prediction error generally results in a larger squared loss.

The model aims to minimize this loss during training.

### Step 4: Update Model Parameters

The model needs to adjust its weight and bias to reduce prediction error.

Gradient Descent is an optimization algorithm used to update parameters in the direction that reduces the loss.

This is how the model gradually learns a better relationship from the data.

---

## 3. Understanding Gradient Descent

Gradient Descent is an optimization algorithm that minimizes a loss function by repeatedly updating model parameters in the direction opposite to the gradient.

A gradient represents the direction and rate of the steepest increase in a function.

To minimize the loss, we move in the opposite direction.

### Mathematical Representation

For a parameter `w`:

\[
w_{new}=w_{old}-\alpha\frac{\partial L}{\partial w}
\]

For a parameter `b`:

\[
b_{new}=b_{old}-\alpha\frac{\partial L}{\partial b}
\]

Where:

- `w` = Model weight
- `b` = Model bias
- `L` = Loss function
- `α` = Learning rate
- `∂L/∂w` = Gradient of loss with respect to weight
- `∂L/∂b` = Gradient of loss with respect to bias

The gradients indicate how the loss changes when the parameters change.

### Intuition

Imagine standing on a hill and trying to reach the lowest point.

You:
1. Check the slope beneath your feet.
2. Identify the direction of steepest descent.
3. Take a step in that direction.
4. Repeat until you approach the bottom.

Gradient Descent follows a similar process to minimize model loss.

---

## 4. Understanding the Learning Rate

The learning rate controls how much the model parameters change during each update.

It is represented by `α` (alpha).

### Small Learning Rate

If the learning rate is too small:
- Parameter updates are very small.
- Training can take a long time.
- Convergence may be slow.

### Large Learning Rate

If the learning rate is too large:
- Parameter updates may overshoot the minimum.
- Loss may fluctuate.
- Training may diverge instead of converging.

### Suitable Learning Rate

A suitable learning rate allows the model to make meaningful progress toward minimizing the loss.

The correct learning rate depends on the model, dataset and optimization problem.

---

## 5. What is an Epoch?

An epoch is one complete pass through the entire training dataset.

For example:

Suppose a training dataset contains 1,000 samples.

If the model processes all 1,000 samples once, one epoch is completed.

If the model processes the entire dataset 100 times, training has completed 100 epochs.

### Related Terminology

| Term | Meaning |
|---|---|
| Epoch | One complete pass through the training dataset |
| Batch | A subset of training samples processed together |
| Batch Size | Number of samples in one batch |
| Iteration | One parameter update step |
| Learning Rate | Controls the size of parameter updates |

For example, with 1,000 training samples and batch size 100:

\[
Iterations\ per\ epoch=\frac{1000}{100}=10
\]

Therefore, 100 epochs would involve 1,000 iterations.

---

## 6. Types of Gradient Descent

### 6.1 Batch Gradient Descent

Uses the entire training dataset to calculate the gradient for each parameter update.

Characteristics:
- Uses all training samples per update.
- Produces relatively stable gradient estimates.
- Can be computationally expensive for large datasets.

### 6.2 Stochastic Gradient Descent (SGD)

Uses one training sample at a time to calculate the gradient and update parameters.

Characteristics:
- Performs frequent parameter updates.
- Can be computationally efficient.
- Updates are noisier and less stable.

### 6.3 Mini-Batch Gradient Descent

Uses a small batch of training samples for each update.

Characteristics:
- Balances computational efficiency and update stability.
- Works well with vectorized computation.
- Commonly used in deep learning.

| Type | Samples per Update |
|---|---|
| Batch Gradient Descent | Entire training dataset |
| Stochastic Gradient Descent | One sample |
| Mini-Batch Gradient Descent | Small batch |

---

## 7. Understanding Model Convergence

Convergence occurs when the optimization process approaches a point where further parameter updates produce little improvement in the loss.

For a well-behaved optimization problem, the training loss generally decreases as the model learns.

Example:

| Epoch | Training Loss |
|---:|---:|
| 0 | 2790.00 |
| 100 | 0.0197 |
| 200 | 0.0170 |
| 500 | 0.0150 |
| 900 | 0.0142 |

The decreasing loss indicates that the model is learning a better relationship between the inputs and targets.

However, low training loss alone does not guarantee good performance on unseen data. We must also evaluate generalization.

---

## 8. Implementing Gradient Descent Using Python

The following example implements Linear Regression and Gradient Descent from scratch using NumPy.

```python
import numpy as np

# Training data
X = np.array([5, 8, 10, 12, 15], dtype=float)
y = np.array([25, 40, 50, 60, 75], dtype=float)

# Initialize model parameters
w = 0.0
b = 0.0

# Hyperparameters
learning_rate = 0.001
epochs = 1000

n = len(X)

for epoch in range(epochs):

    # Forward pass: predictions
    y_pred = w * X + b

    # Calculate Mean Squared Error
    loss = np.mean((y - y_pred) ** 2)

    # Calculate gradients
    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)

    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db

    if epoch % 100 == 0:
        print(
            f"Epoch {epoch}, "
            f"Loss: {loss:.4f}, "
            f"Weight: {w:.4f}, "
            f"Bias: {b:.4f}"
        )

print("\nFinal Weight:", w)
print("Final Bias:", b)

# Prediction
new_house_size = 18
predicted_price = w * new_house_size + b

print("Predicted price:", predicted_price)
```

### Expected Observations

1. Initially, the model has a high loss.
2. Gradient Descent updates the weight and bias.
3. The loss decreases as training progresses.
4. The learned weight approaches 5.
5. The learned bias approaches 0.
6. The model predicts approximately 90 lakhs for a house size of 18 units (1,800 sq. ft.).

Small differences in the final values are expected because training uses iterative numerical optimization.

---

## 9. Why Can Gradient Descent Fail?

Gradient Descent does not always converge successfully.

### 9.1 Learning Rate Too High

A very high learning rate can cause the optimization process to overshoot the minimum and diverge.

### 9.2 Learning Rate Too Low

A very low learning rate can make training unnecessarily slow.

### 9.3 Poor Feature Scaling

Features with very different numerical ranges can make optimization difficult.

Feature scaling techniques such as Standardization and Normalization can help.

### 9.4 Non-Convex Loss Functions

In complex models such as neural networks, the loss landscape may contain saddle points and local minima.

Optimization can become more challenging.

---

## 10. Connection to Deep Learning and LLMs

The same fundamental learning concepts are used in Deep Learning.

Neural networks:
1. Receive input data.
2. Perform forward propagation.
3. Generate predictions.
4. Calculate loss.
5. Use backpropagation to calculate gradients.
6. Update weights using an optimizer.
7. Repeat over multiple training iterations.

Large Language Models also use optimization techniques to learn model parameters.

During LLM pretraining, the model predicts tokens and calculates a training loss based on the difference between its predictions and the expected next tokens.

The optimizer updates billions of model parameters over many training steps.

The underlying idea remains the same: **learn model parameters by minimizing a loss function.**

---

## 11. Key Takeaways

1. Machine learning models learn patterns from training data.
2. Model parameters are learned during training.
3. Predictions are generated using the model's current parameters.
4. Loss functions measure prediction errors.
5. Gradient Descent minimizes loss by updating model parameters.
6. Learning rate controls the size of parameter updates.
7. An epoch represents one complete pass through the training dataset.
8. Batch size determines how many samples are processed per update.
9. Gradient Descent can be implemented using Batch, Stochastic or Mini-Batch approaches.
10. Convergence occurs when optimization approaches a stable minimum.
11. Backpropagation calculates gradients in neural networks.
12. The same optimization principles are fundamental to training LLMs.

---

## 12. Knowledge Check

**Q1.** What is the purpose of a loss function?

**Q2.** What happens when the learning rate is too high?

**Q3.** What is an epoch?

**Q4.** Which algorithm updates model parameters to minimize the loss?

**Q5.** What is the difference between Batch Gradient Descent and Stochastic Gradient Descent?

---

## 13. Practical Exercise

Implement the Gradient Descent example using NumPy.

Requirements:

1. Create the training dataset.
2. Initialize weight and bias.
3. Implement the forward pass.
4. Calculate Mean Squared Error.
5. Calculate gradients.
6. Update parameters using Gradient Descent.
7. Train the model for 1,000 epochs.
8. Print the loss every 100 epochs.
9. Observe the final weight and bias.
10. Predict the price of a house with a size of 1,800 sq. ft.

### Experiment

Run the same code with different learning rates:

- `0.001`
- `0.0001`
- `0.01`

Compare:
- Training loss
- Convergence speed
- Final weight and bias
- Whether the model converges or diverges

Document your observations.

---

**End of Lesson 04 — How Machine Learning Models Learn**