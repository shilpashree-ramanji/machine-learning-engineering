

# Lesson 15 — Gradient Descent and Optimization

## 1. Introduction to Optimization

Optimization is the process of finding the best parameters for a machine learning model by minimizing or maximizing an objective function.

In machine learning, we generally minimize a loss function.

\[
\theta^*=\arg\min_\theta L(\theta)
\]

Where:

- \(\theta\): model parameters (weights and biases).
- \(L(\theta)\): loss function.
- \(\theta^*\): optimal parameters.

Gradient descent is one of the most widely used optimization algorithms.

## 2. Understanding the Loss Function

Consider:

\[
L(w)=(w-3)^2
\]

Our objective is to find the weight that minimizes the loss.

Differentiate:

\[
\frac{dL}{dw}=2(w-3)
\]

At \(w=3\):

\[
L(3)=0
\]

Therefore, the optimal weight is 3.

The loss function represents the error associated with a particular parameter value.

## 3. Gradient Descent

Gradient descent is an iterative optimization algorithm that updates model parameters in the direction opposite to the gradient.

The update equation is:

\[
\boxed{
w_{new}=w_{old}-\alpha\frac{dL}{dw}
}
\]

For multiple parameters:

\[
\boxed{
\theta_{new}=\theta_{old}-\alpha\nabla L(\theta)
}
\]

Where:

- \(\theta\): current parameters.
- \(\alpha\): learning rate.
- \(\nabla L(\theta)\): gradient of the loss.

### Worked Example

Consider:

\[
L(w)=(w-3)^2
\]

Assume:

- Initial weight = 0.
- Learning rate = 0.1.

First iteration:

\[
w_{new}=0-0.1(2(0-3))
\]

\[
w_{new}=0.6
\]

Second iteration:

\[
w_{new}=0.6-0.1(2(0.6-3))
\]

\[
w_{new}=1.08
\]

Third iteration:

\[
w_{new}=1.08-0.1(2(1.08-3))
\]

\[
w_{new}=1.464
\]

The weight progressively approaches the optimal value of 3.

## 4. Learning Rate

The learning rate controls how large each parameter update is.

\[
\alpha
\]

A learning rate that is too small causes slow convergence.

A learning rate that is too large can cause overshooting, oscillation or divergence.

An appropriate learning rate enables stable and efficient optimization.

Common experimental values include:

- 0.1
- 0.01
- 0.001
- 0.0001

The best learning rate depends on the model, dataset and optimization algorithm.

## 5. Types of Gradient Descent

### 5.1 Batch Gradient Descent

Uses the entire training dataset to calculate the gradient before updating parameters.

\[
\theta_{new}
=
\theta_{old}
-
\alpha
\frac{1}{N}
\sum_{i=1}^{N}\nabla L_i(\theta)
\]

Where N is the number of training examples.

Advantages:

- Stable gradient estimates.
- Smooth convergence on suitable problems.

Disadvantages:

- Computationally expensive for large datasets.
- Requires processing the complete dataset for each update.

### 5.2 Stochastic Gradient Descent

Uses one randomly selected training example for each update.

\[
\theta_{new}
=
\theta_{old}
-
\alpha\nabla L_i(\theta)
\]

Advantages:

- Frequent updates.
- Can handle large datasets.
- Noisy updates can sometimes help escape problematic regions.

Disadvantages:

- Fluctuating loss.
- Noisy gradient estimates.

### 5.3 Mini-Batch Gradient Descent

Uses a subset of training examples for each update.

\[
\theta_{new}
=
\theta_{old}
-
\alpha
\frac{1}{B}
\sum_{i=1}^{B}\nabla L_i(\theta)
\]

Where B is the batch size.

Advantages:

- Efficient computation.
- Less noisy than single-example SGD.
- Works well with GPU acceleration.

Mini-batch gradient descent is widely used in deep learning.

### Comparison

| Method | Samples per update | Characteristic |
|---|---|---|
| Batch GD | Entire dataset | Stable, potentially expensive |
| SGD | One example | Frequent, noisy updates |
| Mini-batch GD | Small batch | Practical balance |

Note: SGD is also commonly used as the name of an optimizer that performs updates on mini-batches.

## 6. Local Minima, Global Minima and Saddle Points

### Global Minimum

The lowest loss value across the entire parameter space.

### Local Minimum

A point with lower loss than its nearby points, but not necessarily the lowest overall.

### Saddle Point

A point where the gradient may be zero, but the point is neither a local minimum nor a local maximum.

Deep neural networks have complex, non-convex loss landscapes, making optimization challenging.

## 7. Momentum Optimization

Momentum incorporates information from previous gradients into the current update.

\[
v_t=\beta v_{t-1}+\nabla L(\theta_t)
\]

\[
\theta_{t+1}=\theta_t-\alpha v_t
\]

Where:

- \(v_t\): accumulated update direction.
- \(\beta\): momentum coefficient.
- \(\alpha\): learning rate.

A commonly used momentum coefficient is 0.9.

Momentum can accelerate progress in consistent directions and reduce oscillations.

## 8. RMSProp

RMSProp adapts the learning rate for each parameter using a moving average of squared gradients.

\[
s_t=\beta s_{t-1}+(1-\beta)g_t^2
\]

Parameter update:

\[
\theta_{t+1}
=
\theta_t-
\frac{\alpha}{\sqrt{s_t}+\epsilon}g_t
\]

Where:

- \(g_t\): current gradient.
- \(s_t\): moving average of squared gradients.
- \(\epsilon\): small constant to prevent division by zero.

RMSProp adjusts update sizes based on recent gradient magnitudes.

## 9. Adam Optimizer

Adam stands for Adaptive Moment Estimation.

It combines ideas from momentum and RMSProp.

It maintains:

1. An exponentially weighted average of gradients.
2. An exponentially weighted average of squared gradients.

First moment:

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
\]

Second moment:

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
\]

Bias correction:

\[
\hat m_t=\frac{m_t}{1-\beta_1^t}
\]

\[
\hat v_t=\frac{v_t}{1-\beta_2^t}
\]

Update:

\[
\boxed{
\theta_{t+1}
=
\theta_t-
\frac{\alpha\hat m_t}{\sqrt{\hat v_t}+\epsilon}
}
\]

Typical starting values:

| Parameter | Typical value |
|---|---:|
| Learning rate | 0.001 |
| Beta 1 | 0.9 |
| Beta 2 | 0.999 |
| Epsilon | 1e-8 |

Adam is widely used in deep learning and transformer-based models.

It is not necessarily the best optimizer for every problem.

## 10. Feature Scaling and Optimization

Features with very different numerical ranges can make optimization inefficient.

Example:

- Age: 25–60.
- Annual income: 300,000–2,000,000.

Two common scaling techniques are:

### Standardization

\[
z=\frac{x-\mu}{\sigma}
\]

Produces features with approximately zero mean and unit standard deviation.

### Min-Max Scaling

\[
x'=\frac{x-x_{min}}{x_{max}-x_{min}}
\]

Maps values to a specified range, commonly [0, 1].

Feature scaling is important for gradient-based algorithms, including logistic regression, gradient-descent-based linear regression and neural networks.

## 11. Optimization in Deep Learning and LLMs

Optimization is fundamental to neural network training.

During LLM training:

1. Input tokens are converted into embeddings.
2. The transformer processes the input.
3. The model predicts the next token.
4. Predictions are compared with target tokens.
5. A loss value is calculated.
6. Backpropagation calculates gradients.
7. The optimizer updates model parameters.
8. The process repeats over training batches.

A simplified next-token training objective is:

\[
L(\theta)
=
-\sum_{t=1}^{T}
\log P_\theta(x_t\mid x_{<t})
\]

This is next-token cross-entropy loss.

The optimizer adjusts the model parameters to reduce this loss.

## 12. Important Optimization Concepts

| Concept | Meaning |
|---|---|
| Loss function | Measures prediction error |
| Gradient | Direction of steepest local increase |
| Learning rate | Controls update size |
| Gradient descent | Updates parameters using gradients |
| Batch GD | Uses the full dataset |
| SGD | Uses one example per update |
| Mini-batch GD | Uses a subset of examples |
| Momentum | Uses accumulated gradient direction |
| RMSProp | Adapts updates using squared gradients |
| Adam | Combines first- and second-moment estimates |
| Convergence | Progress toward a stable solution |

## 13. Knowledge Check

1. What is optimization in machine learning?
2. Explain the gradient descent update equation.
3. What happens when the learning rate is too high?
4. Explain batch, stochastic and mini-batch gradient descent.
5. What is the difference between a local and global minimum?
6. What is a saddle point?
7. How does momentum improve gradient descent?
8. How does RMSProp work?
9. Why is Adam popular in deep learning?
10. Why is feature scaling important for gradient-based optimization?
11. How does an optimizer contribute to LLM training?
12. What is the difference between backpropagation and optimization?

## 14. Practical Exercise

Implement and compare:

1. Batch Gradient Descent.
2. Stochastic Gradient Descent.
3. Mini-Batch Gradient Descent.
4. Gradient Descent with Momentum.
5. RMSProp.
6. Adam.
7. Different learning rates.
8. Loss convergence over iterations.
9. Optimization before and after feature scaling.
10. A PyTorch neural network trained using SGD and Adam.

The objective is to understand how different optimization algorithms behave when training actual machine learning models.

## 15. Final Takeaway

Gradient descent is the foundation of learning in many machine learning models.

The chain rule and backpropagation calculate gradients. Optimization algorithms use those gradients to improve model parameters.

Together, these concepts form the mathematical foundation of neural network training.

