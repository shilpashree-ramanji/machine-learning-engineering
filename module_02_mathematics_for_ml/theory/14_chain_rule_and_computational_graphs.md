

# Lesson 14 — Chain Rule and Computational Graphs

## 1. Introduction

Machine learning models perform multiple mathematical operations to generate predictions.

A neural network typically:

1. Receives input features.
2. Multiplies inputs by weights.
3. Adds biases.
4. Applies activation functions.
5. Produces predictions.
6. Calculates a loss.

To understand how changing an initial weight affects the final loss, we need to calculate derivatives across these connected operations.

The chain rule makes this possible.

## 2. Chain Rule

The chain rule is a differentiation technique used to calculate the derivative of a composite function.

A composite function is a function inside another function.

Suppose:

\[
y=f(g(x))
\]

The chain rule states:

\[
\frac{dy}{dx}
=
\frac{dy}{du}\times\frac{du}{dx}
\]

Where:

\[
u=g(x)
\]

In simple terms, differentiate the outer function and multiply it by the derivative of the inner function.

### Example 1

Given:

\[
y=(3x+2)^2
\]

Let:

\[
u=3x+2
\]

Then:

\[
y=u^2
\]

Differentiate:

\[
\frac{dy}{du}=2u
\]

\[
\frac{du}{dx}=3
\]

Applying the chain rule:

\[
\frac{dy}{dx}=2u\times3
\]

Substitute u:

\[
\frac{dy}{dx}=6(3x+2)
\]

Therefore:

\[
\boxed{\frac{dy}{dx}=18x+12}
\]

### Example 2 — Exponential function

Given:

\[
y=e^{3x}
\]

Using the chain rule:

\[
\frac{dy}{dx}=3e^{3x}
\]

### Example 3 — Logarithmic function

Given:

\[
y=\ln(x^2+1)
\]

\[
\frac{dy}{dx}
=
\frac{1}{x^2+1}\times2x
\]

Therefore:

\[
\boxed{\frac{dy}{dx}=\frac{2x}{x^2+1}}
\]

### Example 4 — Nested functions

Given:

\[
y=(2x^2+3x+1)^4
\]

Outer derivative:

\[
4(2x^2+3x+1)^3
\]

Inner derivative:

\[
4x+3
\]

Therefore:

\[
\boxed{
\frac{dy}{dx}
=
4(2x^2+3x+1)^3(4x+3)
}
\]

## 3. Computational Graphs

A computational graph is a directed graph representing a mathematical computation as a sequence of operations.

Each node represents:
- An input.
- An intermediate value.
- A mathematical operation.
- An output.

Consider:

\[
y=(x+2)^2
\]

Break it into operations:

\[
a=x+2
\]

\[
y=a^2
\]

At x = 3:

\[
a=3+2=5
\]

\[
y=5^2=25
\]

Computational graphs make the flow of mathematical operations explicit.

## 4. Forward Pass

The forward pass evaluates the computational graph from input to output.

For:

\[
y=(x+2)^2
\]

At x = 3:

| Operation | Result |
|---|---:|
| Input x | 3 |
| Add 2 | 5 |
| Square | 25 |

In neural networks, the forward pass produces predictions and calculates the loss.

## 5. Backward Pass

The backward pass calculates derivatives from the output back towards the inputs.

For:

\[
y=(x+2)^2
\]

Let:

\[
a=x+2
\]

\[
y=a^2
\]

We have:

\[
\frac{dy}{da}=2a
\]

And:

\[
\frac{da}{dx}=1
\]

Using the chain rule:

\[
\frac{dy}{dx}
=
\frac{dy}{da}\times\frac{da}{dx}
\]

At x = 3:

\[
\frac{dy}{dx}=2(5)\times1
\]

\[
\boxed{\frac{dy}{dx}=10}
\]

The backward pass propagates derivatives through the computational graph.

## 6. Chain Rule with Multiple Variables

Consider:

\[
z=x^2+y^2
\]

And:

\[
L=z^2
\]

We want to calculate:

\[
\frac{\partial L}{\partial x}
\]

Using the chain rule:

\[
\frac{\partial L}{\partial x}
=
\frac{\partial L}{\partial z}
\times
\frac{\partial z}{\partial x}
\]

Calculate:

\[
\frac{\partial L}{\partial z}=2z
\]

\[
\frac{\partial z}{\partial x}=2x
\]

Therefore:

\[
\frac{\partial L}{\partial x}=4xz
\]

Substitute z:

\[
\boxed{
\frac{\partial L}{\partial x}
=
4x(x^2+y^2)
}
\]

Similarly:

\[
\boxed{
\frac{\partial L}{\partial y}
=
4y(x^2+y^2)
}
\]

## 7. Chain Rule in Neural Networks

Consider a simple neuron:

\[
z=wx+b
\]

Apply sigmoid:

\[
\hat y=\sigma(z)
\]

Calculate the squared error:

\[
L=(\hat y-y)^2
\]

We want:

\[
\frac{\partial L}{\partial w}
\]

Using the chain rule:

\[
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial\hat y}
\times
\frac{\partial\hat y}{\partial z}
\times
\frac{\partial z}{\partial w}
\]

Each component:

\[
\frac{\partial L}{\partial\hat y}
=
2(\hat y-y)
\]

\[
\frac{\partial\hat y}{\partial z}
=
\hat y(1-\hat y)
\]

\[
\frac{\partial z}{\partial w}=x
\]

Therefore:

\[
\boxed{
\frac{\partial L}{\partial w}
=
2(\hat y-y)\hat y(1-\hat y)x
}
\]

This is how the chain rule helps calculate the gradient of a neural network's loss with respect to its weights.

## 8. Backpropagation

Backpropagation is an algorithm that efficiently calculates gradients of a neural network's loss with respect to its trainable parameters.

It uses:
- Computational graphs.
- Chain rule.
- Partial derivatives.
- Gradient propagation.

### Training steps

1. Forward pass: Calculate predictions.
2. Loss calculation: Compare predictions with actual values.
3. Backward pass: Calculate gradients.
4. Parameter update: An optimizer adjusts parameters.
5. Repeat: Continue across batches and epochs.

### Important distinction

Backpropagation calculates gradients.

Gradient descent or another optimizer uses those gradients to update parameters.

They are related but not the same thing.

## 9. Computational Graphs in PyTorch

PyTorch provides automatic differentiation using its autograd engine.

Example:

```python
import torch

x = torch.tensor(3.0, requires_grad=True)

a = x + 2
y = a ** 2

y.backward()

print(x.grad)
```

Output:

```text
tensor(10.)
```

PyTorch automatically calculates derivatives using the computational graph.

Its dynamic autograd graph is built as operations execute.

## 10. Computational Graphs in LLMs

LLMs contain many connected mathematical operations:

1. Token embeddings.
2. Positional information.
3. Attention operations.
4. Feed-forward layers.
5. Normalization.
6. Output projection.
7. Probability distributions over tokens.
8. Loss calculation during training.

During training, backpropagation propagates gradients through these connected operations.

These gradients are used to update the model's trainable parameters.

This is fundamental to training transformer-based language models.

## 11. Key Takeaways

- The chain rule calculates derivatives of composite functions.
- Computational graphs represent mathematical operations as connected nodes.
- The forward pass calculates outputs.
- The backward pass calculates gradients.
- Backpropagation uses the chain rule to calculate gradients efficiently.
- Neural networks rely on backpropagation during training.
- PyTorch automates gradient calculations through autograd.
- Backpropagation calculates gradients; optimizers update parameters.

## 12. Knowledge Check

1. What is a composite function?
2. Explain the chain rule.
3. What is a computational graph?
4. What happens during the forward pass?
5. What happens during the backward pass?
6. How does the chain rule calculate neural network gradients?
7. What is the difference between backpropagation and gradient descent?
8. Why do neural networks need automatic differentiation?
9. How does PyTorch calculate gradients?
10. How is backpropagation relevant to LLM training?

## 13. Practical Exercise

Implement the following in Python:

1. Differentiate nested mathematical functions using the chain rule.
2. Build a computational graph manually.
3. Calculate forward-pass values.
4. Calculate backward-pass derivatives manually.
5. Implement a simple neuron using NumPy.
6. Calculate its weight and bias gradients.
7. Compare manual gradients with numerical gradients.
8. Implement the same neuron using PyTorch.
9. Use `backward()` to calculate gradients.
10. Compare manually calculated gradients with PyTorch gradients.

