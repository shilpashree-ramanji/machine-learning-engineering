

# Lesson 13 — Partial Derivatives and Gradients

## 1. Introduction

In Lesson 12, we learned derivatives for functions with one input variable.

However, machine learning models generally have multiple parameters.

Consider:

\[
\hat y=w_1x_1+w_2x_2+b
\]

Where:
- \(w_1\): Weight for the first feature.
- \(w_2\): Weight for the second feature.
- \(b\): Bias.

We need to understand how changing each parameter affects the model's loss.

This is where partial derivatives and gradients become important.

## 2. Multivariable Functions

A multivariable function takes multiple inputs.

Example:

\[
f(x,y)=x^2+y^2
\]

At:

\[
x=3,\quad y=4
\]

\[
f(3,4)=3^2+4^2=25
\]

Unlike a single-variable function, this function has two independent input variables.

## 3. Partial Derivatives

A partial derivative measures how a multivariable function changes with respect to one variable while holding the other variables constant.

Notation:

\[
\frac{\partial f}{\partial x}
\]

Consider:

\[
f(x,y)=x^2+y^2
\]

### 3.1 Partial derivative with respect to x

Treat y as a constant.

\[
\frac{\partial f}{\partial x}=2x
\]

### 3.2 Partial derivative with respect to y

Treat x as a constant.

\[
\frac{\partial f}{\partial y}=2y
\]

At:

\[
x=3,\quad y=4
\]

\[
\frac{\partial f}{\partial x}=6
\]

\[
\frac{\partial f}{\partial y}=8
\]

Interpretation:

- Changing x affects the function at a rate of 6 at this point.
- Changing y affects the function at a rate of 8 at this point.

## 4. Rules of Partial Differentiation

The rules are similar to ordinary differentiation, except that all other variables are treated as constants.

### Example 1

\[
f(x,y)=3x^2+4y^2+5xy
\]

With respect to x:

\[
\frac{\partial f}{\partial x}=6x+5y
\]

With respect to y:

\[
\frac{\partial f}{\partial y}=8y+5x
\]

### Example 2

\[
f(x,y)=x^3y+2xy^2
\]

With respect to x:

\[
\frac{\partial f}{\partial x}=3x^2y+2y^2
\]

With respect to y:

\[
\frac{\partial f}{\partial y}=x^3+4xy
\]

### Example 3 — Exponential function

\[
f(x,y)=e^{xy}
\]

With respect to x:

\[
\frac{\partial f}{\partial x}=ye^{xy}
\]

With respect to y:

\[
\frac{\partial f}{\partial y}=xe^{xy}
\]

The chain rule is used because the exponent depends on the variable.

## 5. Second-Order Partial Derivatives

A function can be differentiated more than once.

Consider:

\[
f(x,y)=x^3+2xy+y^2
\]

First-order derivatives:

\[
\frac{\partial f}{\partial x}=3x^2+2y
\]

\[
\frac{\partial f}{\partial y}=2x+2y
\]

Second-order derivatives:

\[
\frac{\partial^2f}{\partial x^2}=6x
\]

\[
\frac{\partial^2f}{\partial y^2}=2
\]

Mixed partial derivatives:

\[
\frac{\partial^2f}{\partial y\partial x}=2
\]

\[
\frac{\partial^2f}{\partial x\partial y}=2
\]

For sufficiently smooth functions, mixed partial derivatives are equal. This is known as Clairaut's theorem.

## 6. Gradient

A gradient is a vector containing all first-order partial derivatives of a scalar-valued multivariable function.

For:

\[
f(x,y)
\]

The gradient is:

\[
\nabla f=
\begin{bmatrix}
\frac{\partial f}{\partial x}\\
\frac{\partial f}{\partial y}
\end{bmatrix}
\]

The symbol \(\nabla\) is called nabla or del.

### Example

Given:

\[
f(x,y)=x^2+y^2
\]

Then:

\[
\nabla f=
\begin{bmatrix}
2x\\
2y
\end{bmatrix}
\]

At:

\[
(x,y)=(3,4)
\]

\[
\nabla f=
\begin{bmatrix}
6\\
8
\end{bmatrix}
\]

### What does the gradient tell us?

The gradient points in the direction of steepest local increase of a differentiable function.

Its magnitude represents the maximum directional rate of increase.

To reduce the function locally, we move in the opposite direction.

## 7. Gradient in Machine Learning

Consider a model with two adjustable parameters:

\[
L(w_1,w_2)
\]

Where L represents the loss function.

We want to find values of \(w_1\) and \(w_2\) that minimise the loss.

The gradient is:

\[
\nabla L=
\begin{bmatrix}
\frac{\partial L}{\partial w_1}\\
\frac{\partial L}{\partial w_2}
\end{bmatrix}
\]

Example:

\[
L(w_1,w_2)=w_1^2+2w_2^2
\]

Partial derivatives:

\[
\frac{\partial L}{\partial w_1}=2w_1
\]

\[
\frac{\partial L}{\partial w_2}=4w_2
\]

At:

\[
w_1=3,\quad w_2=2
\]

\[
\nabla L=
\begin{bmatrix}
6\\
8
\end{bmatrix}
\]

This tells us how sensitive the loss is to each parameter.

The gradient is used to update model parameters in gradient-based optimization.

## 8. Jacobian Matrix

The Jacobian contains the first-order partial derivatives of a vector-valued function with respect to all its input variables.

Suppose:

\[
f(x,y)=
\begin{bmatrix}
x^2+y\\
xy
\end{bmatrix}
\]

The Jacobian is:

\[
J=
\begin{bmatrix}
\frac{\partial f_1}{\partial x} &
\frac{\partial f_1}{\partial y}\\
\frac{\partial f_2}{\partial x} &
\frac{\partial f_2}{\partial y}
\end{bmatrix}
\]

Therefore:

\[
J=
\begin{bmatrix}
2x&1\\
y&x
\end{bmatrix}
\]

### Applications

- Neural networks.
- Backpropagation.
- Multivariable transformations.
- Automatic differentiation.
- Computer vision and robotics.

## 9. Hessian Matrix

The Hessian contains all second-order partial derivatives of a scalar-valued function.

For:

\[
f(x,y)
\]

The Hessian is:

\[
H=
\begin{bmatrix}
\frac{\partial^2f}{\partial x^2}
&
\frac{\partial^2f}{\partial x\partial y}\\
\frac{\partial^2f}{\partial y\partial x}
&
\frac{\partial^2f}{\partial y^2}
\end{bmatrix}
\]

Example:

\[
f(x,y)=x^2+3xy+2y^2
\]

First derivatives:

\[
\frac{\partial f}{\partial x}=2x+3y
\]

\[
\frac{\partial f}{\partial y}=3x+4y
\]

Second derivatives:

\[
\frac{\partial^2f}{\partial x^2}=2
\]

\[
\frac{\partial^2f}{\partial x\partial y}=3
\]

\[
\frac{\partial^2f}{\partial y\partial x}=3
\]

\[
\frac{\partial^2f}{\partial y^2}=4
\]

Therefore:

\[
H=
\begin{bmatrix}
2&3\\
3&4
\end{bmatrix}
\]

### Why is the Hessian important?

It helps us understand the curvature of a function.

Applications:
- Second-order optimization.
- Newton's method.
- Analysing local minima and maxima.
- Understanding optimization landscapes.

## 10. Gradient, Jacobian and Hessian Comparison

| Concept | Contains | Primary use |
|---|---|---|
| Partial derivative | Change with respect to one variable | Sensitivity |
| Gradient | First derivatives of scalar output | Optimization |
| Jacobian | First derivatives of multiple outputs | Transformations |
| Hessian | Second derivatives | Curvature |

## 11. Gradient Descent Connection

To minimise:

\[
L(w_1,w_2)
\]

Calculate its gradient:

\[
\nabla L
\]

Update the parameters in the opposite direction:

\[
w_{new}=w_{old}-\eta\nabla L
\]

Where:
- w = Model parameters.
- η = Learning rate.
- ∇L = Gradient of the loss.

This update moves the parameters towards a lower loss for a suitably chosen learning rate and optimization setting.

Gradient descent will be covered in detail in Lesson 15.

## 12. Automatic Differentiation

Modern ML frameworks calculate derivatives automatically.

Frameworks such as PyTorch and TensorFlow provide automatic differentiation.

Example:

```python
import torch

x = torch.tensor(3.0, requires_grad=True)

y = x**2

y.backward()

print(x.grad)
```

Output:

```text
tensor(6.)
```

Because:

\[
\frac{d}{dx}(x^2)=2x
\]

At x = 3, the derivative is 6.

Automatic differentiation tracks mathematical operations and calculates gradients efficiently.

It is essential for training neural networks with millions or billions of parameters.

## 13. Key Takeaways

- Partial derivatives measure the effect of changing one variable while holding others constant.
- Gradients collect first-order partial derivatives.
- The gradient points in the direction of steepest local increase.
- The Jacobian handles vector-valued functions.
- The Hessian captures second-order derivatives and curvature.
- Automatic differentiation powers modern neural network training.
- Gradient descent uses gradients to update model parameters.

## 14. Knowledge Check

1. What is a multivariable function?
2. What is a partial derivative?
3. Why do we hold other variables constant?
4. Calculate both partial derivatives of \(f(x,y)=x^2+3xy+y^2\).
5. What does a gradient represent?
6. What is the difference between a gradient and a Jacobian?
7. What information does a Hessian contain?
8. Why is the gradient direction reversed during gradient descent?
9. What is automatic differentiation?
10. Why is automatic differentiation useful for deep learning?

## 15. Practical Exercise

Implement the following in Python:

1. Create multivariable functions.
2. Calculate partial derivatives analytically.
3. Calculate partial derivatives numerically.
4. Compare analytical and numerical gradients.
5. Calculate gradients using NumPy.
6. Visualize gradient vectors on a contour plot.
7. Construct a Jacobian matrix.
8. Calculate a Hessian matrix.
9. Use PyTorch automatic differentiation.
10. Perform a gradient update for a two-parameter loss function.

