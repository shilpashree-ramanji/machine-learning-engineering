

# Lesson 12 — Functions, Limits and Derivatives

## 1. Mathematical Functions

A function is a mathematical relationship that maps an input to an output.

\[
y=f(x)
\]

Where:
- x: Input.
- f: Function.
- y: Output.

Example:

\[
f(x)=2x+3
\]

For x = 4:

\[
f(4)=2(4)+3=11
\]

### Functions in Machine Learning

A linear regression model is a mathematical function:

\[
\hat y=wx+b
\]

Where:
- x: Input feature.
- w: Weight.
- b: Bias.
- ŷ: Predicted output.

Example:

\[
\hat y=3000x+500000
\]

For a house with an area of 1,000 square feet:

\[
\hat y=3000(1000)+500000
\]

\[
\hat y=3500000
\]

The predicted price is ₹35 lakh.

## 2. Types of Functions

### 2.1 Linear Function

\[
f(x)=mx+c
\]

Where m is the slope and c is the intercept.

Example:

\[
f(x)=3x+2
\]

Its graph is a straight line.

ML application: Linear regression.

### 2.2 Quadratic Function

\[
f(x)=ax^2+bx+c
\]

Example:

\[
f(x)=x^2+2x+1
\]

Its graph is a parabola.

ML application: Polynomial regression and quadratic optimization.

### 2.3 Polynomial Function

\[
f(x)=a_nx^n+\cdots+a_2x^2+a_1x+a_0
\]

Example:

\[
f(x)=2x^3+3x^2+4x+5
\]

ML application: Polynomial feature transformations.

### 2.4 Exponential Function

\[
f(x)=a^x
\]

Example:

\[
f(x)=2^x
\]

ML applications:
- Exponential transformations.
- Probability calculations.
- Softmax functions.

### 2.5 Logarithmic Function

\[
y=\log(x)
\]

It is the inverse of an exponential function.

ML applications:
- Log loss.
- Log-likelihood.
- Cross-entropy loss.

### 2.6 Sigmoid Function

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

Its output lies between 0 and 1.

ML applications:
- Logistic regression.
- Binary classification.
- Probability estimation.

### 2.7 ReLU Function

ReLU stands for Rectified Linear Unit.

\[
ReLU(x)=\max(0,x)
\]

For negative inputs, the output is zero. For positive inputs, the output equals the input.

ML application: Neural network activation functions.

## 3. Domain and Range

**Domain:** The set of all valid input values.

**Range:** The set of all possible output values.

Example:

\[
f(x)=x^2
\]

For real-valued inputs:

Domain:

\[
(-\infty,\infty)
\]

Range:

\[
[0,\infty)
\]

Another example:

\[
f(x)=\log(x)
\]

Its real-valued domain is:

\[
x>0
\]

### ML relevance

Domain and range help us understand:
- Valid inputs to mathematical transformations.
- Constraints on activation functions.
- Feature transformations.
- Numerical stability.

## 4. Limits

A limit describes the value that a function approaches as its input approaches a particular point.

Notation:

\[
\lim_{x\to a}f(x)=L
\]

Example:

\[
\lim_{x\to2}(2x+3)=7
\]

### 4.1 Left-hand limit

The value approached when x approaches a point from the left.

\[
\lim_{x\to a^-}f(x)
\]

### 4.2 Right-hand limit

The value approached when x approaches a point from the right.

\[
\lim_{x\to a^+}f(x)
\]

A two-sided limit exists when both one-sided limits exist and are equal.

\[
\lim_{x\to a^-}f(x)
=
\lim_{x\to a^+}f(x)
\]

### 4.3 Limits at infinity

Example:

\[
\lim_{x\to\infty}\frac{1}{x}=0
\]

As x increases indefinitely, the function approaches zero.

## 5. Continuity

A function is continuous at a point if:

1. The function is defined at that point.
2. The limit exists at that point.
3. The limit equals the function value.

\[
\lim_{x\to a}f(x)=f(a)
\]

Intuitively, the graph has no break, jump or hole at that point.

### ML relevance

Many optimization algorithms work with continuous or piecewise-continuous objective functions.

Understanding continuity helps us reason about loss functions and numerical optimization.

## 6. Derivatives

A derivative measures the instantaneous rate of change of a function with respect to its input.

Notation:

\[
f'(x)=\frac{dy}{dx}
\]

Example:

\[
f(x)=x^2
\]

Its derivative is:

\[
f'(x)=2x
\]

At x = 3:

\[
f'(3)=6
\]

This means the instantaneous rate of change at x = 3 is 6.

### Geometric interpretation

A derivative represents the slope of the tangent line to a function at a particular point.

- Positive derivative: Increasing locally.
- Negative derivative: Decreasing locally.
- Zero derivative: Horizontal tangent.

## 7. Derivative from First Principles

The formal definition is:

\[
f'(x)=\lim_{h\to0}
\frac{f(x+h)-f(x)}{h}
\]

Where h is a small change in input.

### Worked example

Given:

\[
f(x)=x^2
\]

Then:

\[
f'(x)=\lim_{h\to0}
\frac{(x+h)^2-x^2}{h}
\]

Expand:

\[
=\lim_{h\to0}
\frac{x^2+2xh+h^2-x^2}{h}
\]

Simplify:

\[
=\lim_{h\to0}(2x+h)
\]

Therefore:

\[
\boxed{f'(x)=2x}
\]

## 8. Rules of Differentiation

### 8.1 Constant Rule

\[
\frac{d}{dx}(c)=0
\]

### 8.2 Power Rule

\[
\frac{d}{dx}(x^n)=nx^{n-1}
\]

Example:

\[
\frac{d}{dx}(x^3)=3x^2
\]

### 8.3 Constant Multiple Rule

\[
\frac{d}{dx}[cf(x)]=cf'(x)
\]

Example:

\[
\frac{d}{dx}(5x^2)=10x
\]

### 8.4 Sum Rule

\[
\frac{d}{dx}[f(x)+g(x)]
=f'(x)+g'(x)
\]

Example:

\[
\frac{d}{dx}(x^2+3x)=2x+3
\]

### 8.5 Difference Rule

\[
\frac{d}{dx}[f(x)-g(x)]
=f'(x)-g'(x)
\]

Example:

\[
\frac{d}{dx}(x^3-4x)=3x^2-4
\]

### 8.6 Product Rule

\[
\frac{d}{dx}(uv)=u'v+uv'
\]

Example:

\[
f(x)=x^2(x+3)
\]

\[
f'(x)=2x(x+3)+x^2
\]

\[
\boxed{f'(x)=3x^2+6x}
\]

### 8.7 Quotient Rule

\[
\frac{d}{dx}\left(\frac uv\right)
=
\frac{vu'-uv'}{v^2}
\]

Example:

\[
f(x)=\frac{x^2}{x+1}
\]

\[
f'(x)=\frac{(x+1)(2x)-x^2}{(x+1)^2}
\]

\[
\boxed{f'(x)=\frac{x^2+2x}{(x+1)^2}}
\]

### 8.8 Exponential Rule

\[
\frac{d}{dx}(e^x)=e^x
\]

More generally:

\[
\frac{d}{dx}(e^{ax})=ae^{ax}
\]

### 8.9 Logarithmic Rule

\[
\frac{d}{dx}(\ln x)=\frac1x
\]

### 8.10 Trigonometric Rules

\[
\frac{d}{dx}(\sin x)=\cos x
\]

\[
\frac{d}{dx}(\cos x)=-\sin x
\]

\[
\frac{d}{dx}(\tan x)=\sec^2 x
\]

## 9. Derivatives of ML Activation Functions

### Sigmoid derivative

\[
\sigma(x)=\frac{1}{1+e^{-x}}
\]

Its derivative is:

\[
\sigma'(x)=\sigma(x)(1-\sigma(x))
\]

This derivative is used in neural network gradient calculations.

### ReLU derivative

\[
ReLU(x)=\max(0,x)
\]

\[
ReLU'(x)=
\begin{cases}
0 & x<0\\
1 & x>0
\end{cases}
\]

At x = 0, the classical derivative is undefined. Implementations commonly choose zero as a subgradient convention.

## 10. Why Derivatives Matter in Machine Learning

Consider a model that makes predictions and calculates a loss.

Mean Squared Error:

\[
L(w)=\frac1n\sum_{i=1}^{n}(y_i-\hat y_i)^2
\]

If the model has an adjustable parameter w, we calculate:

\[
\frac{dL}{dw}
\]

This derivative tells us how the loss changes when we change w.

It helps determine which direction to move the parameter to reduce the loss.

This is the mathematical foundation of gradient-based optimization.

## 11. Numerical Differentiation

Sometimes calculating an analytical derivative is difficult.

We can approximate it numerically.

### Forward difference

\[
f'(x)\approx\frac{f(x+h)-f(x)}h
\]

### Central difference

\[
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}
\]

Central differences generally provide a more accurate approximation for smooth functions when an appropriate step size is selected.

### Numerical differentiation in ML

It is useful for:
- Checking analytical gradients.
- Debugging custom loss functions.
- Validating automatic differentiation.
- Understanding optimization behaviour.

## 12. Key Takeaways

- A function maps inputs to outputs.
- ML models are mathematical functions.
- Limits describe the behaviour of functions near a point.
- Continuity describes whether a function is uninterrupted at a point.
- Derivatives measure instantaneous rates of change.
- Differentiation provides the foundation for gradient-based learning.
- Sigmoid and ReLU derivatives are important in neural networks.
- Numerical differentiation approximates derivatives using small changes in input.

## 13. Knowledge Check

1. What is a mathematical function?
2. What are domain and range?
3. What is the difference between a limit and a function value?
4. What does continuity mean?
5. What does a derivative represent geometrically?
6. Explain the power rule.
7. Differentiate \(f(x)=4x^3+2x^2+5x+7\).
8. What is the derivative of \(e^x\)?
9. Why are derivatives important in machine learning?
10. What is the difference between analytical and numerical differentiation?

## 14. Practical Exercise

Implement the following in Python:

1. Evaluate linear, quadratic and polynomial functions.
2. Plot exponential and logarithmic functions.
3. Visualize sigmoid and ReLU activation functions.
4. Approximate derivatives using forward differences.
5. Approximate derivatives using central differences.
6. Compare numerical derivatives with analytical derivatives.
7. Calculate derivatives for polynomial functions.
8. Calculate sigmoid and ReLU derivatives.
9. Visualize tangent lines at different points of a function.
10. Experiment with different numerical step sizes.

