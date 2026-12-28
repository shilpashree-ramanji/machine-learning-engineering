# Lesson 02 — Vector Operations and Dot Product

## 1. Introduction

Vectors are fundamental mathematical structures in machine learning.

Vector operations allow us to combine, scale, compare and transform numerical representations.

They are used in:

- Feature engineering
- Linear regression
- Neural networks
- Embedding similarity
- Optimization algorithms
- Recommendation systems

## 2. Vector Addition

Vector addition means adding corresponding elements of two vectors.

Given:

\[
A=[2,3,4]
\]

\[
B=[1,5,2]
\]

Then:

\[
A+B=[3,8,6]
\]

Both vectors must have the same dimensions.

## 3. Vector Subtraction

Vector subtraction means subtracting corresponding elements.

\[
A-B=[2-1,3-5,4-2]
\]

\[
A-B=[1,-2,2]
\]

Applications include calculating differences between feature vectors and measuring prediction errors.

## 4. Scalar Multiplication

Scalar multiplication means multiplying every element of a vector by a scalar.

Given:

\[
A=[2,3,4], \quad c=3
\]

\[
cA=[6,9,12]
\]

Applications include scaling vectors and updating model parameters.

## 5. Element-wise Multiplication

Element-wise multiplication multiplies corresponding elements of two vectors.

\[
A=[2,3,4]
\]

\[
B=[1,5,2]
\]

\[
A\odot B=[2,15,8]
\]

This operation is also called the Hadamard product.

It is different from the dot product because it does not sum the resulting elements.

## 6. Dot Product

The dot product multiplies corresponding elements and adds their products.

General formula:

\[
A\cdot B=\sum_{i=1}^{n} A_iB_i
\]

Example:

\[
A=[2,3,4]
\]

\[
B=[1,5,2]
\]

\[
A\cdot B=(2\times1)+(3\times5)+(4\times2)
\]

\[
=2+15+8=25
\]

The result of a dot product is a scalar.

### Geometric Interpretation

The dot product can also be calculated using vector magnitudes and the angle between them.

\[
A\cdot B=\|A\|\|B\|\cos\theta
\]

Where:

- A and B are vectors.
- \(\|A\|\) and \(\|B\|\) are their magnitudes.
- \(\theta\) is the angle between them.

Interpretation:

- Positive dot product: angle is less than 90 degrees.
- Zero dot product: vectors are perpendicular.
- Negative dot product: angle is greater than 90 degrees.

## 7. Vector Magnitude

The magnitude or Euclidean norm of a vector represents its length.

For:

\[
A=[a_1,a_2,\ldots,a_n]
\]

The magnitude is:

\[
\|A\|=\sqrt{\sum_{i=1}^{n}a_i^2}
\]

Example:

\[
A=[3,4]
\]

\[
\|A\|=\sqrt{3^2+4^2}
\]

\[
\|A\|=5
\]

Vector magnitude will be explored in more detail in Lesson 04.

## 8. Dot Product in Machine Learning

### Linear Regression

A linear regression model calculates a weighted sum of input features.

\[
y=\mathbf{w}\cdot\mathbf{x}+b
\]

Where:

- x represents input features.
- w represents learned weights.
- b represents the bias.
- y represents the predicted output.

Example:

\[
x=[2,3,4]
\]

\[
w=[0.5,0.2,0.8]
\]

\[
b=1
\]

\[
y=(2\times0.5)+(3\times0.2)+(4\times0.8)+1
\]

\[
y=5.2
\]

### Embedding Similarity

Text embedding models convert text into numerical vectors.

Dot products can measure alignment between embedding vectors.

For normalized vectors, the dot product equals cosine similarity.

This is useful in semantic search and retrieval-augmented generation systems.

### Neural Networks

Neural network layers calculate weighted sums using dot products and matrix multiplication.

The learned weights determine how strongly each input feature contributes to the output.

## 9. NumPy Operations

NumPy provides convenient vector operations:

| Operation | NumPy |
|---|---|
| Addition | `np.add(a, b)` |
| Subtraction | `np.subtract(a, b)` |
| Scalar multiplication | `a * scalar` |
| Element-wise multiplication | `a * b` |
| Dot product | `np.dot(a, b)` |
| Dot product alternative | `a @ b` |

## 10. Key Takeaways

- Vector addition and subtraction operate element by element.
- Scalar multiplication scales every vector component.
- Element-wise multiplication multiplies corresponding elements.
- Dot product multiplies corresponding elements and sums the results.
- Dot product produces a scalar.
- Dot products are fundamental to linear models and neural networks.
- Normalized vector dot products are equivalent to cosine similarity.

## 11. Knowledge Check

1. What is the difference between element-wise multiplication and dot product?
2. What is the output shape of a dot product between two one-dimensional vectors of equal length?
3. Can you calculate the dot product of vectors with different lengths?
4. What does a zero dot product indicate for two non-zero vectors?
5. How is the dot product used in linear regression?
6. Why are dot products important in neural networks?
7. When does the dot product equal cosine similarity?

## 12. Practical Exercise

Using NumPy:

1. Create two vectors of equal length.
2. Perform vector addition.
3. Perform vector subtraction.
4. Multiply one vector by a scalar.
5. Perform element-wise multiplication.
6. Calculate the dot product using `np.dot()`.
7. Calculate the dot product using `@`.
8. Calculate the magnitude of each vector.
9. Verify that both dot product implementations produce the same result.

**Completion criteria:** Understand vector operations, calculate dot products manually and implement them confidently using NumPy.