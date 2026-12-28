# Lesson 03 — Matrix Operations and Matrix Multiplication

## 1. Introduction

A matrix is a two-dimensional numerical structure organized into rows and columns.

Matrices are fundamental to machine learning because datasets, model weights and neural network computations are commonly represented using matrices.

## 2. Matrix Representation

A matrix is represented as:

\[
A\in\mathbb{R}^{m\times n}
\]

Where:

- m = number of rows.
- n = number of columns.

Example:

\[
A=
\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}
\]

Shape = (2, 3).

## 3. Matrix Addition

Matrix addition adds corresponding elements.

\[
A+B=
\begin{bmatrix}
a_{11}+b_{11}&a_{12}+b_{12}\\
a_{21}+b_{21}&a_{22}+b_{22}
\end{bmatrix}
\]

Both matrices must have the same shape.

## 4. Matrix Subtraction

Matrix subtraction subtracts corresponding elements.

\[
A-B=
\begin{bmatrix}
a_{11}-b_{11}&a_{12}-b_{12}\\
a_{21}-b_{21}&a_{22}-b_{22}
\end{bmatrix}
\]

Both matrices must have the same shape.

## 5. Scalar Multiplication

Scalar multiplication multiplies every matrix element by a scalar.

\[
cA=
\begin{bmatrix}
ca_{11}&ca_{12}\\
ca_{21}&ca_{22}
\end{bmatrix}
\]

## 6. Matrix Transpose

The transpose of a matrix converts rows into columns and columns into rows.

\[
A=
\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}
\]

\[
A^T=
\begin{bmatrix}
1&4\\
2&5\\
3&6
\end{bmatrix}
\]

If A has shape (m, n), its transpose has shape (n, m).

Important property:

\[
(A^T)^T=A
\]

## 7. Matrix Multiplication

Matrix multiplication combines rows of the first matrix with columns of the second matrix.

Given:

\[
A=
\begin{bmatrix}
1&2\\
3&4
\end{bmatrix}
\]

\[
B=
\begin{bmatrix}
5&6\\
7&8
\end{bmatrix}
\]

The product is:

\[
AB=
\begin{bmatrix}
19&22\\
43&50
\end{bmatrix}
\]

Each output element is calculated using a dot product between a row of A and a column of B.

### Dimension Compatibility

For:

\[
A_{m\times n}B_{n\times p}
\]

The output shape is:

\[
(m\times p)
\]

The inner dimensions must match.

Example:

\[
(3\times4)(4\times2)=(3\times2)
\]

Matrix multiplication is not generally commutative:

\[
AB\neq BA
\]

## 8. Element-wise Multiplication vs Matrix Multiplication

Element-wise multiplication multiplies corresponding positions.

Matrix multiplication calculates row-column dot products.

These operations are mathematically different.

In NumPy:

- `A * B` performs element-wise multiplication.
- `A @ B` performs matrix multiplication.
- `np.matmul(A, B)` performs matrix multiplication.
- `np.dot(A, B)` calculates a dot product for 1D arrays and performs matrix multiplication for compatible 2D arrays.

## 9. Identity Matrix

An identity matrix is a square matrix with ones on the main diagonal and zeros elsewhere.

\[
I=
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
\]

For a compatible matrix A:

\[
AI=IA=A
\]

## 10. Inverse Matrix

The inverse of a square matrix A is denoted by:

\[
A^{-1}
\]

It satisfies:

\[
AA^{-1}=A^{-1}A=I
\]

For a 2 × 2 matrix:

\[
A=
\begin{bmatrix}
a&b\\
c&d
\end{bmatrix}
\]

\[
A^{-1}=
\frac{1}{ad-bc}
\begin{bmatrix}
d&-b\\
-c&a
\end{bmatrix}
\]

The inverse exists only when the matrix is nonsingular.

The determinant must be non-zero.

## 11. Applications in Machine Learning

### Linear Regression

\[
Y=XW+b
\]

Where X represents input features and W represents learned weights.

### Neural Networks

\[
Z=XW+b
\]

\[
A=f(Z)
\]

Matrix multiplication combines input features with learned weights.

### Transformers

Matrix multiplication is used in query, key and value projections, attention score calculations and output transformations.

### Batch Processing

Matrix operations allow multiple observations to be processed efficiently in a single operation.

## 12. NumPy Operations

| Operation | NumPy |
|---|---|
| Addition | `A + B` |
| Subtraction | `A - B` |
| Scalar multiplication | `A * scalar` |
| Element-wise multiplication | `A * B` |
| Transpose | `A.T` |
| Matrix multiplication | `A @ B` |
| Identity matrix | `np.eye(n)` |
| Determinant | `np.linalg.det(A)` |
| Inverse | `np.linalg.inv(A)` |

For numerical stability, solving linear systems using `np.linalg.solve()` is generally preferable to explicitly calculating an inverse.

## 13. Key Takeaways

- Matrices organize numerical values into rows and columns.
- Matrix addition and subtraction require matching shapes.
- Transpose swaps rows and columns.
- Matrix multiplication requires matching inner dimensions.
- Matrix multiplication is not generally commutative.
- Identity matrices preserve a matrix during multiplication.
- Inverse matrices undo multiplication when an inverse exists.
- Matrix multiplication is central to neural networks and transformers.

## 14. Knowledge Check

1. What does the shape (3, 4) represent?
2. What is the shape of the transpose of a (3, 4) matrix?
3. What condition must hold for matrix multiplication?
4. What is the difference between `A * B` and `A @ B` in NumPy?
5. Is matrix multiplication commutative?
6. What is an identity matrix?
7. When does a matrix inverse exist?
8. Why are matrix multiplications important in neural networks?

## 15. Practical Exercise

Using NumPy:

1. Create two matrices of shape (2, 2).
2. Perform matrix addition and subtraction.
3. Perform scalar multiplication.
4. Perform element-wise multiplication.
5. Calculate the transpose.
6. Perform matrix multiplication.
7. Create an identity matrix.
8. Calculate the determinant.
9. Calculate the inverse of an invertible matrix.
10. Verify that multiplying a matrix by its inverse produces an identity matrix.

**Completion criteria:** Understand matrix operations, calculate matrix multiplication manually, identify dimension compatibility and implement these operations using NumPy.