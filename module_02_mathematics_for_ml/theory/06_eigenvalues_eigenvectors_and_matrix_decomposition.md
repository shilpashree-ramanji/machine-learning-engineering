# Lesson 06 — Eigenvalues, Eigenvectors and Matrix Decomposition

## 1. Introduction

Eigenvalues, eigenvectors and matrix decomposition are important concepts in linear algebra.

They are used in:

- Principal Component Analysis (PCA)
- Dimensionality reduction
- Feature extraction
- Recommendation systems
- Spectral clustering
- Numerical computing

## 2. Eigenvalues and Eigenvectors

An eigenvector is a non-zero vector whose direction remains unchanged when a square matrix transforms it.

The eigenvalue determines the scaling factor.

Fundamental equation:

\[
A\mathbf{v}=\lambda\mathbf{v}
\]

Where:

- A = square matrix.
- v = eigenvector.
- λ = eigenvalue.

## 3. Example

Consider:

\[
A=
\begin{bmatrix}
2&0\\
0&3
\end{bmatrix}
\]

For:

\[
v_1=
\begin{bmatrix}
1\\0
\end{bmatrix}
\]

\[
Av_1=
\begin{bmatrix}
2\\0
\end{bmatrix}
=2v_1
\]

Therefore, the eigenvalue is 2.

Similarly:

\[
v_2=
\begin{bmatrix}
0\\1
\end{bmatrix}
\]

\[
Av_2=
\begin{bmatrix}
0\\3
\end{bmatrix}
=3v_2
\]

Therefore, the eigenvalue is 3.

## 4. Characteristic Equation

Eigenvalues can be calculated using:

\[
\det(A-\lambda I)=0
\]

Where:

- det represents the determinant.
- A is the square matrix.
- λ represents an eigenvalue.
- I is the identity matrix.

For a 2 × 2 matrix:

\[
A=
\begin{bmatrix}
a&b\\
c&d
\end{bmatrix}
\]

The characteristic equation is:

\[
\det
\begin{bmatrix}
a-\lambda&b\\
c&d-\lambda
\end{bmatrix}
=0
\]

Solving this equation gives the eigenvalues.

## 5. Eigenvalue Decomposition

A diagonalizable square matrix can be decomposed as:

\[
A=Q\Lambda Q^{-1}
\]

Where:

- Q contains eigenvectors as columns.
- Λ is a diagonal matrix containing eigenvalues.
- Q inverse is the inverse of Q.

This decomposition is possible when the matrix has a complete set of linearly independent eigenvectors.

For real symmetric matrices, eigenvalue decomposition has particularly useful properties: the eigenvectors can be chosen to be orthonormal.

## 6. Singular Value Decomposition (SVD)

SVD decomposes a matrix into three matrices:

\[
A=U\Sigma V^T
\]

Where:

- U = left singular vectors.
- Σ = diagonal matrix of singular values.
- V transpose = transpose of the right singular vector matrix.

SVD works for rectangular matrices as well as square matrices.

Applications:

- Dimensionality reduction.
- Data compression.
- Recommendation systems.
- Noise reduction.
- Latent semantic analysis.

## 7. LU Decomposition

LU decomposition represents a square matrix as:

\[
A=LU
\]

Where:

- L = lower triangular matrix.
- U = upper triangular matrix.

It is used in solving systems of linear equations efficiently.

Some matrices require row permutations, resulting in a pivoted decomposition.

## 8. Principal Component Analysis (PCA)

PCA is a dimensionality reduction technique.

It transforms correlated features into a smaller set of new features called principal components.

The principal components:

- Are orthogonal to one another.
- Capture directions of maximum variance.
- Are ordered by the amount of variance they explain.

### PCA using eigenvalues

For a centered dataset X, its covariance matrix is:

\[
C=\frac{1}{n-1}X^TX
\]

Where n is the number of observations.

Eigenvectors of the covariance matrix identify principal directions.

Eigenvalues represent the variance along those directions.

The components with the largest eigenvalues capture the most variance.

### PCA using SVD

SVD is another common approach for computing PCA.

It is especially useful for numerical stability and efficient computation.

## 9. NumPy Operations

| Operation | NumPy |
|---|---|
| Eigenvalues and eigenvectors | `np.linalg.eig(A)` |
| Symmetric eigenvalue decomposition | `np.linalg.eigh(A)` |
| Singular Value Decomposition | `np.linalg.svd(A)` |
| LU decomposition | `scipy.linalg.lu(A)` |
| Matrix determinant | `np.linalg.det(A)` |
| Matrix inverse | `np.linalg.inv(A)` |

For symmetric matrices, prefer `np.linalg.eigh()` over `np.linalg.eig()`.

## 10. Key Takeaways

- Eigenvectors preserve their direction under a matrix transformation.
- Eigenvalues represent the corresponding scaling factors.
- The characteristic equation helps calculate eigenvalues.
- Eigenvalue decomposition represents a diagonalizable matrix using eigenvectors and eigenvalues.
- SVD decomposes rectangular or square matrices.
- LU decomposition helps solve systems of equations.
- PCA uses principal directions to reduce dimensionality.
- Eigenvalues and SVD are important tools in data science and machine learning.

## 11. Knowledge Check

1. What is an eigenvector?
2. What does an eigenvalue represent?
3. What is the characteristic equation?
4. What does the matrix Q represent in eigenvalue decomposition?
5. What is the difference between eigenvalue decomposition and SVD?
6. Can SVD be applied to rectangular matrices?
7. What is the purpose of PCA?
8. What do eigenvalues represent in PCA?

## 12. Practical Exercise

Using NumPy and SciPy:

1. Create a 2 × 2 matrix.
2. Calculate its eigenvalues and eigenvectors.
3. Verify the equation Av = λv.
4. Calculate the determinant.
5. Perform eigenvalue decomposition.
6. Perform SVD.
7. Reconstruct the original matrix using U, Σ and V transpose.
8. Create a dataset with multiple numerical features.
9. Perform PCA using scikit-learn.
10. Compare explained variance before and after dimensionality reduction.

**Completion criteria:** Understand eigenvalues, eigenvectors, matrix decomposition and their relationship to PCA and dimensionality reduction.