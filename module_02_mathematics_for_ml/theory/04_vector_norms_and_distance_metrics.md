# Lesson 04 — Vector Norms and Distance Metrics

## 1. Introduction

Vector norms and distance metrics are mathematical tools used to measure magnitude and distance.

They are important in machine learning, deep learning, clustering, classification, regularization and embedding-based retrieval.

A vector norm measures the magnitude of a vector.

A distance metric measures the separation between two vectors.

## 2. L0 Pseudo-norm

L0 counts the number of non-zero elements in a vector.

\[
\|A\|_0=\text{Number of non-zero elements}
\]

Example:

\[
A=[3,0,4,0,5]
\]

\[
\|A\|_0=3
\]

L0 is technically a pseudo-norm or sparsity measure rather than a mathematical norm.

Application:
- Sparsity measurement.
- Feature selection.
- Sparse representations.

## 3. L1 Norm

L1 calculates the sum of absolute values of vector elements.

\[
\|A\|_1=\sum_{i=1}^{n}|a_i|
\]

Example:

\[
A=[3,-4,5]
\]

\[
\|A\|_1=3+4+5=12
\]

Applications:
- L1 regularization.
- Lasso regression.
- Sparse feature selection.

## 4. L2 Norm

L2 calculates the square root of the sum of squared vector elements.

\[
\|A\|_2=\sqrt{\sum_{i=1}^{n}a_i^2}
\]

Example:

\[
A=[3,4]
\]

\[
\|A\|_2=\sqrt{3^2+4^2}=5
\]

Applications:
- L2 regularization.
- Ridge regression.
- Vector normalization.
- Embedding magnitude calculations.

## 5. Distance Metrics

### Euclidean Distance

Euclidean distance measures the straight-line distance between two points.

\[
d(A,B)=\sqrt{\sum_{i=1}^{n}(a_i-b_i)^2}
\]

Example:

\[
A=[2,3],\quad B=[5,7]
\]

\[
d(A,B)=\sqrt{(5-2)^2+(7-3)^2}
\]

\[
d(A,B)=5
\]

Applications:
- KNN.
- K-means clustering.
- Geometric distance calculations.

### Manhattan Distance

Manhattan distance calculates the sum of absolute differences between corresponding coordinates.

\[
d(A,B)=\sum_{i=1}^{n}|a_i-b_i|
\]

Example:

\[
A=[2,3],\quad B=[5,7]
\]

\[
d(A,B)=|5-2|+|7-3|=7
\]

Applications:
- KNN.
- Grid-based distance calculations.
- High-dimensional feature comparisons.

### Minkowski Distance

Minkowski distance generalizes Manhattan and Euclidean distance.

\[
d(A,B)=
\left(\sum_{i=1}^{n}|a_i-b_i|^p\right)^{1/p}
\]

Where p is the order of the distance.

- p = 1: Manhattan distance.
- p = 2: Euclidean distance.

### Chebyshev Distance

Chebyshev distance measures the maximum absolute difference across dimensions.

\[
d(A,B)=\max_i|a_i-b_i|
\]

Example:

\[
A=[2,3],\quad B=[5,7]
\]

\[
d(A,B)=\max(3,4)=4
\]

## 6. Norms vs Distance Metrics

| Norm | Distance |
|---|---|
| Measures vector magnitude | Measures separation between vectors |
| Operates on one vector | Operates on two vectors |
| Example: L1 and L2 | Example: Euclidean and Manhattan |

For any norm, a corresponding distance can be defined:

\[
d(A,B)=\|A-B\|
\]

## 7. Applications in Machine Learning

### KNN

K-Nearest Neighbors identifies the closest training examples to a new observation using a distance metric.

### K-means

K-means commonly uses Euclidean distance to assign observations to clusters.

### L1 Regularization

L1 regularization adds a penalty based on the absolute values of model coefficients.

\[
Loss=OriginalLoss+\lambda\sum_i|w_i|
\]

It can encourage some coefficients to become zero.

### L2 Regularization

L2 regularization adds a penalty based on squared model coefficients.

\[
Loss=OriginalLoss+\lambda\sum_iw_i^2
\]

It discourages excessively large weights.

### Embedding Systems

Embedding vectors can be normalized using L2 normalization.

Distance and similarity calculations help retrieval systems compare vector representations.

## 8. NumPy Implementation

| Operation | NumPy |
|---|---|
| L0 count | `np.count_nonzero(a)` |
| L1 norm | `np.linalg.norm(a, ord=1)` |
| L2 norm | `np.linalg.norm(a, ord=2)` |
| Euclidean distance | `np.linalg.norm(a - b)` |
| Manhattan distance | `np.sum(np.abs(a - b))` |
| Chebyshev distance | `np.max(np.abs(a - b))` |

Minkowski distance can be implemented using the general formula.

## 9. Key Takeaways

- Norms measure vector magnitude.
- L0 counts non-zero elements.
- L1 sums absolute values.
- L2 calculates Euclidean magnitude.
- Distance metrics measure separation between vectors.
- Euclidean distance measures straight-line distance.
- Manhattan distance sums coordinate differences.
- Minkowski generalizes several distance metrics.
- Chebyshev measures the maximum coordinate difference.
- Norms and distance metrics are important in ML regularization, clustering and retrieval.

## 10. Knowledge Check

1. What is the difference between a norm and a distance metric?
2. Calculate the L1 norm of [3, -4, 5].
3. Calculate the L2 norm of [3, 4].
4. What does L0 measure?
5. What is the difference between Manhattan and Euclidean distance?
6. Which Minkowski parameter gives Euclidean distance?
7. What is the purpose of L1 regularization?
8. Where are distance metrics used in machine learning?

## 11. Practical Exercise

Using NumPy:

1. Create two vectors.
2. Calculate their L0, L1 and L2 norms.
3. Calculate Euclidean distance.
4. Calculate Manhattan distance.
5. Calculate Minkowski distance with p = 3.
6. Calculate Chebyshev distance.
7. Compare the results with manual calculations.
8. Normalize a vector using its L2 norm.

**Completion criteria:** Understand the difference between vector magnitude and distance, calculate common norms and implement distance metrics using NumPy.