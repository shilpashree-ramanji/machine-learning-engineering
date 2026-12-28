# Lesson 01 — Scalars, Vectors, Matrices and Tensors

## 1. Introduction

Linear algebra is a branch of mathematics that studies vectors, matrices, tensors and linear transformations.

It is fundamental to machine learning and deep learning because data, model parameters, embeddings and neural network computations are represented using numerical structures.

Examples:

- Customer features are represented as vectors.
- Datasets are represented as matrices.
- Word embeddings are represented as vectors.
- Image batches are represented as tensors.
- Neural network weights are represented as matrices and tensors.

## 2. Scalars

A scalar is a single numerical value.

It has magnitude but no direction.

Examples:

- Age = 28
- Temperature = 32.5
- Learning rate = 0.001
- Model accuracy = 0.94

Mathematical representation:

\[
a = 5
\]

Python:

```python
age = 28
learning_rate = 0.001
accuracy = 0.94
```

In machine learning, scalars represent individual measurements, hyperparameters, loss values and evaluation metrics.

## 3. Vectors

A vector is an ordered collection of numerical values.

Mathematical representation:

\[
\mathbf{x} =
\begin{bmatrix}
x_1\\
x_2\\
x_3
\end{bmatrix}
=
\begin{bmatrix}
28\\
65000\\
5
\end{bmatrix}
\]

Example: A customer represented by three features:

- Age = 28
- Monthly salary = 65,000
- Experience = 5 years

This vector contains three components and has three dimensions.

A vector can represent:

- A machine learning data point.
- A feature representation.
- A word or sentence embedding.
- A direction in a mathematical space.

### Row vectors and column vectors

A row vector:

\[
\mathbf{x} = \begin{bmatrix}1 & 2 & 3\end{bmatrix}
\]

A column vector:

\[
\mathbf{x} =
\begin{bmatrix}
1\\2\\3
\end{bmatrix}
\]

Their orientations differ. In matrix operations, this distinction matters.

## 4. Matrices

A matrix is a rectangular arrangement of numbers organized into rows and columns.

Example:

\[
X =
\begin{bmatrix}
28 & 65000 & 5\\
35 & 80000 & 10\\
24 & 45000 & 2
\end{bmatrix}
\]

This matrix represents three customers and three features.

- Rows represent observations or samples.
- Columns represent features.
- Number of rows = 3.
- Number of columns = 3.
- Shape = (3, 3).

General representation:

\[
X \in \mathbb{R}^{m \times n}
\]

Where:

- \(m\) = number of samples.
- \(n\) = number of features.

A dataset is commonly represented as a matrix in traditional machine learning.

## 5. Tensors

A tensor is a generalized numerical structure that can have zero or more dimensions.

Scalars, vectors and matrices are special cases of tensors.

| Structure | Dimensions | Example shape |
|---|---:|---|
| Scalar | 0D | `()` |
| Vector | 1D | `(3,)` |
| Matrix | 2D | `(3, 3)` |
| 3D tensor | 3D | `(2, 3, 4)` |
| 4D tensor | 4D | `(2, 3, 4, 5)` |

### Real-world AI applications

**Image processing**

An RGB image can be represented as:

\[
(H, W, C)
\]

Where:

- H = image height.
- W = image width.
- C = number of channels (typically 3 for RGB).

A batch of images can be represented as:

\[
(B, H, W, C)
\]

**Natural Language Processing**

A batch of token embeddings can be represented as:

\[
(B, S, E)
\]

Where:

- B = batch size.
- S = sequence length.
- E = embedding dimension.

For example, a batch containing 32 sequences, each with 100 tokens and 768 embedding dimensions, has shape:

\[
(32, 100, 768)
\]

This type of tensor representation is common in transformer architectures.

## 6. Dimensions, axes and shapes

These terms must not be confused.

**Dimensions (ndim):** The number of axes in an array.

**Shape:** The number of elements along each axis.

**Axis:** A particular direction or dimension of an array.

Example:

```python
import numpy as np

vector = np.array([10, 20, 30])

matrix = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print(vector.ndim)   # 1
print(vector.shape)  # (3,)

print(matrix.ndim)   # 2
print(matrix.shape)  # (2, 3)
```

A vector with 100 elements is still one-dimensional.

## 7. NumPy representation

NumPy provides the `ndarray` structure to represent numerical arrays.

```python
import numpy as np

# Scalar
scalar = np.array(5)

# Vector
vector = np.array([10, 20, 30])

# Matrix
matrix = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

# 3D tensor
tensor = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

for name, value in [
    ("Scalar", scalar),
    ("Vector", vector),
    ("Matrix", matrix),
    ("Tensor", tensor)
]:
    print(f"{name}:")
    print("Shape:", value.shape)
    print("Dimensions:", value.ndim)
    print("Data type:", value.dtype)
    print()
```

Useful NumPy properties:

| Property | Purpose |
|---|---|
| `ndim` | Number of dimensions |
| `shape` | Shape of the array |
| `size` | Total number of elements |
| `dtype` | Data type of elements |

## 8. Why this matters in machine learning

Understanding shapes is essential when:

1. Preparing datasets for training.
2. Building feature matrices.
3. Passing batches into ML models.
4. Working with neural network layers.
5. Processing image and text data.
6. Creating and comparing embeddings.
7. Debugging dimension mismatch errors.

For example, a dense neural network layer commonly receives a matrix of shape `(batch_size, input_features)`.

If the layer expects 10 features but receives 12, the matrix dimensions will not match the expected input.

## 9. Key takeaways

- A scalar is a single numerical value.
- A vector is an ordered collection of values.
- A matrix is a two-dimensional numerical structure.
- A tensor generalizes these structures to arbitrary dimensions.
- Shape describes the size along each axis.
- `ndim` describes the number of dimensions.
- NumPy arrays are essential for numerical computing in Python.
- Understanding shapes is critical for ML and deep learning.

## 10. Knowledge check

1. What is the difference between a scalar and a vector?
2. What is the shape of a matrix with 5 rows and 3 columns?
3. Is a vector with 1,000 elements one-dimensional or two-dimensional?
4. What does `ndim` represent in NumPy?
5. What is the shape of a batch of 64 RGB images, each with dimensions 224 × 224, using channels-last layout?
6. How are embeddings represented in NLP?
7. Why are tensors important in deep learning?

## 11. Practical exercise

Using NumPy:

1. Create a scalar with value 100.
2. Create a vector containing five numbers.
3. Create a matrix with three rows and four columns.
4. Create a 3D tensor.
5. Print the shape, dimensions and total number of elements for each.
6. Create a simulated batch of 10 RGB images of size 32 × 32.
7. Verify that its shape is `(10, 32, 32, 3)`.

**Completion criteria:** Be able to explain the difference between scalars, vectors, matrices and tensors, and confidently identify the shape and dimensionality of NumPy arrays.