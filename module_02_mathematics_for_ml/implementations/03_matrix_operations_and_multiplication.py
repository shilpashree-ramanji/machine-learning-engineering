import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

print("Matrix A:\n", A)
print("\nMatrix B:\n", B)

print("\nShape of A:", A.shape)
print("Shape of B:", B.shape)

print("\nMatrix Addition:\n", A + B)

print("\nMatrix Subtraction:\n", A - B)

print("\nScalar Multiplication:\n", A * 3)

print("\nElement-wise Multiplication:\n", A * B)

print("\nMatrix Transpose:\n", A.T)

print("\nMatrix Multiplication using @:\n", A @ B)

print("\nMatrix Multiplication using np.matmul():\n", np.matmul(A, B))

print("\nIdentity Matrix:\n", np.eye(2))

print("\nDeterminant of A:", np.linalg.det(A))

print("\nInverse of A:\n", np.linalg.inv(A))

print("\nA multiplied by its inverse:\n", A @ np.linalg.inv(A))

C = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12]
])

D = np.array([
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8]
])

print("\nMatrix C Shape:", C.shape)
print("Matrix D Shape:", D.shape)

print("\nRectangular Matrix Multiplication:\n", C @ D)

assert (A + B).shape == (2, 2)
assert (A @ B).shape == (2, 2)
assert A.T.shape == (2, 2)
assert (C @ D).shape == (3, 2)
assert np.allclose(A @ np.linalg.inv(A), np.eye(2))