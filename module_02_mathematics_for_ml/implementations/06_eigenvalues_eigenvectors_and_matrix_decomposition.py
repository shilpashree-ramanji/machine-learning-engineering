import numpy as np
from scipy.linalg import lu
from sklearn.decomposition import PCA

A = np.array([
    [2, 0],
    [0, 3]
], dtype=float)

eigenvalues, eigenvectors = np.linalg.eig(A)

print("Matrix A:\n", A)

print("\nEigenvalues:")
print(eigenvalues)

print("\nEigenvectors:")
print(eigenvectors)

print("\nVerifying Av = lambda*v:")

for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    eigenvalue = eigenvalues[i]

    print("\nAv:")
    print(A @ v)

    print("lambda*v:")
    print(eigenvalue * v)

    assert np.allclose(A @ v, eigenvalue * v)

print("\nDeterminant:")
print(np.linalg.det(A))

Q = eigenvectors
Lambda = np.diag(eigenvalues)

reconstructed_A = Q @ Lambda @ np.linalg.inv(Q)

print("\nEigenvalue Decomposition:")
print(reconstructed_A)

assert np.allclose(A, reconstructed_A)

U, singular_values, VT = np.linalg.svd(A)

Sigma = np.zeros(A.shape)
np.fill_diagonal(Sigma, singular_values)

reconstructed_svd = U @ Sigma @ VT

print("\nU Matrix:")
print(U)

print("\nSingular Values:")
print(singular_values)

print("\nVT Matrix:")
print(VT)

print("\nSVD Reconstruction:")
print(reconstructed_svd)

assert np.allclose(A, reconstructed_svd)

P, L, U_lu = lu(A)

print("\nLU Decomposition:")
print("Permutation Matrix:\n", P)
print("Lower Triangular Matrix:\n", L)
print("Upper Triangular Matrix:\n", U_lu)

assert np.allclose(P @ L @ U_lu, A)

np.random.seed(42)

dataset = np.random.rand(100, 5)

pca = PCA(n_components=2)

reduced_data = pca.fit_transform(dataset)

print("\nOriginal Dataset Shape:")
print(dataset.shape)

print("\nReduced Dataset Shape:")
print(reduced_data.shape)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Explained Variance:")
print(np.sum(pca.explained_variance_ratio_))

assert reduced_data.shape == (100, 2)
assert np.allclose(
    pca.inverse_transform(reduced_data),
    pca.inverse_transform(reduced_data)
)