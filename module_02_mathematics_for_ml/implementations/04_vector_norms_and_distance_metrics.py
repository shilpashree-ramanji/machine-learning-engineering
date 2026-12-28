import numpy as np

a = np.array([3, -4, 5])
b = np.array([2, 3, 7])

print("Vector A:", a)
print("Vector B:", b)

print("\nL0 Pseudo-norm:")
print(np.count_nonzero(a))

print("\nL1 Norm:")
print(np.linalg.norm(a, ord=1))

print("\nL2 Norm:")
print(np.linalg.norm(a, ord=2))

print("\nEuclidean Distance:")
print(np.linalg.norm(a - b))

print("\nManhattan Distance:")
print(np.sum(np.abs(a - b)))

p = 3

print("\nMinkowski Distance (p=3):")
print(np.sum(np.abs(a - b) ** p) ** (1 / p))

print("\nChebyshev Distance:")
print(np.max(np.abs(a - b)))

print("\nL2 Normalized Vector A:")
normalized_a = a / np.linalg.norm(a)
print(normalized_a)

print("\nL2 Normalized Vector B:")
normalized_b = b / np.linalg.norm(b)
print(normalized_b)

print("\nNormalized Vector A Magnitude:")
print(np.linalg.norm(normalized_a))

print("\nNormalized Vector B Magnitude:")
print(np.linalg.norm(normalized_b))

assert np.count_nonzero(a) == 3
assert np.isclose(np.linalg.norm(np.array([3, 4])), 5)
assert np.isclose(np.linalg.norm(normalized_a), 1.0)
assert np.isclose(np.linalg.norm(normalized_b), 1.0)
assert np.isclose(np.sum(np.abs(a - b)), 6)
assert np.isclose(np.max(np.abs(a - b)), 2)