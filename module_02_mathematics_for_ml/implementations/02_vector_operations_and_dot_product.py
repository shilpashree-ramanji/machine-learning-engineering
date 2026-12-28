import numpy as np

a = np.array([2, 3, 4])
b = np.array([1, 5, 2])

print("Vector A:", a)
print("Vector B:", b)

print("\nVector Addition:")
print(np.add(a, b))

print("\nVector Subtraction:")
print(np.subtract(a, b))

print("\nScalar Multiplication:")
print(a * 3)

print("\nElement-wise Multiplication:")
print(a * b)

print("\nDot Product using np.dot():")
print(np.dot(a, b))

print("\nDot Product using @:")
print(a @ b)

print("\nMagnitude of Vector A:")
print(np.linalg.norm(a))

print("\nMagnitude of Vector B:")
print(np.linalg.norm(b))

print("\nDot Product using Geometric Formula:")
cos_theta = np.dot(a, b) / (
    np.linalg.norm(a) * np.linalg.norm(b)
)
print(cos_theta)

angle = np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))
print("\nAngle between vectors:", angle)

assert np.dot(a, b) == a @ b
assert np.array_equal(a + b, np.array([3, 8, 6]))
assert np.array_equal(a - b, np.array([1, -2, 2]))
assert np.array_equal(a * b, np.array([2, 15, 8]))