import numpy as np

scalar = np.array(100)

vector = np.array([10, 20, 30, 40, 50])

matrix = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12]
])

tensor_3d = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

image_batch = np.random.rand(10, 32, 32, 3)

arrays = {
    "Scalar": scalar,
    "Vector": vector,
    "Matrix": matrix,
    "3D Tensor": tensor_3d,
    "Image Batch": image_batch
}

for name, array in arrays.items():
    print(f"\n{name}")
    print("Values:\n", array)
    print("Shape:", array.shape)
    print("Dimensions:", array.ndim)
    print("Total Elements:", array.size)
    print("Data Type:", array.dtype)

assert scalar.ndim == 0
assert vector.shape == (5,)
assert matrix.shape == (3, 4)
assert tensor_3d.shape == (2, 2, 2)
assert image_batch.shape == (10, 32, 32, 3)