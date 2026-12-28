import numpy as np


def cosine_similarity(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")

    return np.dot(a, b) / (norm_a * norm_b)


def cosine_distance(a, b):
    return 1 - cosine_similarity(a, b)


def normalize_vector(a):
    norm = np.linalg.norm(a)

    if norm == 0:
        raise ValueError("Cannot normalize a zero vector")

    return a / norm


same_direction_a = np.array([1, 2])
same_direction_b = np.array([2, 4])

orthogonal_a = np.array([1, 0])
orthogonal_b = np.array([0, 1])

opposite_a = np.array([1, 2])
opposite_b = np.array([-1, -2])

print("Same Direction Similarity:")
print(cosine_similarity(same_direction_a, same_direction_b))

print("\nOrthogonal Vectors Similarity:")
print(cosine_similarity(orthogonal_a, orthogonal_b))

print("\nOpposite Direction Similarity:")
print(cosine_similarity(opposite_a, opposite_b))

print("\nCosine Distance:")
print(cosine_distance(same_direction_a, same_direction_b))

vector = np.array([3, 4])

normalized_vector = normalize_vector(vector)

print("\nOriginal Vector:")
print(vector)

print("\nNormalized Vector:")
print(normalized_vector)

print("\nNormalized Vector Magnitude:")
print(np.linalg.norm(normalized_vector))

a = np.array([0.5, 0.2, 0.8])
b = np.array([0.3, 0.7, 0.6])

normalized_a = normalize_vector(a)
normalized_b = normalize_vector(b)

print("\nDot Product of Normalized Vectors:")
print(np.dot(normalized_a, normalized_b))

print("\nCosine Similarity:")
print(cosine_similarity(a, b))

query_embedding = np.array([0.8, 0.2, 0.5])

document_embeddings = np.array([
    [0.7, 0.3, 0.6],
    [0.1, 0.9, 0.2],
    [0.9, 0.1, 0.4]
])

similarities = np.array([
    cosine_similarity(query_embedding, document)
    for document in document_embeddings
])

print("\nQuery Embedding:")
print(query_embedding)

print("\nDocument Similarity Scores:")
for index, score in enumerate(similarities):
    print(f"Document {index + 1}: {score:.4f}")

best_match = np.argmax(similarities)

print("\nMost Relevant Document:")
print(f"Document {best_match + 1}")

assert np.isclose(cosine_similarity(same_direction_a, same_direction_b), 1.0)
assert np.isclose(cosine_similarity(orthogonal_a, orthogonal_b), 0.0)
assert np.isclose(cosine_similarity(opposite_a, opposite_b), -1.0)
assert np.isclose(np.linalg.norm(normalized_vector), 1.0)
assert np.allclose(
    np.dot(normalized_a, normalized_b),
    cosine_similarity(a, b)
)