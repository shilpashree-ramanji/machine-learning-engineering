# Lesson 05 — Cosine Similarity and Orthogonality

## 1. Introduction

Cosine similarity measures the directional similarity between two vectors.

It is widely used in:

- Semantic search
- Text embeddings
- RAG retrieval
- Recommendation systems
- Document similarity
- Clustering

Orthogonality describes the relationship between vectors that are perpendicular to each other.

## 2. Cosine Similarity

Cosine similarity calculates the cosine of the angle between two vectors.

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|_2\|B\|_2}
\]

Where:

- A and B are vectors.
- A · B is their dot product.
- ||A|| and ||B|| are their L2 magnitudes.

The result ranges from -1 to +1 for non-zero vectors.

### Interpretation

| Value | Meaning |
|---|---|
| +1 | Same direction |
| 0 | Perpendicular |
| -1 | Opposite direction |

### Example

\[
A=[1,2]
\]

\[
B=[2,4]
\]

Dot product:

\[
A\cdot B=(1\times2)+(2\times4)=10
\]

Magnitudes:

\[
\|A\|=\sqrt{1^2+2^2}=\sqrt{5}
\]

\[
\|B\|=\sqrt{2^2+4^2}=\sqrt{20}
\]

Cosine similarity:

\[
\frac{10}{\sqrt{5}\sqrt{20}}=1
\]

The vectors point in the same direction.

## 3. Cosine Distance

Cosine distance is defined as:

\[
d_{\cos}(A,B)=1-\text{Cosine Similarity}(A,B)
\]

For example:

If cosine similarity = 0.8:

\[
d_{\cos}=1-0.8=0.2
\]

Lower cosine distance indicates greater directional similarity.

## 4. Orthogonality

Two non-zero vectors are orthogonal when they are perpendicular.

Their dot product equals zero.

\[
A\cdot B=0
\]

Example:

\[
A=[1,0]
\]

\[
B=[0,1]
\]

\[
A\cdot B=0
\]

The angle between them is 90 degrees.

Orthogonality is important in projections, coordinate systems and mathematical transformations.

## 5. Vector Normalization

Normalization scales a vector to have unit magnitude.

L2 normalization:

\[
A_{\text{normalized}}=
\frac{A}{\|A\|_2}
\]

Example:

\[
A=[3,4]
\]

\[
\|A\|_2=5
\]

\[
A_{\text{normalized}}=[0.6,0.8]
\]

The normalized vector has magnitude 1.

### Relationship Between Normalization and Cosine Similarity

For two non-zero L2-normalized vectors:

\[
A\cdot B=\text{Cosine Similarity}(A,B)
\]

This is useful for efficient vector similarity calculations.

## 6. Dot Product vs Cosine Similarity

| Dot Product | Cosine Similarity |
|---|---|
| Includes vector magnitude | Measures directional alignment |
| Can produce any real value | Ranges from -1 to +1 |
| Depends on vector magnitude | Invariant to positive scaling |
| Used in neural network computations | Common in semantic retrieval |

## 7. Applications in Generative AI

Embedding models convert text into numerical vectors.

A query and a collection of documents can each be represented as embeddings.

A retrieval system compares their vector representations to identify relevant documents.

Cosine similarity is one commonly used retrieval metric.

### RAG Retrieval Flow

1. Convert documents into chunks.
2. Generate embeddings for each chunk.
3. Store embeddings in a vector database.
4. Convert the user's query into an embedding.
5. Compare query and document embeddings.
6. Retrieve the most relevant chunks.
7. Pass retrieved context to the LLM.

Retrieval quality depends on the embedding model, chunking strategy, similarity metric and other retrieval configurations.

## 8. NumPy Operations

| Operation | NumPy |
|---|---|
| Dot product | `np.dot(a, b)` |
| Vector magnitude | `np.linalg.norm(a)` |
| L2 normalization | `a / np.linalg.norm(a)` |
| Cosine similarity | `np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b))` |
| Cosine distance | `1 - cosine_similarity` |

Handle zero vectors separately because cosine similarity is undefined when either vector has zero magnitude.

## 9. Key Takeaways

- Cosine similarity measures directional similarity.
- Its range is -1 to +1 for non-zero vectors.
- Cosine distance is one minus cosine similarity.
- Orthogonal vectors have a dot product of zero.
- L2 normalization produces unit-length vectors.
- The dot product of normalized vectors equals cosine similarity.
- Cosine similarity is commonly used in embedding retrieval systems.

## 10. Knowledge Check

1. What does cosine similarity measure?
2. What does a cosine similarity of +1 indicate?
3. What does a cosine similarity of 0 indicate?
4. What is cosine distance?
5. What does orthogonality mean?
6. Why do we normalize vectors?
7. When does the dot product equal cosine similarity?
8. Why is cosine similarity useful in RAG?

## 11. Practical Exercise

Using NumPy:

1. Create two vectors pointing in the same direction.
2. Create two orthogonal vectors.
3. Create two vectors pointing in opposite directions.
4. Calculate cosine similarity for each pair.
5. Calculate cosine distance.
6. Normalize two vectors using L2 normalization.
7. Verify that the dot product of normalized vectors equals cosine similarity.
8. Simulate a query embedding and three document embeddings.
9. Calculate cosine similarity between the query and each document.
10. Identify the document with the highest similarity.

**Completion criteria:** Understand cosine similarity, cosine distance, orthogonality and normalization, and implement embedding comparisons using NumPy.