import numpy as np
from alayalite.index_faiss import FaissIndex
from alayalite.config import VECTOR_DIM

print("Testing FAISS index...")

index = FaissIndex(VECTOR_DIM)

# fake token vectors
token_ids = np.arange(10)
vectors = np.random.rand(10, VECTOR_DIM).astype(np.float32)

index.add(vectors, token_ids)

query = np.random.rand(1, VECTOR_DIM).astype(np.float32)
ids, scores = index.search(query, topk=3)

print("Top-3 token IDs:", ids)
print("Scores:", scores)
