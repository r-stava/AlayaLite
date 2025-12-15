import numpy as np
from alayalite.storage_sqlite import KVStore
from alayalite.config import DB_PATH, VECTOR_DIM

print("Testing KVStore...")

store = KVStore(DB_PATH)

# Insert fake tokens
for i in range(5):
    key = np.random.rand(VECTOR_DIM).astype(np.float32)
    value = np.random.rand(VECTOR_DIM).astype(np.float32)

    store.put_kv(
        token_id=i,
        layer=0,
        position=i,
        key=key,
        value=value,
        doc_id="doc1",
        session_id="sess1",
        text_span=f"token_{i}"
    )

print("Inserted tokens.")

# Fetch exact
results = store.get_kv_exact(
    token_ids=[1, 3],
    layer=0,
    dim=VECTOR_DIM
)

print("Fetched KV pairs:")
for tid, k, v in results:
    print(f"Token {tid}, K norm={np.linalg.norm(k):.3f}, V norm={np.linalg.norm(v):.3f}")
