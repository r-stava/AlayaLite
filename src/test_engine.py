import numpy as np
from alayalite.engine import AlayaLiteEngine
from alayalite.config import DB_PATH, VECTOR_DIM

print("Testing AlayaLite Engine...")

engine = AlayaLiteEngine(DB_PATH)

# Ingest fake tokens
for i in range(10000):
    key = np.random.rand(VECTOR_DIM).astype(np.float32)
    value = np.random.rand(VECTOR_DIM).astype(np.float32)

    engine.ingest(
        token_id=i,
        layer=0,
        position=i,
        key=key,
        value=value,
        doc_id="doc1"
    )

print("Ingested tokens.")

query = np.random.rand(VECTOR_DIM).astype(np.float32)

out = engine.query(query_vec=query, layer=0, topk=16)

print("Query plan:", out["plan"])
print("Latency (ms):", round(out["latency_ms"], 2))
print("Results returned:", out["num_results"])
