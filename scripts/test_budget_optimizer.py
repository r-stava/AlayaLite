import numpy as np
from alayalite.engine import AlayaLiteEngine
from alayalite.config import DB_PATH, VECTOR_DIM

engine = AlayaLiteEngine(DB_PATH)

# ingest enough tokens so ANN is ready
N = 10000
for i in range(N):
    v = np.random.rand(VECTOR_DIM).astype(np.float32)
    engine.ingest(i, 0, i, v, v)

q = np.random.rand(VECTOR_DIM).astype(np.float32)

budgets = [0.5, 2.0, 8.0, None]

for b in budgets:
    out = engine.query(q, 0, topk=16, latency_budget_ms=b)
    print(f"budget={b} -> plan={out['plan']}, latency={out['latency_ms']:.3f} ms")
