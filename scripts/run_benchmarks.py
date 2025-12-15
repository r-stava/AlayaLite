import numpy as np
from alayalite.engine import AlayaLiteEngine
from alayalite.config import DB_PATH, VECTOR_DIM
from alayalite.optimizer import QueryPlan

sizes = [1000, 5000, 10000]
plans = [QueryPlan.EXACT, QueryPlan.ANN, QueryPlan.HYBRID]

for n in sizes:
    print(f"\nContext size {n}")
    engine = AlayaLiteEngine(DB_PATH)

    for i in range(n):
        vec = np.random.rand(VECTOR_DIM).astype(np.float32)
        engine.ingest(i, 0, i, vec, vec)

    # warm-up
    q = np.random.rand(VECTOR_DIM).astype(np.float32)
    engine.query(q, 0, force_plan=QueryPlan.HYBRID)

    for plan in plans:
        latencies = []
        for _ in range(20):
            out = engine.query(q, 0, force_plan=plan)
            latencies.append(out["latency_ms"])
        avg = sum(latencies) / len(latencies)
        print(f"  {plan}: avg latency = {avg:.3f} ms")
