import numpy as np
from alayalite.engine import AlayaLiteEngine
from alayalite.config import DB_PATH, VECTOR_DIM
from alayalite.eval.metrics import time_function, recall_at_k


def run_latency_benchmark(context_size, queries=50, topk=16):
    engine = AlayaLiteEngine(DB_PATH)

    # ingest tokens
    for i in range(context_size):
        vec = np.random.rand(VECTOR_DIM).astype(np.float32)
        engine.ingest(i, 0, i, vec, vec)

    latencies = []

    for _ in range(queries):
        q = np.random.rand(VECTOR_DIM).astype(np.float32)
        out = engine.query(q, 0, topk)
        latencies.append(out["latency_ms"])

    return sum(latencies) / len(latencies)
