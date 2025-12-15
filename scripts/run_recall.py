import numpy as np
from alayalite.engine import AlayaLiteEngine
from alayalite.config import DB_PATH, VECTOR_DIM
from alayalite.optimizer import QueryPlan


def recall_at_k(gt_ids, approx_ids, k):
    return len(set(gt_ids[:k]) & set(approx_ids[:k])) / k


engine = AlayaLiteEngine(DB_PATH)

N = 50000
topk = 16

keys = []

# Ingest tokens
for i in range(N):
    vec = np.random.rand(VECTOR_DIM).astype(np.float32)
    engine.ingest(i, 0, i, vec, vec)
    keys.append(vec)

query = np.random.rand(VECTOR_DIM).astype(np.float32)

# ---------- EXACT GROUND TRUTH ----------
# Compute exact similarity for ALL tokens
scores = []
for tid, key in enumerate(keys):
    if tid % 5000 == 0:
        print(f"Scoring token {tid}/{N}")
    score = float(np.dot(query, key))
    scores.append((tid, score))

# Sort by similarity (descending)
scores.sort(key=lambda x: x[1], reverse=True)

exact_ids = [tid for tid, _ in scores[:topk]]

# ---------- ANN ----------
ann_out = engine.query(query, 0, topk=topk, force_plan=QueryPlan.ANN)
ann_ids = [tid for tid, _, _ in ann_out["results"]]

# ---------- HYBRID ----------
hyb_out = engine.query(query, 0, topk=topk, force_plan=QueryPlan.HYBRID)
hyb_ids = [tid for tid, _, _ in hyb_out["results"]]

print("Recall@k results:")
print(f"  ANN:    {recall_at_k(exact_ids, ann_ids, topk):.2f}")
print(f"  HYBRID: {recall_at_k(exact_ids, hyb_ids, topk):.2f}")
