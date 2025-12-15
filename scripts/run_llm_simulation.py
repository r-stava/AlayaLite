import numpy as np
from alayalite.engine import AlayaLiteEngine
from alayalite.mock_llm import MockLLM
from alayalite.config import DB_PATH, VECTOR_DIM

print("Initializing engine...")
engine = AlayaLiteEngine(DB_PATH)

# Ingest tokens (simulate long context)
N = 10000
for i in range(N):
    vec = np.random.rand(VECTOR_DIM).astype(np.float32)
    engine.ingest(i, 0, i, vec, vec)

print(f"Ingested {N} tokens.")

llm = MockLLM(engine)

print("\nSimulating token generation...\n")

for step in range(5):
    out = llm.generate_token(context_len=N)
    print(
        f"Step {step}: "
        f"plan={out['retrieval_plan']}, "
        f"retrieval={out['retrieval_latency_ms']:.2f} ms, "
        f"attention={out['attention_latency_ms']:.2f} ms, "
        f"KV={out['num_kv']}"
    )
