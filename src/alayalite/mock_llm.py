import numpy as np
import time
from alayalite.config import VECTOR_DIM


class MockLLM:
    """
    A lightweight simulation of LLM inference.
    Focuses on KV retrieval + attention cost, not text quality.
    """

    def __init__(self, engine):
        self.engine = engine

    def generate_token(self, context_len: int, layer: int = 0):
        """
        Simulate generating one token.
        """

        # Step 1: generate query vector (as LLM would)
        query_vec = np.random.rand(VECTOR_DIM).astype(np.float32)

        # Step 2: retrieve KV cache
        retrieval_out = self.engine.query(
            query_vec=query_vec,
            layer=layer,
            topk=16
        )

        # Step 3: simulate attention computation cost
        attention_start = time.time()
        self._simulate_attention(retrieval_out["results"])
        attention_ms = (time.time() - attention_start) * 1000

        return {
            "retrieval_plan": retrieval_out["plan"]["plan"],
            "retrieval_latency_ms": retrieval_out["latency_ms"],
            "attention_latency_ms": attention_ms,
            "num_kv": retrieval_out["num_results"]
        }

    def _simulate_attention(self, kv_pairs):
        """
        Fake attention computation proportional to number of KV pairs.
        """
        cost = 0.0
        for _, k, v in kv_pairs:
            cost += np.dot(k, v)
        return cost
