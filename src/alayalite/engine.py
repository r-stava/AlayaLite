import numpy as np
import time

from alayalite.storage_sqlite import KVStore
from alayalite.index_faiss import FaissIndex
from alayalite.optimizer import QueryOptimizer, QueryPlan
from alayalite.config import VECTOR_DIM


class AlayaLiteEngine:
    def __init__(self, db_path: str):
        self.store = KVStore(db_path)
        self.index = FaissIndex(VECTOR_DIM)
        self.optimizer = QueryOptimizer()
        self.token_count = 0

    def ingest(
        self,
        token_id: int,
        layer: int,
        position: int,
        key: np.ndarray,
        value: np.ndarray,
        doc_id: str = None
    ):
        """
        Store KV pairs in SQLite and add key vectors to FAISS index.
        """
        self.store.put_kv(
            token_id=token_id,
            layer=layer,
            position=position,
            key=key,
            value=value,
            doc_id=doc_id
        )

        self.index.add(
            vectors=key.reshape(1, -1),
            token_ids=np.array([token_id])
        )

        self.token_count += 1

    def query(
        self,
        query_vec: np.ndarray,
        layer: int,
        topk: int = 16,
        force_plan: str = None,
        latency_budget_ms: float = None
    ):
        """
        Retrieve KV pairs using EXACT, ANN, or HYBRID strategy.

        HYBRID:
        1) ANN shortlist
        2) Exact KV fetch
        3) Exact similarity re-ranking

        Optimizer may tune ANN nprobe and shortlist size.
        """

        # ---------------- Choose plan ----------------
        if force_plan is not None:
            plan = {"plan": force_plan, "reason": "Forced"}
        else:
            plan = self.optimizer.choose_plan(
                context_len=self.token_count,
                topk=topk,
                latency_budget_ms=latency_budget_ms,
                ann_ready=self.index.is_ready()
            )

        ann_nprobe = int(plan.get("ann_nprobe", 2))
        shortlist_mult = int(plan.get("shortlist_mult", 5))

        start = time.time()

        # ---------------- EXACT ----------------
        if plan["plan"] == QueryPlan.EXACT:
            token_ids = list(range(self.token_count))
            results = self.store.get_kv_exact(
                token_ids=token_ids,
                layer=layer,
                dim=VECTOR_DIM
            )

        # ---------------- ANN ----------------
        elif plan["plan"] == QueryPlan.ANN:
            token_ids, _ = self.index.search(
                query_vectors=query_vec.reshape(1, -1),
                topk=topk,
                nprobe=ann_nprobe
            )

            results = self.store.get_kv_exact(
                token_ids=token_ids[0],
                layer=layer,
                dim=VECTOR_DIM
            )

        # ---------------- HYBRID ----------------
        else:
            # Step 1: ANN shortlist
            token_ids, _ = self.index.search(
                query_vectors=query_vec.reshape(1, -1),
                topk=topk * shortlist_mult,
                nprobe=ann_nprobe
            )

            # Step 2: exact KV fetch
            candidates = self.store.get_kv_exact(
                token_ids=token_ids[0],
                layer=layer,
                dim=VECTOR_DIM
            )

            # Step 3: exact re-ranking
            scored = []
            for tid, k, v in candidates:
                score = float(np.dot(query_vec, k))
                scored.append((tid, k, v, score))

            scored.sort(key=lambda x: x[3], reverse=True)

            # Step 4: select top-k
            results = [(tid, k, v) for tid, k, v, _ in scored[:topk]]

        latency_ms = (time.time() - start) * 1000

        return {
            "plan": plan,
            "latency_ms": latency_ms,
            "num_results": len(results),
            "results": results
        }
