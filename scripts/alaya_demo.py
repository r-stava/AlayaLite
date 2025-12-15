import argparse
import numpy as np

from alayalite.engine import AlayaLiteEngine
from alayalite.config import DB_PATH, VECTOR_DIM


def main():
    parser = argparse.ArgumentParser(
        description="AlayaLite CLI Demo — KV Retrieval for Long-Context LLM Inference"
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=10000,
        help="Number of tokens to ingest (context length)"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of simulated retrieval steps"
    )

    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Latency budget in milliseconds (optional)"
    )

    args = parser.parse_args()

    print("=" * 60)
    print(" AlayaLite Demo — Long-Context KV Retrieval")
    print("=" * 60)

    # ---------------- Initialize engine ----------------
    print(f"\n[1] Initializing engine")
    engine = AlayaLiteEngine(DB_PATH)

    # ---------------- Ingest tokens ----------------
    print(f"[2] Ingesting {args.tokens} tokens...")
    for i in range(args.tokens):
        v = np.random.rand(VECTOR_DIM).astype(np.float32)
        engine.ingest(i, 0, i, v, v)

    print(f"    ✔ Ingested {args.tokens} tokens")

    print("\n[3] Running retrieval demo\n")

    # ---------------- Run retrieval steps ----------------
    for step in range(args.steps):
        q = np.random.rand(VECTOR_DIM).astype(np.float32)

        out = engine.query(
            query_vec=q,
            layer=0,
            topk=16,
            latency_budget_ms=args.budget
        )

        print(
            f"Step {step}: "
            f"plan={out['plan']['plan']}, "
            f"reason={out['plan'].get('reason','')}, "
            f"latency={out['latency_ms']:.2f} ms, "
            f"KV={out['num_results']}"
        )

    print("\n[4] Demo complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
