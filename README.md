# AlayaLite: KV Retrieval Engine for Long-Context LLM Inference

AlayaLite is a lightweight, systems-oriented prototype inspired by **AlayaDB**, designed to explore efficient key–value (KV) retrieval for long-context Large Language Model (LLM) inference.

This project was developed as part of a **graduate-level Database Management Systems course** and focuses on the **data layer challenges** of modern LLM inference rather than model training or text generation.

---

##  Motivation

Modern LLMs increasingly operate on very long contexts (10k–100k tokens).  
However, naïve attention over the full context leads to **prohibitive latency and memory costs**.

AlayaLite explores how database-style techniques—**approximate indexing, hybrid execution, and cost-based optimization**—can be applied to the KV cache used during LLM inference.

---

##  Core Ideas

AlayaLite implements and evaluates three KV retrieval strategies:

- **EXACT** — Full KV scan (baseline, high latency)
- **ANN** — Approximate nearest neighbor retrieval using FAISS
- **HYBRID** — ANN shortlist followed by exact re-ranking

A **budget-aware optimizer** dynamically selects strategies and tuning parameters (e.g., ANN probing depth) based on context size and latency constraints.

---

##  System Architecture

- **KV Storage:** SQLite-based exact KV store
- **ANN Index:** FAISS IVF index for approximate retrieval
- **Optimizer:** Rule-based + budget-aware query planner
- **Engine:** Unified execution layer supporting EXACT / ANN / HYBRID
- **LLM Simulation:** Mock inference loop modeling KV access during generation
- **CLI Demo:** One-command showcase of system behavior

---

##  Evaluation Highlights

- **Latency vs Context Size:**  
  EXACT retrieval scales linearly, while ANN and HYBRID remain near-constant.

- **Recall@k Analysis:**  
  Demonstrates both success and failure regimes of ANN and HYBRID retrieval under different index training conditions.

- **Adaptive Optimization:**  
  Retrieval plans and ANN effort dynamically adapt to latency budgets.

---

##  CLI Demo

Run the end-to-end demo:

```bash
python scripts/alaya_demo.py
