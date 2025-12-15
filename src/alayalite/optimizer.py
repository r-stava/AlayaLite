class QueryPlan:
    EXACT = "EXACT"
    ANN = "ANN"
    HYBRID = "HYBRID"


class QueryOptimizer:
    """
    Budget-aware optimizer that chooses a plan AND parameters.
    These knobs mimic DB query planning decisions under latency/accuracy tradeoffs.
    """

    def __init__(
        self,
        exact_threshold: int = 2000,
        ann_threshold: int = 50000
    ):
        self.exact_threshold = exact_threshold
        self.ann_threshold = ann_threshold

    def choose_plan(
        self,
        context_len: int,
        topk: int,
        latency_budget_ms: float = None,
        recall_target: float = None,
        ann_ready: bool = True
    ):
        # If ANN isn't ready (index not trained), fall back safely
        if not ann_ready:
            if context_len <= self.exact_threshold:
                return {"plan": QueryPlan.EXACT, "reason": "ANN not ready; small context"}
            return {"plan": QueryPlan.EXACT, "reason": "ANN not ready; fallback exact"}

        # If no budget specified, keep your original behavior (but return knobs)
        if latency_budget_ms is None:
            if context_len <= self.exact_threshold:
                return {"plan": QueryPlan.EXACT, "reason": "Small context"}
            if context_len >= self.ann_threshold:
                return {"plan": QueryPlan.ANN, "reason": "Large context", "ann_nprobe": 2}
            return {"plan": QueryPlan.HYBRID, "reason": "Balanced context", "ann_nprobe": 2, "shortlist_mult": 5}

        # -------- Budget-aware decisions --------
        # Very tight budget: go ANN, low nprobe
        if latency_budget_ms <= 1.0:
            return {"plan": QueryPlan.ANN, "reason": "Tight budget", "ann_nprobe": 1}

        # Moderate budget: HYBRID with moderate shortlist + nprobe
        if latency_budget_ms <= 5.0:
            return {"plan": QueryPlan.HYBRID, "reason": "Moderate budget", "ann_nprobe": 2, "shortlist_mult": 5}

        # Loose budget: HYBRID with higher recall settings
        return {"plan": QueryPlan.HYBRID, "reason": "Loose budget", "ann_nprobe": 5, "shortlist_mult": 10}
