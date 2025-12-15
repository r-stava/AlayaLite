import time
import numpy as np


def time_function(fn, runs=1):
    latencies = []
    for _ in range(runs):
        start = time.time()
        fn()
        latencies.append((time.time() - start) * 1000)
    return np.mean(latencies)


def recall_at_k(exact_ids, approx_ids, k):
    exact_set = set(exact_ids[:k])
    approx_set = set(approx_ids[:k])
    return len(exact_set & approx_set) / k
