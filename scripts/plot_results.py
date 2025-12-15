import matplotlib.pyplot as plt
from results import (
    context_sizes,
    latency_exact,
    latency_ann,
    latency_hyb,
    recall_ann,
    recall_hyb
)

# ---------- Plot 1: Latency vs Context Size ----------
plt.figure()
plt.plot(context_sizes, latency_exact, marker='o', label='EXACT')
plt.plot(context_sizes, latency_ann, marker='o', label='ANN')
plt.plot(context_sizes, latency_hyb, marker='o', label='HYBRID')

plt.xlabel("Context Size (tokens)")
plt.ylabel("Latency (ms)")
plt.title("Latency vs Context Size")
plt.legend()
plt.grid(True)

plt.savefig("latency_vs_context.png")
plt.close()

# ---------- Plot 2: Recall@k ----------
plt.figure()
plt.bar(["ANN", "HYBRID"], [recall_ann, recall_hyb])

plt.ylabel("Recall@k")
plt.title("Recall@k under Approximate ANN")

plt.savefig("recall_comparison.png")
plt.close()

print("Plots generated:")
print(" - latency_vs_context.png")
print(" - recall_comparison.png")
