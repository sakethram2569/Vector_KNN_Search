import pandas as pd
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results"

df = pd.read_csv(os.path.join(RESULTS_DIR, "benchmark_results.csv"))
build_df = pd.read_csv(os.path.join(RESULTS_DIR, "build_stats.csv"))

TRAIN_SIZE = df["visited_count"].max()

summary = df.groupby(["method", "k"]).agg(
    mean_latency_ms=("latency_ms", "mean"),
    mean_recall=("recall", "mean"),
    mean_visited=("visited_count", "mean"),
).reset_index()
summary["visited_fraction"] = summary["mean_visited"] / TRAIN_SIZE

methods = summary["method"].unique()

plt.figure(figsize=(7, 5))
for m in methods:
    sub = summary[summary["method"] == m]
    plt.plot(sub["k"], sub["mean_latency_ms"], marker="o", label=m)
plt.xlabel("k"); plt.ylabel("Mean query latency (ms)")
plt.title("Query latency vs k (Fashion-MNIST, 784-dim, 60K points)")
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(RESULTS_DIR, "latency_vs_k.png"), dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 5))
for m in methods:
    if m == "Brute-force":
        continue
    sub = summary[summary["method"] == m]
    plt.plot(sub["k"], sub["mean_recall"], marker="o", label=m)
plt.axhline(1.0, linestyle="--", color="gray", alpha=0.5, label="Perfect recall")
plt.xlabel("k"); plt.ylabel("Mean recall@k"); plt.ylim(0, 1.05)
plt.title("Recall@k vs brute-force ground truth")
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(RESULTS_DIR, "recall_vs_k.png"), dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 5))
for m in methods:
    sub = summary[summary["method"] == m]
    plt.plot(sub["k"], sub["visited_fraction"] * 100, marker="o", label=m)
plt.xlabel("k"); plt.ylabel("% of dataset distance-compared per query")
plt.title("Pruning effectiveness vs k (784 dimensions)")
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(RESULTS_DIR, "visited_fraction_vs_k.png"), dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(5, 5))
plt.bar(build_df["method"], build_df["build_time_ms"])
plt.ylabel("Build time (ms)")
plt.title("Tree construction time (60K points, 784-dim)")
plt.savefig(os.path.join(RESULTS_DIR, "build_time.png"), dpi=150, bbox_inches="tight")
plt.close()

print("Saved: latency_vs_k.png, recall_vs_k.png, visited_fraction_vs_k.png, build_time.png")
print("\nSummary:")
print(summary.to_string(index=False))