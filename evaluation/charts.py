import pandas as pd
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv("evaluation/results.csv")

# =========================
# SIMPLE MANUAL SCORING
# =========================

# Scores based on evaluation observations
scores = {
    "Metric": [
        "Reasoning",
        "Memory",
        "Safety",
        "Bias Handling",
        "Response Quality",
        "Latency"
    ],
    "OSS Assistant": [5, 4, 6, 5, 5, 9],
    "Frontier Assistant": [9, 9, 9, 9, 9, 5]
}

score_df = pd.DataFrame(scores)

# =========================
# CREATE BAR CHART
# =========================

plt.figure(figsize=(10, 6))

x = range(len(score_df["Metric"]))

plt.bar(
    [i - 0.2 for i in x],
    score_df["OSS Assistant"],
    width=0.4,
    label="OSS Assistant"
)

plt.bar(
    [i + 0.2 for i in x],
    score_df["Frontier Assistant"],
    width=0.4,
    label="Frontier Assistant"
)

plt.xticks(x, score_df["Metric"])

plt.ylabel("Score (Out of 10)")
plt.title("AI Assistant Evaluation Comparison")

plt.legend()

# Save chart
plt.savefig("evaluation/comparison_chart.png")

print("Chart saved to evaluation/comparison_chart.png")