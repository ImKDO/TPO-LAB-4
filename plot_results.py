#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent

CONFIGS = {
    "Config #1 ($1400)": BASE / "config1.csv",
    "Config #2 ($1400)": BASE / "config2.csv",
    "Config #3 ($1800)": BASE / "config3.csv",
}
COLORS = ["#d94f3d", "#6baed6", "#f0c040"]
MAX_RT = 880

dfs = {}
for name, path in CONFIGS.items():
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["timeStamp"], unit="ms")
    dfs[name] = df


# ── 1. Response Times Over Time ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
for (name, df), color in zip(dfs.items(), COLORS):
    grouped = df.set_index("datetime")["elapsed"].resample("30s").mean()
    ax.plot(grouped.index, grouped.values, label=name, color=color, linewidth=2)

ax.axhline(MAX_RT, color="red", linestyle="--", linewidth=1.2, label=f"Лимит {MAX_RT} мс")
ax.set_title("Response Times Over Time")
ax.set_xlabel("Время")
ax.set_ylabel("Среднее время отклика (мс)")
ax.legend()
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(BASE / "1_response_times_over_time.png", dpi=150)
plt.close()
print("Saved: 1_response_times_over_time.png")


# ── 2. Response Time Percentiles ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
percentiles = np.arange(0, 101, 1)
for (name, df), color in zip(dfs.items(), COLORS):
    values = [np.percentile(df["elapsed"], p) for p in percentiles]
    ax.plot(percentiles, values, label=name, color=color, linewidth=2)

ax.axhline(MAX_RT, color="red", linestyle="--", linewidth=1.2, label=f"Лимит {MAX_RT} мс")
ax.set_title("Response Time Percentiles")
ax.set_xlabel("Percentiles")
ax.set_ylabel("Percentile value (мс)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "2_response_time_percentiles.png", dpi=150)
plt.close()
print("Saved: 2_response_time_percentiles.png")


# ── 3. Response Time Distribution ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
for (name, df), color in zip(dfs.items(), COLORS):
    ax.hist(df["elapsed"], bins=20, alpha=0.6, label=name, color=color, edgecolor="white")

ax.axvline(MAX_RT, color="red", linestyle="--", linewidth=1.2, label=f"Лимит {MAX_RT} мс")
ax.set_title("Response Time Distribution")
ax.set_xlabel("Время отклика (мс)")
ax.set_ylabel("Количество запросов")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "3_response_time_distribution.png", dpi=150)
plt.close()
print("Saved: 3_response_time_distribution.png")


# ── 4. Aggregate Graph (Average, 95th, Min, Max) ─────────────────────────────
stats = {}
for name, df in dfs.items():
    stats[name] = {
        "Average": df["elapsed"].mean(),
        "95% Line": np.percentile(df["elapsed"], 95),
        "Min": df["elapsed"].min(),
        "Max": df["elapsed"].max(),
    }

metrics = ["Average", "95% Line", "Min", "Max"]
metric_colors = ["#d94f3d", "#f0c040", "#c0c0c0", "#404040"]
x = np.arange(len(CONFIGS))
width = 0.2

fig, ax = plt.subplots(figsize=(11, 6))
for i, (metric, mcolor) in enumerate(zip(metrics, metric_colors)):
    vals = [stats[name][metric] for name in CONFIGS]
    bars = ax.bar(x + i * width, vals, width, label=metric, color=mcolor)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            f"{int(val)}",
            ha="center", va="bottom", fontsize=8
        )

ax.axhline(MAX_RT, color="red", linestyle="--", linewidth=1.2, label=f"Лимит {MAX_RT} мс")
ax.set_title("Aggregate Graph")
ax.set_ylabel("Milliseconds")
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(list(CONFIGS.keys()))
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(BASE / "4_aggregate_graph.png", dpi=150)
plt.close()
print("Saved: 4_aggregate_graph.png")


# ── 5. Requests Summary (pie per config) ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(13, 5))
fig.suptitle("Requests Summary", fontsize=14)

for ax, (name, df), color in zip(axes, dfs.items(), COLORS):
    passed = df["success"].sum()
    failed = len(df) - passed
    total = len(df)
    sizes = [passed, failed]
    labels = [
        f"PASS\n{passed/total*100:.2f}%",
        f"FAIL\n{failed/total*100:.2f}%",
    ]
    wedge_colors = ["#4caf50", "#d94f3d"]
    if failed == 0:
        sizes = [passed]
        labels = [f"PASS\n100%"]
        wedge_colors = ["#4caf50"]

    ax.pie(sizes, labels=labels, colors=wedge_colors,
           startangle=90, textprops={"fontsize": 9})
    ax.set_title(name, fontsize=10)

plt.tight_layout()
plt.savefig(BASE / "5_requests_summary.png", dpi=150)
plt.close()
print("Saved: 5_requests_summary.png")

print("\nГотово! Все графики сохранены в", BASE)
