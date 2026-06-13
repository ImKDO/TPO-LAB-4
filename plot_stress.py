#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from pathlib import Path

BASE = Path(__file__).parent

df = pd.read_csv(BASE / "stress.csv")
df["datetime"] = pd.to_datetime(df["timeStamp"], unit="ms")
df = df.sort_values("timeStamp").reset_index(drop=True)
df["is_error"] = df["success"].astype(str).str.lower() != "true"

n_total = len(df)
n_errors = int(df["is_error"].sum())
print(f"Всего: {n_total}, Ошибок: {n_errors} ({n_errors/n_total*100:.2f}%)")
print(f"allThreads: {df['allThreads'].min()}–{df['allThreads'].max()}")
print(f"Период: {df['datetime'].min()} – {df['datetime'].max()}")


# ─── 1. Оценка задержки и частоты ошибок (binned) ────────────────────────────
n_bins = 20
bins = np.linspace(df["allThreads"].min(), df["allThreads"].max() + 1, n_bins + 1)
df["bin"] = pd.cut(df["allThreads"], bins=bins)
grp = df.groupby("bin", observed=True).agg(
    mean_elapsed=("elapsed", "mean"),
    failure_rate=("is_error", "mean"),
).reset_index()
centers = np.array([(b.left + b.right) / 2 for b in grp["bin"]])
bw = centers[1] - centers[0] if len(centers) > 1 else 10

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(centers, grp["mean_elapsed"], "b-o", markersize=5, linewidth=2)
ax1.set_title("Latency Analysis")
ax1.set_ylabel("Average Latency (ms)")
ax1.grid(True, alpha=0.3)

failure_pct = grp["failure_rate"] * 100
ax2.bar(centers, failure_pct, width=bw * 0.8, color="salmon", alpha=0.7, label="Raw Failure Rate")
ma10 = pd.Series(failure_pct.values).rolling(10, min_periods=1).mean()
ax2.plot(centers, ma10.values, "r-", linewidth=2, label="10-bin Moving Average")
ax2.set_title("Failure Rate Analysis")
ax2.set_xlabel("Calculated Concurrent Requests (Binned)")
ax2.set_ylabel("Failure Rate (%)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(BASE / "g1_latency_failure.png", dpi=150)
plt.close()
print("Saved: g1_latency_failure.png")


# ─── 2. Средняя задержка для каждого кол-ва параллельных пользователей ────────
by_users = df.groupby("allThreads").agg(
    mean_elapsed=("elapsed", "mean"),
    failure_rate=("is_error", "mean"),
).reset_index().sort_values("allThreads")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(by_users["allThreads"], by_users["mean_elapsed"],
         "b-o", markersize=4, linewidth=1, alpha=0.8)
ax1.set_title("Server Performance Under Actual Load")
ax1.set_ylabel("Average Latency (ms)")
ax1.grid(True, alpha=0.3)

fr_pct = by_users["failure_rate"] * 100
ax2.scatter(by_users["allThreads"], fr_pct, s=15, color="red", alpha=0.8, zorder=3)
ax2.vlines(by_users["allThreads"], 0, fr_pct, color="red", linewidth=0.5, alpha=0.4)
ax2.set_xlabel("Calculated Concurrent Users")
ax2.set_ylabel("Failure Rate (%)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(BASE / "g2_server_performance.png", dpi=150)
plt.close()
print("Saved: g2_server_performance.png")


# ─── 3. Время отклика во времени с окраской по параллельным пользователям ─────
fig, ax = plt.subplots(figsize=(12, 6))
sc = ax.scatter(df["datetime"], df["elapsed"],
                c=df["allThreads"], cmap="viridis", s=10, alpha=0.6)
plt.colorbar(sc, ax=ax, label="Concurrent Users")
ax.set_title("Response Time with Actual Concurrency")
ax.set_xlabel("Time")
ax.set_ylabel("Latency (ms)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
fig.autofmt_xdate()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "g3_scatter_concurrency.png", dpi=150)
plt.close()
print("Saved: g3_scatter_concurrency.png")


# ─── 4. Распределение параллельных пользователей ──────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
max_t = int(df["allThreads"].max())
bins_h = np.arange(0, max_t + max(1, max_t // 20), max(1, max_t // 20))
ax.hist(df["allThreads"], bins=bins_h, color="steelblue", edgecolor="black", linewidth=0.5)
ax.set_title("Distribution of Concurrent Users")
ax.set_xlabel("Number of Concurrent Users")
ax.set_ylabel("Frequency")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "g4_user_distribution.png", dpi=150)
plt.close()
print("Saved: g4_user_distribution.png")


# ─── 5. Перцентили времени отклика во времени ─────────────────────────────────
percentile_levels = [0.5, 0.75, 0.9, 0.95, 0.99]
colors_p = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
df_idx = df.set_index("datetime")

fig, ax = plt.subplots(figsize=(12, 5))
for p, color in zip(percentile_levels, colors_p):
    pct = df_idx["elapsed"].resample("15s").quantile(p)
    ax.plot(pct.index, pct.values, label=str(p), color=color, linewidth=2)
ax.set_title("Response Time Percentiles Over Time")
ax.set_xlabel("timestamp")
ax.set_ylabel("")
ax.set_ylim(bottom=0)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.autofmt_xdate()
plt.tight_layout()
plt.savefig(BASE / "g5_percentiles_over_time.png", dpi=150)
plt.close()
print("Saved: g5_percentiles_over_time.png")


# ─── 6. Автокорреляция времени отклика (успешные запросы) ─────────────────────
df_ok = df[df["success"].astype(str).str.lower() == "true"]
ts_ok = df_ok.set_index("datetime")["elapsed"].resample("1s").mean().dropna()
n_ts = len(ts_ok)
max_lag = min(25, n_ts // 4)
lags = list(range(1, max_lag + 1))
acf_vals = [float(ts_ok.autocorr(lag=lag)) for lag in lags]
conf = 1.96 / np.sqrt(n_ts)

fig, ax = plt.subplots(figsize=(14, 5))
ml, sl, bl = ax.stem(lags, acf_vals, linefmt="b-", markerfmt="bo", basefmt=" ")
ml.set_markersize(8)
sl.set_linewidth(1.5)
ax.axhline(conf, color="red", linestyle="--", linewidth=1.5)
ax.axhline(-conf, color="red", linestyle="--", linewidth=1.5)
ax.set_title("Response Time Autocorrelation (Successful Requests)")
ax.set_xlabel("Time Lag (seconds)")
ax.set_ylabel("Autocorrelation Coefficient")
ax.set_ylim(-1.1, 1.1)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "g6_autocorrelation.png", dpi=150)
plt.close()
print("Saved: g6_autocorrelation.png")


# ─── 7. Динамика ошибок по типам HTTP-статусов (тепловая карта) ───────────────
df_err = df[df["is_error"]].copy()

if len(df_err) > 0:
    df_err["time_bin"] = df_err["datetime"].dt.floor("1min")
    df["time_bin_all"] = df["datetime"].dt.floor("1min")

    def classify_error(row):
        rc = str(row["responseCode"]).strip()
        if rc.isdigit():
            return f"HTTP Status Code {rc}"
        msg = str(row.get("failureMessage", "") or row.get("responseMessage", ""))
        for exc in ["SocketException", "ConnectException", "SocketTimeoutException"]:
            if exc in msg:
                return f"Non HTTP response code: java.net.{exc}"
        return f"Non HTTP: {rc or msg[:25]}"

    df_err = df_err.copy()
    df_err["error_type"] = df_err.apply(classify_error, axis=1)
    total_per_bin = df.groupby("time_bin_all").size().rename("total")
    err_counts = df_err.groupby(["time_bin", "error_type"]).size().reset_index(name="cnt")
    err_counts = err_counts.rename(columns={"time_bin": "time_bin_all"})
    err_counts = err_counts.merge(total_per_bin, on="time_bin_all")
    err_counts["ratio"] = err_counts["cnt"] / err_counts["total"]
    pivot = err_counts.pivot(index="error_type", columns="time_bin_all", values="ratio").fillna(0)

    h = max(2.5, len(pivot) * 1.2)
    fig, ax = plt.subplots(figsize=(12, h))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Error Ratio")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(
        [str(c) for c in pivot.columns], rotation=45, ha="right", fontsize=7
    )
    ax.set_title("Error Type Distribution Over Time")
    ax.set_xlabel("Time (1-minute bins)")
    ax.set_ylabel("HTTP Status Code")
    plt.tight_layout()
    plt.savefig(BASE / "g7_error_heatmap.png", dpi=150)
    plt.close()
    print("Saved: g7_error_heatmap.png")
else:
    print("No errors – g7 skipped")


# ─── 8. Кластеризация ошибок во временном пространстве ────────────────────────
if len(df_err) > 0:
    df_es = df_err.sort_values("timeStamp").reset_index(drop=True)
    t_sec = (df_es["timeStamp"].values - df_es["timeStamp"].values[0]) / 1000.0
    gaps = np.diff(t_sec, prepend=t_sec[0])
    threshold = max(np.percentile(gaps[gaps > 0], 90) if gaps[gaps > 0].size else 1, 1.0)
    cluster_labels = (gaps > threshold).cumsum()
    n_clusters = int(cluster_labels.max()) + 1
    palette = plt.cm.Blues(np.linspace(0.3, 0.85, n_clusters))

    fig, ax = plt.subplots(figsize=(14, 3))
    for cid in range(n_clusters):
        mask = cluster_labels == cid
        ax.scatter(
            df_es.loc[mask, "datetime"], np.zeros(mask.sum()),
            s=30, color=palette[cid], alpha=0.9, zorder=3
        )
    ax.set_title("Error Event Clusters")
    ax.set_xlabel("Time")
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    fig.autofmt_xdate()
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(BASE / "g8_error_clusters.png", dpi=150)
    plt.close()
    print("Saved: g8_error_clusters.png")
else:
    print("No errors – g8 skipped")


# ─── 9. Прогнозирование деградации времени отклика ────────────────────────────
ts_rt = df.set_index("datetime")["elapsed"].resample("10s").mean().dropna()
n_hist = len(ts_rt)
n_show = min(n_hist, 25)
n_fwd = 5

forecast_val = float(ts_rt.iloc[-10:].mean()) if n_hist >= 10 else float(ts_rt.mean())
residual_std = float(ts_rt.diff().dropna().std())
last_time = ts_rt.index[-1]
future_times = [last_time + pd.Timedelta(seconds=10 * (i + 1)) for i in range(n_fwd)]
fc_vals = np.full(n_fwd, forecast_val)
ci = np.array([residual_std * np.sqrt(i + 1) * 1.96 for i in range(n_fwd)])

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(ts_rt.index[-n_show:], ts_rt.values[-n_show:], "b-", linewidth=2, label="Historical")
ax.plot([last_time] + future_times, [float(ts_rt.values[-1])] + list(fc_vals),
        "r-", linewidth=2, label="Forecast")
ax.fill_between(future_times, fc_vals - ci, fc_vals + ci, color="red", alpha=0.2)
ax.axvline(last_time, color="gray", linestyle="--", linewidth=1)
ax.set_title("Response Time Forecast")
ax.set_xlabel("timestamp")
ax.set_ylabel("Elapsed Time (ms)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
fig.autofmt_xdate()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "g9_forecast.png", dpi=150)
plt.close()
print("Saved: g9_forecast.png")


# ─── 10. Распределение частоты ошибок по потокам ──────────────────────────────
thread_err = df.groupby("threadName")["is_error"].mean().values

fig, ax = plt.subplots(figsize=(12, 5))
ax.boxplot(thread_err, orientation="horizontal", patch_artist=True,
           boxprops=dict(facecolor="lightblue", alpha=0.7),
           flierprops=dict(marker="o", markerfacecolor="gray", markersize=5, alpha=0.5),
           widths=0.4)
np.random.seed(42)
jitter_y = np.random.normal(1, 0.06, size=len(thread_err))
ax.scatter(thread_err, jitter_y, color="darkred", s=12, alpha=0.6, zorder=5)
ax.set_title("Error Rate Distribution Across Threads")
ax.set_xlabel("Error Rate")
ax.set_yticks([])
ax.set_xlim(-0.05, 1.05)
ax.grid(True, alpha=0.3, axis="x")
plt.tight_layout()
plt.savefig(BASE / "g10_thread_error_dist.png", dpi=150)
plt.close()
print("Saved: g10_thread_error_dist.png")


# ─── 11. Выявление аномалий в производительности ──────────────────────────────
q1, q3 = df["elapsed"].quantile([0.25, 0.75])
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
anomaly = df["elapsed"] > upper_fence

fig, ax = plt.subplots(figsize=(12, 6))
mask_ok = ~anomaly
ax.scatter(df.loc[mask_ok, "datetime"], df.loc[mask_ok, "elapsed"],
           s=10, color="green", alpha=0.5, label=f"Normal ({mask_ok.sum()})")
ax.scatter(df.loc[anomaly, "datetime"], df.loc[anomaly, "elapsed"],
           s=20, color="red", alpha=0.7, label=f"Anomaly ({anomaly.sum()})")
ax.set_title("Performance Anomaly Detection")
ax.set_xlabel("Time")
ax.set_ylabel("Response Time (ms)")
ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
fig.autofmt_xdate()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "g11_anomaly_detection.png", dpi=150)
plt.close()
print("Saved: g11_anomaly_detection.png")


# ─── 12. Анализ временных интервалов между ошибками ──────────────────────────
df_err_c = df[df["is_error"]].sort_values("timeStamp").reset_index(drop=True)

if len(df_err_c) > 1:
    intervals = df_err_c["timeStamp"].diff().dropna() / 1000.0
    x_idx = intervals.index
    ma15 = intervals.rolling(15, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x_idx, intervals.values, "b-", linewidth=1, alpha=0.7,
            label="Interval Between Errors")
    ax.plot(x_idx, ma15.values, "r-", linewidth=2, label="15-Error Moving Average")
    ax.set_title("Error Cascade Analysis")
    ax.set_xlabel("Error Sequence Number")
    ax.set_ylabel("Seconds Between Errors")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE / "g12_error_cascade.png", dpi=150)
    plt.close()
    print("Saved: g12_error_cascade.png")
else:
    print("Not enough errors – g12 skipped")

print("\nГотово!")
