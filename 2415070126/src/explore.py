# -*- coding: utf-8 -*-
"""探索性数据分析：样本分布、缺失情况、城市/标签/天气特征与相关性，出图并汇总统计。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import PROCESSED_DIR, FIG_DIR, METRIC_DIR, LOW_SUPPLY_MAX, HIGH_SUPPLY_MIN

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NUMERIC_FOR_CORR = [
    "capacity", "distance_to_center_km", "num_bikes_available", "num_ebikes_available",
    "num_bikes_disabled", "num_docks_available", "bikes_ratio", "ebike_ratio",
    "disabled_bike_ratio", "dock_ratio", "temperature_2m", "relative_humidity_2m",
    "apparent_temperature", "precipitation", "wind_speed_10m", "pressure_msl",
    "day_length_hours", "local_hour", "hours_since_sunrise", "hours_to_sunset", "is_daylight",
]


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "stations_features.csv")
    print(f"样本量: {len(df)}  字段数: {df.shape[1]}")

    # ---------- 汇总统计 ----------
    summary = {
        "n_samples": int(len(df)),
        "n_cities": int(df["city"].nunique()),
        "city_counts": df["city"].value_counts().to_dict(),
        "label_counts": df["label_name"].value_counts().to_dict(),
        "missing": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "numeric_describe": df[NUMERIC_FOR_CORR].describe().round(3).to_dict(),
    }

    # 1. 各城市站点数量
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.countplot(data=df, x="city", ax=ax, order=df["city"].value_counts().index)
    ax.set_title("各城市共享单车站点数量")
    ax.set_xlabel("城市")
    ax.set_ylabel("站点数")
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_city_stations.png", dpi=150); plt.close(fig)

    # 2. 站点容量分布
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(df["capacity"], bins=30, kde=True, ax=ax)
    ax.set_title("站点容量（可停放车辆数）分布")
    ax.set_xlabel("容量"); ax.set_ylabel("站点数")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_capacity_dist.png", dpi=150); plt.close(fig)

    # 3. 车辆占比分布（回归目标）
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.histplot(df["bikes_ratio"], bins=30, kde=True, ax=ax)
    ax.axvline(LOW_SUPPLY_MAX, color="red", ls="--", label=f"低供给阈值 {LOW_SUPPLY_MAX}")
    ax.axvline(HIGH_SUPPLY_MIN, color="green", ls="--", label=f"充足阈值 {HIGH_SUPPLY_MIN}")
    ax.set_title("站点可用车辆占容量比例分布")
    ax.set_xlabel("bikes_ratio"); ax.set_ylabel("站点数"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_bikes_ratio_dist.png", dpi=150); plt.close(fig)

    # 4. 各城市车辆占比箱线图
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.boxplot(data=df, x="city", y="bikes_ratio", ax=ax)
    ax.set_title("各城市站点可用车辆占比对比")
    ax.set_xlabel("城市"); ax.set_ylabel("bikes_ratio")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_ratio_by_city.png", dpi=150); plt.close(fig)

    # 5. 分类标签平衡
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    order = ["低供给(空站风险)", "供给适中", "供给充足"]
    sns.countplot(data=df, x="label_name", order=order, ax=ax)
    ax.set_title("供给状态标签分布")
    ax.set_xlabel(""); ax.set_ylabel("站点数")
    for p in ax.patches:
        ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_label_balance.png", dpi=150); plt.close(fig)

    # 6. 天气特征分布
    weather_cols = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for col, ax in zip(weather_cols, axes.ravel()):
        sns.histplot(df[col], bins=20, kde=True, ax=ax)
        ax.set_title(col)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_weather_dist.png", dpi=150); plt.close(fig)

    # 7. 数值特征相关性热力图
    corr = df[NUMERIC_FOR_CORR].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True, ax=ax)
    ax.set_title("数值特征相关性热力图")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_corr_heatmap.png", dpi=150); plt.close(fig)

    # 8. 车辆占比 vs 气温 / 风速
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.scatterplot(data=df, x="temperature_2m", y="bikes_ratio", hue="city", ax=axes[0], s=18, alpha=0.7)
    axes[0].set_title("车辆占比 vs 气温"); axes[0].set_xlabel("气温(°C)"); axes[0].set_ylabel("bikes_ratio")
    sns.scatterplot(data=df, x="wind_speed_10m", y="bikes_ratio", hue="city", ax=axes[1], s=18, alpha=0.7)
    axes[1].set_title("车辆占比 vs 风速"); axes[1].set_xlabel("风速(km/h)"); axes[1].set_ylabel("bikes_ratio")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_ratio_vs_weather.png", dpi=150); plt.close(fig)

    (METRIC_DIR / "explore_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("探索性分析图与汇总已保存至:", FIG_DIR)


if __name__ == "__main__":
    main()
