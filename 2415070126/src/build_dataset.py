# -*- coding: utf-8 -*-
"""整合三个数据源，清洗、派生特征，生成建模用宽表。

输入：
  data/raw/gbfs/gbfs_stations_raw.csv     数据源 1（站点属性 + 实时状态）
  data/raw/weather/weather_by_city.csv    数据源 2（城市天气）
  data/raw/daylight/daylight_by_city.csv  数据源 3（昼夜信息）
输出：
  data/processed/stations_features.csv   特征 + 回归目标 bikes_ratio + 分类目标 label
"""
import ast
import math

import numpy as np
import pandas as pd

from config import (
    GBFS_DIR, WEATHER_DIR, DAYLIGHT_DIR, PROCESSED_DIR,
    GBFS_FEEDS, LOW_SUPPLY_MAX, HIGH_SUPPLY_MIN, LABEL_NAMES,
)

NUMERIC_STATUS = [
    "num_bikes_available", "num_ebikes_available", "num_bikes_disabled",
    "num_docks_available", "num_docks_disabled", "capacity",
]


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _parse_methods(v):
    if isinstance(v, list):
        return v
    if isinstance(v, str) and v.startswith("["):
        try:
            return ast.literal_eval(v)
        except Exception:
            return []
    return []


def label_from_ratio(ratio: float) -> int:
    if ratio < LOW_SUPPLY_MAX:
        return 0
    if ratio >= HIGH_SUPPLY_MIN:
        return 2
    return 1


def main() -> None:
    gbfs = pd.read_csv(GBFS_DIR / "gbfs_stations_raw.csv")
    weather = pd.read_csv(WEATHER_DIR / "weather_by_city.csv")
    daylight = pd.read_csv(DAYLIGHT_DIR / "daylight_by_city.csv")

    # 数值列强制转换
    for col in NUMERIC_STATUS:
        gbfs[col] = pd.to_numeric(gbfs[col], errors="coerce")
    gbfs["lat"] = pd.to_numeric(gbfs["lat"], errors="coerce")
    gbfs["lon"] = pd.to_numeric(gbfs["lon"], errors="coerce")

    # 过滤：已安装、容量有效、坐标有效、状态在线
    gbfs = gbfs[gbfs["is_installed"] == 1]
    gbfs = gbfs[(gbfs["capacity"] > 0) & gbfs["lat"].notna() & gbfs["lon"].notna()]

    # 关联城市级天气与昼夜信息
    df = gbfs.merge(weather, on="city", how="left").merge(daylight, on="city", how="left")

    # 站点到城市中心的距离（km）
    centers = {c: (m["center_lat"], m["center_lon"]) for c, m in GBFS_FEEDS.items()}
    df["distance_to_center_km"] = [
        round(haversine_km(r.lat, r.lon, *centers[r.city]), 3)
        for r in df.itertuples()
    ]

    # 派生比率特征
    df["bikes_ratio"] = (df["num_bikes_available"] / df["capacity"]).clip(0, 1)
    df["ebike_ratio"] = (df["num_ebikes_available"] / df["capacity"]).clip(0, 1)
    df["disabled_bike_ratio"] = (df["num_bikes_disabled"] / df["capacity"]).clip(0, 1)
    df["dock_ratio"] = (df["num_docks_available"] / df["capacity"]).clip(0, 1)

    # 租赁方式标记
    methods = df["rental_methods"].apply(_parse_methods)
    df["has_key"] = methods.apply(lambda x: int("KEY" in x))
    df["has_creditcard"] = methods.apply(lambda x: int("CREDITCARD" in x))
    df["has_transitcard"] = methods.apply(lambda x: int("TRANSITCARD" in x))

    # 分类标签
    df["label"] = df["bikes_ratio"].apply(label_from_ratio)
    df["label_name"] = df["label"].apply(lambda i: LABEL_NAMES[i])

    # 缺失情况统计
    missing = df.isna().sum()
    print("各列缺失数量（>0）：")
    print(missing[missing > 0].to_string() if (missing > 0).any() else "无")

    keep_cols = [
        "station_id", "city", "operator", "name", "lat", "lon", "capacity",
        "distance_to_center_km", "num_bikes_available", "num_ebikes_available",
        "num_bikes_disabled", "num_docks_available", "num_docks_disabled",
        "bikes_ratio", "ebike_ratio", "disabled_bike_ratio", "dock_ratio",
        "temperature_2m", "relative_humidity_2m", "apparent_temperature",
        "precipitation", "weather_code", "wind_speed_10m", "pressure_msl",
        "day_length_hours", "local_hour", "hours_since_sunrise", "hours_to_sunset",
        "is_daylight", "has_key", "has_creditcard", "has_transitcard",
        "station_type", "rental_methods", "label", "label_name",
    ]
    out = df[keep_cols].reset_index(drop=True)
    out_path = PROCESSED_DIR / "stations_features.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"\n样本量: {len(out)}")
    print("城市分布:\n" + out["city"].value_counts().to_string())
    print("标签分布:\n" + out["label_name"].value_counts().to_string())
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
