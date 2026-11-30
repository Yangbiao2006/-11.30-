# -*- coding: utf-8 -*-
"""全局配置：数据源入口、城市元信息、路径与随机种子。"""
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
GBFS_DIR = RAW_DIR / "gbfs"
WEATHER_DIR = RAW_DIR / "weather"
DAYLIGHT_DIR = RAW_DIR / "daylight"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
METRIC_DIR = ROOT / "reports" / "metrics"
MODEL_DIR = ROOT / "models"

for _d in (GBFS_DIR, WEATHER_DIR, DAYLIGHT_DIR, PROCESSED_DIR, FIG_DIR, METRIC_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------- 数据源 1：GBFS 共享单车公开接口 ----------
# 每个运营商提供 station_information.json（站点属性）与 station_status.json（实时状态）
GBFS_FEEDS = {
    "NYC": {
        "operator": "Citi Bike",
        "country": "USA",
        "base_url": "https://gbfs.citibikenyc.com/gbfs/en",
        "center_lat": 40.7581,
        "center_lon": -73.9855,
        "timezone_offset_hours": -5,  # EST
    },
    "DC": {
        "operator": "Capital Bikeshare",
        "country": "USA",
        "base_url": "https://gbfs.capitalbikeshare.com/gbfs/en",
        "center_lat": 38.8977,
        "center_lon": -77.0365,
        "timezone_offset_hours": -5,
    },
    "Boston": {
        "operator": "Blue Bikes",
        "country": "USA",
        "base_url": "https://gbfs.bluebikes.com/gbfs/en",
        "center_lat": 42.3521,
        "center_lon": -71.0590,
        "timezone_offset_hours": -5,
    },
    "Chicago": {
        "operator": "Divvy Bikes",
        "country": "USA",
        "base_url": "https://gbfs.divvybikes.com/gbfs/en",
        "center_lat": 41.8819,
        "center_lon": -87.6278,
        "timezone_offset_hours": -6,  # CST
    },
}

# ---------- 数据源 2：Open-Meteo 气象 API（预报/当前时刻） ----------
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_PARAMS = (
    "temperature_2m,relative_humidity_2m,apparent_temperature,"
    "precipitation,weather_code,wind_speed_10m,pressure_msl"
)

# ---------- 数据源 3：sunrise-sunset.org 昼夜 API ----------
DAYLIGHT_URL = "https://api.sunrise-sunset.org/json"

# ---------- 分类标签阈值 ----------
# 依据当前车辆占容量比例划分供给状态
LOW_SUPPLY_MAX = 0.10   # 低于 10% 车辆：空站风险
HIGH_SUPPLY_MIN = 0.70  # 高于 70% 车辆：供给充足
LABEL_NAMES = ["低供给(空站风险)", "供给适中", "供给充足"]
