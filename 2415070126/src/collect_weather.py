# -*- coding: utf-8 -*-
"""数据源 2：通过 Open-Meteo 公开气象 API 采集各城市采集时刻的天气状况。

Open-Meteo 提供免密钥的预报接口，按经纬度返回当前时刻气温、湿度、体感温度、
降水、天气代码、风速与气压。天气为城市级变量，按城市与站点表关联。
"""
import json
import time

import pandas as pd
import requests

from config import GBFS_FEEDS, WEATHER_URL, WEATHER_PARAMS, WEATHER_DIR

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (course-project)"})

CURRENT_FIELDS = [
    "time", "temperature_2m", "relative_humidity_2m", "apparent_temperature",
    "precipitation", "weather_code", "wind_speed_10m", "pressure_msl",
]


def collect_city(city: str, meta: dict) -> dict:
    params = {
        "latitude": meta["center_lat"],
        "longitude": meta["center_lon"],
        "current": WEATHER_PARAMS,
        "timezone": "auto",
    }
    resp = SESSION.get(WEATHER_URL, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    (WEATHER_DIR / f"{city}_weather.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    cur = data.get("current", {})
    row = {"city": city, "latitude": meta["center_lat"], "longitude": meta["center_lon"]}
    for f in CURRENT_FIELDS:
        row[f] = cur.get(f)
    print(f"[{city}] 天气: {row['time']} 气温={row['temperature_2m']}°C "
          f"风速={row['wind_speed_10m']}km/h 降水={row['precipitation']}mm")
    return row


def main() -> None:
    rows = []
    for city, meta in GBFS_FEEDS.items():
        try:
            rows.append(collect_city(city, meta))
        except Exception as exc:
            print(f"[WARN] {city} 天气采集失败: {exc!r}")
        time.sleep(1)

    if not rows:
        raise RuntimeError("气象 API 采集失败，请检查网络。")

    df = pd.DataFrame(rows)
    out = WEATHER_DIR / "weather_by_city.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"已保存天气表: {out}（{len(df)} 行）")


if __name__ == "__main__":
    main()
