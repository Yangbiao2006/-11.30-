# -*- coding: utf-8 -*-
"""数据源 3：通过 sunrise-sunset.org 公开 API 采集各城市当日昼夜信息。

返回日出、日落、正午与昼长（ISO 时间，UTC）。结合城市时区偏移换算为本地时刻，
派生昼长、距日出/日落时长、采集时刻是否为白天等特征，供模型刻画出行时段。
"""
import json
import time
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests

from config import GBFS_FEEDS, DAYLIGHT_URL, DAYLIGHT_DIR

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (course-project)"})


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def collect_city(city: str, meta: dict, today: str, utc_now: datetime) -> dict:
    params = {"lat": meta["center_lat"], "lng": meta["center_lon"],
              "date": today, "formatted": 0}
    resp = SESSION.get(DAYLIGHT_URL, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()["results"]

    (DAYLIGHT_DIR / f"{city}_daylight.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    sunrise_utc = _parse_iso(data["sunrise"])
    sunset_utc = _parse_iso(data["sunset"])
    day_length_sec = int(data["day_length"])

    offset = timedelta(hours=meta["timezone_offset_hours"])
    local_now = utc_now + offset
    local_sunrise = sunrise_utc + offset
    local_sunset = sunset_utc + offset

    hours_since_sunrise = max(0.0, (local_now - local_sunrise).total_seconds() / 3600)
    hours_to_sunset = max(0.0, (local_sunset - local_now).total_seconds() / 3600)
    is_daylight = int(local_sunrise <= local_now <= local_sunset)

    row = {
        "city": city,
        "date": today,
        "day_length_hours": round(day_length_sec / 3600, 3),
        "local_hour": local_now.hour,
        "hours_since_sunrise": round(hours_since_sunrise, 2),
        "hours_to_sunset": round(hours_to_sunset, 2),
        "is_daylight": is_daylight,
    }
    print(f"[{city}] 昼长={row['day_length_hours']}h 本地时刻={local_now:%H:%M} "
          f"白天={bool(is_daylight)}")
    return row


def main() -> None:
    utc_now = datetime.now(timezone.utc)
    today = utc_now.date().isoformat()

    rows = []
    for city, meta in GBFS_FEEDS.items():
        try:
            rows.append(collect_city(city, meta, today, utc_now))
        except Exception as exc:
            print(f"[WARN] {city} 昼夜信息采集失败: {exc!r}")
        time.sleep(1.2)  # 遵守免费接口限流建议

    if not rows:
        raise RuntimeError("昼夜 API 采集失败，请检查网络。")

    df = pd.DataFrame(rows)
    out = DAYLIGHT_DIR / "daylight_by_city.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"已保存昼夜表: {out}（{len(df)} 行）")


if __name__ == "__main__":
    main()
