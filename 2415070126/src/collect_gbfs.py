# -*- coding: utf-8 -*-
"""数据源 1：采集 GBFS 共享单车站点信息与实时状态。

GBFS（General Bikeshare Feed Specification）是北美共享单车行业公开数据规范，
各运营商通过 HTTP 接口提供 station_information.json 与 station_status.json。
本脚本自行编写程序访问公开接口，原始 JSON 落盘后合并为一张长表。
"""
import json
import time
from datetime import datetime, timezone

import pandas as pd
import requests
import urllib3

from config import GBFS_FEEDS, GBFS_DIR

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (course-project)"})
SESSION.verify = False

INFO_FIELDS = ["station_id", "name", "lat", "lon", "capacity", "rental_methods", "station_type"]
STATUS_FIELDS = [
    "station_id", "num_bikes_available", "num_ebikes_available",
    "num_bikes_disabled", "num_docks_available", "num_docks_disabled",
    "is_installed", "is_renting", "is_returning", "last_reported",
]


def _get_json(url: str) -> dict:
    resp = SESSION.get(url, timeout=20)
    resp.raise_for_status()
    return resp.json()


def collect_city(city: str, meta: dict) -> pd.DataFrame:
    base = meta["base_url"]
    info_url = f"{base}/station_information.json"
    status_url = f"{base}/station_status.json"

    info_json = _get_json(info_url)
    status_json = _get_json(status_url)

    # 原始数据落盘，便于复核
    (GBFS_DIR / f"{city}_station_information.json").write_text(
        json.dumps(info_json, ensure_ascii=False, indent=2), encoding="utf-8")
    (GBFS_DIR / f"{city}_station_status.json").write_text(
        json.dumps(status_json, ensure_ascii=False, indent=2), encoding="utf-8")

    info_rows = {r["station_id"]: r for r in info_json["data"]["stations"]}
    status_rows = {r["station_id"]: r for r in status_json["data"]["stations"]}

    records = []
    for sid, info in info_rows.items():
        st = status_rows.get(sid, {})
        row = {"city": city, "operator": meta["operator"], "station_id": sid}
        for f in INFO_FIELDS:
            row[f] = info.get(f)
        for f in STATUS_FIELDS:
            row[f] = st.get(f)
        records.append(row)

    df = pd.DataFrame(records)
    df["collected_at"] = datetime.now(timezone.utc).isoformat()
    print(f"[{city}] {meta['operator']}: 站点 {len(df)} 个")
    return df


def main() -> None:
    frames = []
    for city, meta in GBFS_FEEDS.items():
        try:
            frames.append(collect_city(city, meta))
        except Exception as exc:  # 单个运营商失败不影响其余数据源
            print(f"[WARN] {city} 采集失败: {exc!r}")
        time.sleep(1)

    if not frames:
        raise RuntimeError("GBFS 所有运营商均采集失败，请检查网络。")

    all_df = pd.concat(frames, ignore_index=True)
    out = GBFS_DIR / "gbfs_stations_raw.csv"
    all_df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"已保存合并表: {out}（{len(all_df)} 行）")


if __name__ == "__main__":
    main()
