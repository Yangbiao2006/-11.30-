#!/usr/bin/env bash
# 一键运行：采集 -> 整合 -> 探索分析 -> 建模对比 -> 生成 HTML 报告
set -euo pipefail
cd "$(dirname "$0")"

python src/collect_gbfs.py
python src/collect_weather.py
python src/collect_daylight.py
python src/build_dataset.py
python src/explore.py
python src/train.py
python src/make_report.py

echo "全部完成。报告: reports/report.html"
