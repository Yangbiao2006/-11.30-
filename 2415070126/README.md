# 城市共享单车站点供给状态预测（机器学习项目实战）

基于多源公开数据，预测共享单车站点当前的供给水平：回归任务估计可用车辆占容量比例，分类任务识别"低供给（空站风险）/ 供给适中 / 供给充足"三类状态。方向归属：行业与公共服务中的机器学习（城市交通 / 慢行出行）。

## 目录结构

```
项目交付/
├── src/
│   ├── config.py            # 数据源入口、城市元信息、路径与阈值配置
│   ├── collect_gbfs.py      # 数据源 1：采集 GBFS 站点信息与实时状态
│   ├── collect_weather.py   # 数据源 2：采集 Open-Meteo 城市天气
│   ├── collect_daylight.py  # 数据源 3：采集 sunrise-sunset 昼夜信息
│   ├── build_dataset.py     # 三源整合、清洗、派生特征与标签
│   ├── explore.py           # 探索性分析与图表输出
│   ├── train.py             # 基线 / 线性 / 集成模型对比实验与评估
│   └── make_report.py       # 生成 HTML 实验报告
├── data/
│   ├── raw/                 # 原始接口响应（JSON / CSV）
│   └── processed/           # 建模宽表 stations_features.csv
├── reports/
│   ├── figures/            # 分析与实验图表
│   ├── metrics/            # 指标结果 CSV 与汇总 JSON
│   ├── 开题报告.md          # 开题报告（候选问题、数据源、样本解读、实施方案）
│   └── report.html          # HTML 实验报告（图片已内嵌，附代码仓库链接）
├── models/                  # 训练好的最佳模型（joblib）
├── requirements.txt
├── run_all.ps1 / run_all.sh # 一键运行脚本
└── README.md
```

## 环境与安装

- Python 3.10+（开发环境为 Python 3.13）
- 安装依赖：

```powershell
pip install -r requirements.txt
```

## 快速开始

Windows PowerShell：

```powershell
./run_all.ps1
```

Linux / macOS：

```bash
bash run_all.sh
```

或按顺序手动执行：

```powershell
python src/collect_gbfs.py
python src/collect_weather.py
python src/collect_daylight.py
python src/build_dataset.py
python src/explore.py
python src/train.py
python src/make_report.py
```

运行完成后打开 `reports/report.html` 查看实验报告（图片已内嵌，单文件即可打开）。

## 数据来源

| 编号 | 数据源 | 接口入口 | 采集方式 | 用途 |
| --- | --- | --- | --- | --- |
| 1 | GBFS 共享单车公开接口（Citi Bike / Capital Bikeshare / Blue Bikes / Divvy Bikes） | 各运营商 `/gbfs/en/station_information.json`、`/station_status.json` | Python `requests` 实时请求，原始 JSON 落盘后按 `station_id` 合并 | 站点属性、坐标、容量、类型、租赁方式与观察基准状态 |
| 2 | Open-Meteo 气象预报 API | `https://api.open-meteo.com/v1/forecast` | 按城市中心经纬度请求当前天气 | 气温、湿度、体感温度、降水、天气代码、风速、气压 |
| 3 | sunrise-sunset.org 昼夜 API | `https://api.sunrise-sunset.org/json` | 按经纬度与日期请求日出日落、昼长 | 昼长、本地时段、距日出/日落时长、是否白天 |

> 主数据均由程序从公开接口实时采集；现成下载数据集未作为主流程数据。城市中心经纬度与时区为静态参考元数据，仅用于距离计算与时刻换算。

## 建模与评估

- **特征**：站点容量、距城市中心距离、天气与昼夜时段、租赁方式标记；城市 / 站点类型 / 天气代码独热编码，数值特征标准化。
- **对照模型**：均值回归 / 多数类基线；岭回归 / 逻辑回归；随机森林 / 梯度提升（HistGB）。
- **划分**：按标签分层抽样，训练集 80%、测试集 20%，随机种子 `42`。
- **指标**：回归 MAE、RMSE、R²；分类 Accuracy、Macro-F1、Weighted-F1、逐类 F1 与混淆矩阵。

## 代码仓库

代码仓库：https://github.com/Yangbiao2006/-11.30-

HTML 报告中的仓库链接由 `src/make_report.py` 的 `REPO_URL` 常量生成；如仓库地址变更，修改该常量后重新运行 `python src/make_report.py` 即可更新报告链接。

## 说明与局限

- 本次为单时刻截面快照，天气为城市级变量，采集于夜间，时段特征区分度有限。
- 建模时不把当前车辆 / 车位计数及其比率作为输入，避免与目标同源造成机械预测。
- "供给充足"为相对少数类，分类 F1 偏低；后续可接入多时段历史快照、扩充城市数量，并使用重采样或类别权重改进。
