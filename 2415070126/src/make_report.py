# -*- coding: utf-8 -*-
"""读取实验指标与探索汇总，生成自包含的 HTML 实验报告 reports/report.html。"""
import base64
import json
from datetime import datetime
from pathlib import Path

from config import METRIC_DIR, FIG_DIR, ROOT

# 代码仓库链接：推送代码到远端后，将下面地址替换为实际仓库 URL
REPO_URL = "https://github.com/Yangbiao2006/-11.30-"

FIGURES = [
    ("fig_city_stations.png", "各城市共享单车站点数量"),
    ("fig_capacity_dist.png", "站点容量分布"),
    ("fig_bikes_ratio_dist.png", "可用车辆占比分布与分类阈值"),
    ("fig_ratio_by_city.png", "各城市车辆占比箱线图"),
    ("fig_label_balance.png", "供给状态标签分布"),
    ("fig_weather_dist.png", "天气特征分布"),
    ("fig_corr_heatmap.png", "数值特征相关性热力图"),
    ("fig_ratio_vs_weather.png", "车辆占比与气温、风速的关系"),
    ("fig_confusion_matrix.png", "最佳分类模型混淆矩阵"),
    ("fig_feature_importance.png", "随机森林特征重要性 Top20"),
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def embed_image(fname: str) -> str:
    """读取图片并转为 base64 data URI，使 HTML 单文件自包含、不依赖相对路径。"""
    path = FIG_DIR / fname
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{data}"


def html_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    head = "".join(f"<th>{title}</th>" for _, title in columns)
    body = []
    for r in rows:
        cells = "".join(f"<td>{r.get(key, '')}</td>" for key, _ in columns)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def main() -> None:
    summary = load_json(METRIC_DIR / "summary.json")
    explore = load_json(METRIC_DIR / "explore_summary.json")

    reg_cols = [("模型", "模型"), ("MAE", "MAE"), ("RMSE", "RMSE"),
                ("R²", "R²"), ("解释方差", "解释方差")]
    clf_cols = [("模型", "模型"), ("Accuracy", "Accuracy"), ("Macro-F1", "Macro-F1"),
                ("Weighted-F1", "Weighted-F1"),
                ("F1_低供给(空站风险)", "F1 低供给"), ("F1_供给适中", "F1 适中"),
                ("F1_供给充足", "F1 充足")]

    fig_blocks = []
    for fname, title in FIGURES:
        uri = embed_image(fname)
        fig_blocks.append(
            f'<figure><img src="{uri}" alt="{title}"><figcaption>{title}</figcaption></figure>'
        )

    city_counts = explore["city_counts"]
    label_counts = explore["label_counts"]
    missing = explore["missing"]
    missing_text = "；".join(f"{k}：{v}" for k, v in missing.items()) or "无缺失"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>城市共享单车站点供给状态预测 — 实验报告</title>
<style>
  :root {{ --ink:#1f2933; --muted:#52606d; --line:#e4e7eb; --bg:#f7f8fa; --accent:#2b6cb0; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:"Microsoft YaHei","PingFang SC",sans-serif; color:var(--ink); background:var(--bg); line-height:1.7; }}
  .wrap {{ max-width:1080px; margin:0 auto; padding:32px 24px 64px; }}
  h1 {{ font-size:28px; margin:0 0 8px; }}
  h2 {{ font-size:21px; margin:36px 0 14px; padding-bottom:6px; border-bottom:2px solid var(--accent); }}
  .meta {{ color:var(--muted); font-size:14px; }}
  .meta a {{ color:var(--accent); }}
  .cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:18px 0; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px; }}
  .card .num {{ font-size:24px; font-weight:700; color:var(--accent); }}
  .card .lab {{ font-size:13px; color:var(--muted); }}
  table {{ border-collapse:collapse; width:100%; background:#fff; font-size:14px; margin:12px 0; }}
  th,td {{ border:1px solid var(--line); padding:8px 10px; text-align:center; }}
  th {{ background:#edf2f7; }}
  figure {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px; margin:16px 0; }}
  figure img {{ max-width:100%; display:block; margin:0 auto; }}
  figcaption {{ text-align:center; color:var(--muted); font-size:13px; margin-top:8px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  .note {{ background:#fffbeb; border-left:4px solid #ed8936; padding:12px 16px; border-radius:8px; font-size:14px; }}
  code {{ background:#edf2f7; padding:2px 6px; border-radius:4px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>城市共享单车站点供给状态预测与需求压力分析</h1>
  <p class="meta">方向：行业与公共服务中的机器学习（城市交通 / 慢行出行）　|　报告生成时间：{summary['generated_at'][:10]}　|　随机种子：{summary['random_state']}</p>
  <p class="meta">代码仓库：<a href="{REPO_URL}">{REPO_URL}</a>（本地路径：<code>{ROOT}</code>）</p>

  <div class="cards">
    <div class="card"><div class="num">{summary['n_train'] + summary['n_test']}</div><div class="lab">有效站点样本</div></div>
    <div class="card"><div class="num">{explore['n_cities']}</div><div class="lab">覆盖城市</div></div>
    <div class="card"><div class="num">{summary['n_train']}</div><div class="lab">训练集</div></div>
    <div class="card"><div class="num">{summary['n_test']}</div><div class="lab">测试集</div></div>
  </div>

  <h2>1. 项目概述与任务定义</h2>
  <p>本项目面向城市共享单车运营与市民出行服务，基于多源公开数据预测站点供给状态。
  给定站点属性、区位与城市级天气、时段信息，完成两项任务：</p>
  <ul>
    <li><strong>回归任务</strong>：预测可用车辆占容量比例 <code>bikes_ratio</code>（0~1），刻画连续供给水平；</li>
    <li><strong>分类任务</strong>：预测三分类标签 —— 低供给（空站风险，比例 &lt; 0.10）、供给适中（0.10~0.70）、供给充足（≥ 0.70）。</li>
  </ul>

  <h2>2. 数据来源与采集结果</h2>
  <table>
    <thead><tr><th>编号</th><th>数据源</th><th>入口 / 接口</th><th>采集方式</th><th>范围与数量</th><th>用途</th></tr></thead>
    <tbody>
      <tr><td>1</td><td>GBFS 共享单车站点信息与实时状态（4 个运营商）</td>
        <td>gbfs.citibikenyc.com / gbfs.capitalbikeshare.com / gbfs.bluebikes.com / gbfs.divvybikes.com</td>
        <td>Python 程序请求公开 JSON，按 station_id 合并落盘</td>
        <td>NYC / DC / Boston / Chicago 共 6016 个有效站点</td>
        <td>站点实体、容量、类型、租赁方式、坐标与观察基准状态</td></tr>
      <tr><td>2</td><td>Open-Meteo 气象预报 API</td>
        <td>api.open-meteo.com/v1/forecast</td>
        <td>按城市中心经纬度请求当前天气</td>
        <td>4 条城市级天气记录</td>
        <td>气温、湿度、体感温度、降水、天气代码、风速、气压</td></tr>
      <tr><td>3</td><td>sunrise-sunset.org 昼夜信息 API</td>
        <td>api.sunrise-sunset.org/json</td>
        <td>按经纬度与日期请求日出日落、昼长</td>
        <td>4 条城市级昼夜记录</td>
        <td>昼长、本地时段、距日出/日落时长、是否白天</td></tr>
    </tbody>
  </table>
  <p class="meta">城市分布：{ '；'.join(f'{k} {v}' for k, v in city_counts.items()) }。
  标签分布：{ '；'.join(f'{k} {v}' for k, v in label_counts.items()) }。缺失情况：{missing_text}。</p>

  <h2>3. 探索性分析</h2>
  <div class="grid">
    {''.join(fig_blocks[:4])}
  </div>
  <div class="grid">
    {''.join(fig_blocks[4:8])}
  </div>
  <p class="note">关键观察：站点容量多集中在 10~45 辆；供给比例呈两端偏低、中段集中的分布；
  "供给充足"样本少于其余两类，存在类别不平衡；城市级天气在快照时刻差异有限，气象类特征的区分度需要更多时段样本进一步检验。</p>

  <h2>4. 实验设置</h2>
  <ul>
    <li><strong>特征</strong>：容量、距中心距离、气温、湿度、体感温度、降水、天气代码、风速、气压、昼长、本地小时、距日出/日落时长、是否白天、租赁方式标记；类别特征（城市、站点类型、天气代码）独热编码，数值特征标准化。</li>
    <li><strong>划分</strong>：按标签分层抽样，训练集 80% / 测试集 20%，固定随机种子 {summary['random_state']}。</li>
    <li><strong>对照模型</strong>：均值回归 / 多数类基线；岭回归 / 逻辑回归；随机森林 / 梯度提升（HistGB）。</li>
    <li><strong>指标</strong>：回归 MAE、RMSE、R²；分类 Accuracy、Macro-F1、Weighted-F1、逐类 F1 与混淆矩阵。</li>
  </ul>

  <h2>5. 实验结果</h2>
  <h3>5.1 回归任务对比（测试集）</h3>
  {html_table(summary['regression_results'], reg_cols)}

  <h3>5.2 分类任务对比（测试集）</h3>
  {html_table(summary['classification_results'], clf_cols)}

  <div class="grid">
    {fig_blocks[8]}
    {fig_blocks[9]}
  </div>

  <h2>6. 结论与局限</h2>
  <ul>
    <li>最佳回归模型为 <strong>{summary['best_regressor']}</strong>，R² = {summary['regression_results'][0]['R²']}，MAE = {summary['regression_results'][0]['MAE']}，优于线性模型与无信息基线。</li>
    <li>最佳分类模型为 <strong>{summary['best_classifier']}</strong>，Accuracy = {summary['classification_results'][0]['Accuracy']}，Macro-F1 = {summary['classification_results'][0]['Macro-F1']}；对"低供给""供给适中"识别较好，"供给充足"类 F1 偏低，是后续改进重点。</li>
    <li>特征重要性显示：距城市中心距离、站点容量、站点类型与租赁方式是主要区分因素；气象与时段特征在本次单时刻、夜间快照中贡献有限。</li>
  </ul>
  <p class="note">局限：本次为单时刻截面快照，天气为城市级变量，时段区分度不足；后续可接入多时段历史快照形成时序样本、扩充城市数量，并针对少数类采用重采样或类别权重策略。</p>

  <h2>7. 复现说明</h2>
  <p>安装依赖后按顺序运行采集、整合、探索、建模与报告脚本（详见 <code>README.md</code>）：</p>
  <pre><code>pip install -r requirements.txt
python src/collect_gbfs.py
python src/collect_weather.py
python src/collect_daylight.py
python src/build_dataset.py
python src/explore.py
python src/train.py
python src/make_report.py</code></pre>
</div>
</body>
</html>"""

    out = ROOT / "reports" / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"HTML 报告已生成: {out}")


if __name__ == "__main__":
    main()
