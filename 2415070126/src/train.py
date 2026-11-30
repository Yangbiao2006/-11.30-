# -*- coding: utf-8 -*-
"""建模与对比实验。

任务：
  回归：预测站点可用车辆占容量比例 bikes_ratio（0~1）
  分类：预测站点供给状态 label（低供给 / 适中 / 充足）

方法：基线参照（均值 / 多数类）+ 线性模型（Ridge / Logistic）+ 集成树模型（RF / HistGB）
评估：按 8:2 分层划分测试集；回归用 MAE、RMSE、R²；分类用 Accuracy、Macro-F1、Weighted-F1 与逐类 F1。
"""
import json
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, \
    HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error, root_mean_squared_error, r2_score, explained_variance_score,
    accuracy_score, f1_score, classification_report, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from config import (
    PROCESSED_DIR, FIG_DIR, METRIC_DIR, MODEL_DIR,
    RANDOM_STATE, TEST_SIZE, LABEL_NAMES,
)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 注意：不把当前观测到的车辆/车位数量及其比率作为特征，避免与目标同源造成“机械预测”；
# 模型仅使用站点属性、区位、城市级天气与昼夜时段等上下文特征。
NUMERIC_COLS = [
    "capacity", "distance_to_center_km",
    "temperature_2m", "relative_humidity_2m", "apparent_temperature",
    "precipitation", "wind_speed_10m", "pressure_msl", "day_length_hours",
    "local_hour", "hours_since_sunrise", "hours_to_sunset", "is_daylight",
    "has_key", "has_creditcard", "has_transitcard",
]
CAT_COLS = ["city", "station_type", "weather_code"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def regression_models() -> dict:
    return {
        "基线(训练集均值)": DummyRegressor(strategy="mean"),
        "岭回归 Ridge": Ridge(alpha=1.0),
        "随机森林 RF": RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
        "梯度提升 HistGB": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def classification_models() -> dict:
    return {
        "基线(多数类)": DummyClassifier(strategy="most_frequent"),
        "逻辑回归 Logistic": LogisticRegression(max_iter=2000),
        "随机森林 RF": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
        "梯度提升 HistGB": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def plot_confusion(cm, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns_heatmap(cm, ax)
    ax.set_title(f"混淆矩阵：{model_name}")
    ax.set_xlabel("预测标签"); ax.set_ylabel("真实标签")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_confusion_matrix.png", dpi=150)
    plt.close(fig)


def sns_heatmap(cm, ax):
    import seaborn as sns
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=ax)


def plot_feature_importance(pipe: Pipeline, model_name: str) -> None:
    model = pipe.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return
    pre = pipe.named_steps["preprocessor"]
    names = pre.get_feature_names_out()
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1][:20]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(names[order][::-1], imp[order][::-1], color="#4C78A8")
    ax.set_title(f"特征重要性 Top20：{model_name}")
    ax.set_xlabel("重要性")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "stations_features.csv")
    df["station_type"] = df["station_type"].fillna("unknown")

    X = df[NUMERIC_COLS + CAT_COLS]
    y_reg = df["bikes_ratio"].to_numpy()
    y_clf = df["label"].to_numpy()

    X_train, X_test, yreg_train, yreg_test, yclf_train, yclf_test = train_test_split(
        X, y_reg, y_clf, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_clf,
    )
    print(f"训练集 {len(X_train)} 条，测试集 {len(X_test)} 条")

    # ---------- 回归实验 ----------
    reg_rows = []
    reg_pipes = {}
    for name, model in regression_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, yreg_train)
        pred = np.clip(pipe.predict(X_test), 0, 1)
        row = {
            "模型": name,
            "MAE": round(mean_absolute_error(yreg_test, pred), 4),
            "RMSE": round(root_mean_squared_error(yreg_test, pred), 4),
            "R²": round(r2_score(yreg_test, pred), 4),
            "解释方差": round(explained_variance_score(yreg_test, pred), 4),
        }
        reg_rows.append(row)
        reg_pipes[name] = pipe
        print(f"[回归] {name}: MAE={row['MAE']} RMSE={row['RMSE']} R²={row['R²']}")

    reg_df = pd.DataFrame(reg_rows).sort_values("R²", ascending=False)
    reg_df.to_csv(METRIC_DIR / "regression_results.csv", index=False, encoding="utf-8-sig")
    best_reg_name = reg_df.iloc[0]["模型"]
    joblib.dump(reg_pipes[best_reg_name], MODEL_DIR / "best_regressor.joblib")
    # HistGB 不暴露 feature_importances_，用随机森林管道输出特征重要性 Top20
    plot_feature_importance(reg_pipes["随机森林 RF"], "随机森林 RF(回归)")

    # ---------- 分类实验 ----------
    clf_rows = []
    clf_pipes = {}
    reports = {}
    for name, model in classification_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, yclf_train)
        pred = pipe.predict(X_test)
        rep = classification_report(yclf_test, pred, target_names=LABEL_NAMES, output_dict=True)
        reports[name] = rep
        row = {
            "模型": name,
            "Accuracy": round(accuracy_score(yclf_test, pred), 4),
            "Macro-F1": round(f1_score(yclf_test, pred, average="macro"), 4),
            "Weighted-F1": round(f1_score(yclf_test, pred, average="weighted"), 4),
            "F1_" + LABEL_NAMES[0]: round(rep[LABEL_NAMES[0]]["f1-score"], 4),
            "F1_" + LABEL_NAMES[1]: round(rep[LABEL_NAMES[1]]["f1-score"], 4),
            "F1_" + LABEL_NAMES[2]: round(rep[LABEL_NAMES[2]]["f1-score"], 4),
        }
        clf_rows.append(row)
        clf_pipes[name] = pipe
        print(f"[分类] {name}: Accuracy={row['Accuracy']} Macro-F1={row['Macro-F1']}")

    clf_df = pd.DataFrame(clf_rows).sort_values("Macro-F1", ascending=False)
    clf_df.to_csv(METRIC_DIR / "classification_results.csv", index=False, encoding="utf-8-sig")
    best_clf_name = clf_df.iloc[0]["模型"]
    best_cm = confusion_matrix(yclf_test, clf_pipes[best_clf_name].predict(X_test))
    plot_confusion(best_cm, best_clf_name)
    joblib.dump(clf_pipes[best_clf_name], MODEL_DIR / "best_classifier.joblib")
    plot_feature_importance(clf_pipes["随机森林 RF"], "随机森林 RF(分类)")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "best_regressor": best_reg_name,
        "regression_results": reg_df.to_dict(orient="records"),
        "best_classifier": best_clf_name,
        "classification_results": clf_df.to_dict(orient="records"),
        "classification_report": reports,
        "feature_columns": NUMERIC_COLS + CAT_COLS,
    }
    (METRIC_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n最佳回归模型: {best_reg_name}；最佳分类模型: {best_clf_name}")
    print("结果已保存至:", METRIC_DIR)


if __name__ == "__main__":
    main()
