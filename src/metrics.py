from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def make_json_serializable(obj):
    if isinstance(obj, dict):
        return {key: make_json_serializable(value) for key, value in obj.items()}

    if isinstance(obj, list):
        return [make_json_serializable(item) for item in obj]

    if isinstance(obj, tuple):
        return [make_json_serializable(item) for item in obj]

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    return obj


def save_metrics_table(metrics_df, tables_dir):
    tables_dir = Path(tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(
        tables_dir / "model_comparison_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )


def save_model_comparison_plot(metrics_df, figures_dir):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if metrics_df is None or metrics_df.empty:
        return

    plot_df = metrics_df.melt(
        id_vars=["experiment", "model"],
        value_vars=["mAP50", "mAP50_95", "precision", "recall", "f1"],
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(data=plot_df, x="experiment", y="value", hue="metric")
    plt.xticks(rotation=30, ha="right")
    plt.title("Сравнение моделей по метрикам")
    plt.xlabel("Эксперимент")
    plt.ylabel("Значение")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(figures_dir / "model_comparison_metrics.png", dpi=300)
    plt.close()


def load_training_logs(experiments, runs_dir):
    logs = []

    runs_dir = Path(runs_dir)

    for experiment in experiments:
        exp_name = experiment["name"]
        results_csv = runs_dir / "detect" / exp_name / "results.csv"

        if not results_csv.exists():
            print(f"Лог обучения не найден: {results_csv}")
            continue

        df = pd.read_csv(results_csv)
        df.columns = [column.strip() for column in df.columns]
        df["experiment"] = exp_name

        logs.append(df)

    if not logs:
        return pd.DataFrame()

    return pd.concat(logs, ignore_index=True)


def save_training_curves(training_logs_df, figures_dir):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if training_logs_df is None or training_logs_df.empty:
        return

    if "epoch" not in training_logs_df.columns:
        return

    loss_columns = [
        column for column in training_logs_df.columns
        if "loss" in column.lower()
    ]

    for loss_col in loss_columns:
        plt.figure(figsize=(10, 5))

        for exp_name in training_logs_df["experiment"].unique():
            exp_log = training_logs_df[training_logs_df["experiment"] == exp_name]
            plt.plot(exp_log["epoch"], exp_log[loss_col], label=exp_name)

        plt.title(f"Динамика {loss_col}")
        plt.xlabel("Epoch")
        plt.ylabel(loss_col)
        plt.legend()
        plt.tight_layout()

        safe_name = loss_col.replace("/", "_").replace(" ", "_")
        plt.savefig(figures_dir / f"loss_{safe_name}.png", dpi=300)
        plt.close()

    metric_columns = [
        column for column in training_logs_df.columns
        if any(name in column.lower() for name in ["map", "precision", "recall"])
    ]

    for metric_col in metric_columns:
        plt.figure(figsize=(10, 5))

        for exp_name in training_logs_df["experiment"].unique():
            exp_log = training_logs_df[training_logs_df["experiment"] == exp_name]
            plt.plot(exp_log["epoch"], exp_log[metric_col], label=exp_name)

        plt.title(f"Динамика {metric_col}")
        plt.xlabel("Epoch")
        plt.ylabel(metric_col)
        plt.legend()
        plt.tight_layout()

        safe_name = metric_col.replace("/", "_").replace(" ", "_")
        plt.savefig(figures_dir / f"training_metric_{safe_name}.png", dpi=300)
        plt.close()


def save_metrics_json(
    output_path,
    dataset_counts,
    bbox_stats,
    model_metrics_df,
    hyperparam_metrics_df,
    best_model,
):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "dataset": {
            "counts": dataset_counts.to_dict(orient="records")
            if dataset_counts is not None and not dataset_counts.empty
            else [],
            "bbox_statistics": bbox_stats.to_dict(orient="records")
            if bbox_stats is not None and not bbox_stats.empty
            else [],
        },
        "model_comparison": model_metrics_df.to_dict(orient="records")
        if model_metrics_df is not None and not model_metrics_df.empty
        else [],
        "hyperparameter_experiments": hyperparam_metrics_df.to_dict(orient="records")
        if hyperparam_metrics_df is not None and not hyperparam_metrics_df.empty
        else [],
        "best_model": best_model,
    }

    result = make_json_serializable(result)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)