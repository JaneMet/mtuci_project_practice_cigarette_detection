import argparse
from pathlib import Path
import yaml
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import load_yaml, set_seed, get_device, prepare_output_dirs
from src.eda import run_eda
from src.train import train_all_models, train_single_model
from src.evaluate import evaluate_trained_models, evaluate_single_model
from src.metrics import (
    save_metrics_table,
    save_model_comparison_plot,
    load_training_logs,
    save_training_curves,
    save_metrics_json,
)
from src.visualize import save_predictions


def fix_dataset_yaml(dataset_dir, data_yaml):
    dataset_dir = Path(dataset_dir)
    data_yaml = Path(data_yaml)

    dataset_yaml = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {
            0: "Cigarette",
            1: "null",
            2: "Person",
            3: "Smoke",
            4: "Vape",
        },
    }

    with open(data_yaml, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            dataset_yaml,
            file,
            allow_unicode=True,
            sort_keys=False,
        )

def run_hyperparameter_search(
    best_row,
    hyperparam_config,
    data_yaml,
    base_train_config,
    runs_dir,
    device,
):
    hp_section = hyperparam_config.get("hyperparameter_search", {})

    if not hp_section.get("enabled", False):
        print("Подбор гиперпараметров отключен.")
        return pd.DataFrame()

    rows = []

    base_model_weights = best_row["model"]
    base_model_type = best_row["type"]

    for hp in hp_section.get("experiments", []):
        exp_name = f"hyper_{hp['name']}"

        experiment = {
            "name": exp_name,
            "weights": base_model_weights,
            "type": base_model_type,
        }

        train_config = dict(base_train_config)
        train_config["lr0"] = hp.get("lr0", train_config.get("lr0", 0.001))
        train_config["imgsz"] = hp.get("imgsz", train_config.get("imgsz", 640))
        train_config["batch"] = hp.get("batch", train_config.get("batch", 4))
        train_config["epochs"] = hp.get("epochs", train_config.get("epochs", 2))

        train_result = train_single_model(
            experiment=experiment,
            data_yaml=data_yaml,
            train_config=train_config,
            runs_dir=runs_dir,
            device=device,
        )

        eval_row = evaluate_single_model(
            experiment_name=train_result["experiment"],
            model_weights=train_result["weights_path"],
            model_type=train_result["type"],
            data_yaml=data_yaml,
            runs_dir=runs_dir,
            device=device,
            imgsz=train_config["imgsz"],
            batch=train_config["batch"],
        )

        eval_row["model"] = base_model_weights
        eval_row["type"] = base_model_type
        eval_row["lr0"] = train_config["lr0"]
        eval_row["imgsz"] = train_config["imgsz"]
        eval_row["batch"] = train_config["batch"]
        eval_row["epochs"] = train_config["epochs"]
        eval_row["training_time_sec"] = train_result["training_time_sec"]

        rows.append(eval_row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values("mAP50_95", ascending=False)


def save_hyperparam_plots(hyper_df, figures_dir, tables_dir):
    figures_dir = Path(figures_dir)
    tables_dir = Path(tables_dir)

    if hyper_df is None or hyper_df.empty:
        return

    hyper_df.to_csv(
        tables_dir / "hyperparameter_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(data=hyper_df, x="experiment", y="mAP50_95")
    plt.xticks(rotation=30, ha="right")
    plt.title("Влияние гиперпараметров на mAP50-95")
    plt.xlabel("Эксперимент")
    plt.ylabel("mAP50-95")
    plt.tight_layout()
    plt.savefig(figures_dir / "hyperparams_map50_95.png", dpi=300)
    plt.close()

    if "lr0" in hyper_df.columns and "imgsz" in hyper_df.columns:
        plt.figure(figsize=(8, 5))
        sns.scatterplot(data=hyper_df, x="lr0", y="mAP50_95", hue="imgsz", s=120)
        plt.title("Зависимость mAP50-95 от learning rate и размера изображения")
        plt.xlabel("Learning rate")
        plt.ylabel("mAP50-95")
        plt.tight_layout()
        plt.savefig(figures_dir / "hyperparams_lr_imgsz_scatter.png", dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--experiment-config", required=True)
    parser.add_argument("--hyperparam-config", required=True)

    args = parser.parse_args()

    project_dir = Path(".").resolve()

    print("=" * 80)
    print("PROJECT DIR:", project_dir)
    print("=" * 80)

    dataset_config = load_yaml(args.dataset_config)
    experiment_config = load_yaml(args.experiment_config)
    hyperparam_config = load_yaml(args.hyperparam_config)

    seed = experiment_config.get("seed", 42)
    set_seed(seed)

    device = get_device(
        require_gpu=experiment_config.get("require_gpu", False)
    )

    output_dirs = prepare_output_dirs(
        experiment_config["paths"],
        project_dir=project_dir,
    )

    dataset_dir = project_dir / dataset_config["dataset_dir"]
    data_yaml = project_dir / dataset_config["data_yaml"]

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Датасет не найден: {dataset_dir}")

    print("Исправление data.yaml...")
    fix_dataset_yaml(dataset_dir, data_yaml)

    print("Запуск EDA...")
    dataset_counts, bbox_df, bbox_stats = run_eda(
        dataset_dir=dataset_dir,
        figures_dir=output_dirs["figures_dir"],
        tables_dir=output_dirs["tables_dir"],
    )

    train_config = experiment_config["train"]
    train_config["seed"] = seed

    print("Запуск обучения моделей...")
    training_results = train_all_models(
        experiments=experiment_config["models"],
        data_yaml=data_yaml,
        train_config=train_config,
        runs_dir=output_dirs["runs_dir"],
        device=device,
    )

    print("Запуск оценки моделей...")
    metrics_df = evaluate_trained_models(
        training_results=training_results,
        data_yaml=data_yaml,
        runs_dir=output_dirs["runs_dir"],
        device=device,
        imgsz=train_config["imgsz"],
        batch=train_config["batch"],
    )

    save_metrics_table(metrics_df, output_dirs["tables_dir"])
    save_model_comparison_plot(metrics_df, output_dirs["figures_dir"])

    print("Сохранение графиков обучения...")
    training_logs_df = load_training_logs(
        experiments=experiment_config["models"],
        runs_dir=output_dirs["runs_dir"],
    )

    save_training_curves(training_logs_df, output_dirs["figures_dir"])

    if metrics_df.empty:
        raise RuntimeError("Метрики пустые. Модели не обучились или не оценились.")

    best_row = metrics_df.iloc[0].to_dict()

    print("Лучшая модель после основного сравнения:")
    print(best_row)

    print("Запуск подбора гиперпараметров...")
    hyper_df = run_hyperparameter_search(
        best_row=best_row,
        hyperparam_config=hyperparam_config,
        data_yaml=data_yaml,
        base_train_config=train_config,
        runs_dir=output_dirs["runs_dir"],
        device=device,
    )

    save_hyperparam_plots(
        hyper_df=hyper_df,
        figures_dir=output_dirs["figures_dir"],
        tables_dir=output_dirs["tables_dir"],
    )

    if hyper_df is not None and not hyper_df.empty:
        combined = pd.concat([metrics_df, hyper_df], ignore_index=True, sort=False)
        combined = combined.sort_values("mAP50_95", ascending=False)
        final_best = combined.iloc[0].to_dict()
    else:
        final_best = best_row

    print("Итоговая лучшая модель:")
    print(final_best)

    print("Сохранение предсказаний лучшей модели...")
    save_predictions(
        best_model_type=final_best["type"],
        best_weights_path=final_best["weights_path"],
        dataset_dir=dataset_dir,
        predictions_dir=output_dirs["predictions_dir"],
        device=device,
        imgsz=train_config["imgsz"],
        conf=experiment_config["prediction"]["conf"],
        max_images=experiment_config["prediction"]["max_images"],
    )

    print("Сохранение metrics.json...")
    save_metrics_json(
        output_path=output_dirs["results_dir"] / "metrics.json",
        dataset_counts=dataset_counts,
        bbox_stats=bbox_stats,
        model_metrics_df=metrics_df,
        hyperparam_metrics_df=hyper_df,
        best_model=final_best,
    )

    print("=" * 80)
    print("ПАЙПЛАЙН УСПЕШНО ЗАВЕРШЕН")
    print(f"Итоговые метрики: {output_dirs['results_dir'] / 'metrics.json'}")
    print("=" * 80)


if __name__ == "__main__":
    main()