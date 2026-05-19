from pathlib import Path
import time

from ultralytics import YOLO, RTDETR


def create_model(model_type, weights):
    model_type = str(model_type).lower()

    if model_type in ["yolo", "yolov8", "yolo11"]:
        return YOLO(weights)

    if model_type in ["rtdetr", "rt-detr", "detr", "transformer"]:
        return RTDETR(weights)

    raise ValueError(
        f"Неподдерживаемый тип модели: {model_type}. "
        f"Доступные типы: yolo, rtdetr"
    )


def train_single_model(
    experiment,
    data_yaml,
    train_config,
    runs_dir,
    device,
):
    runs_dir = Path(runs_dir)
    data_yaml = Path(data_yaml)

    experiment_name = experiment["name"]
    weights = experiment["weights"]
    model_type = experiment.get("type", "yolo")

    print("=" * 80)
    print(f"Обучение модели: {experiment_name}")
    print(f"Веса: {weights}")
    print(f"Тип: {model_type}")
    print("=" * 80)

    expected_best_weights = (
        runs_dir / "detect" / experiment_name / "weights" / "best.pt"
    )

    if expected_best_weights.exists():
        print(f"Модель уже обучена, пропускаем обучение: {expected_best_weights}")

        return {
            "experiment": experiment_name,
            "model": weights,
            "type": model_type,
            "weights_path": str(expected_best_weights),
            "training_time_sec": 0.0,
            "skipped": True,
        }

    model = create_model(model_type, weights)

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": train_config.get("epochs", 2),
        "imgsz": train_config.get("imgsz", 640),
        "batch": train_config.get("batch", 4),
        "patience": train_config.get("patience", 2),
        "workers": train_config.get("workers", 0),
        "project": str(runs_dir / "detect"),
        "name": experiment_name,
        "exist_ok": True,
        "device": device,
        "seed": train_config.get("seed", 42),
        "plots": train_config.get("plots", True),
        "optimizer": train_config.get("optimizer", "auto"),
    }

    if "lr0" in train_config:
        train_kwargs["lr0"] = train_config["lr0"]

    if "weight_decay" in train_config:
        train_kwargs["weight_decay"] = train_config["weight_decay"]

    if "momentum" in train_config:
        train_kwargs["momentum"] = train_config["momentum"]

    start_time = time.time()

    model.train(**train_kwargs)

    training_time_sec = time.time() - start_time

    if not expected_best_weights.exists():
        raise FileNotFoundError(
            f"После обучения не найден файл весов: {expected_best_weights}"
        )

    return {
        "experiment": experiment_name,
        "model": weights,
        "type": model_type,
        "weights_path": str(expected_best_weights),
        "training_time_sec": training_time_sec,
        "skipped": False,
    }


def train_all_models(
    experiments,
    data_yaml,
    train_config,
    runs_dir,
    device,
):
    results = []

    for experiment in experiments:
        result = train_single_model(
            experiment=experiment,
            data_yaml=data_yaml,
            train_config=train_config,
            runs_dir=runs_dir,
            device=device,
        )

        results.append(result)

    return results