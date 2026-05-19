from pathlib import Path
import pandas as pd

from src.train import create_model


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def evaluate_single_model(
    experiment_name,
    model_weights,
    model_type,
    data_yaml,
    runs_dir,
    device,
    imgsz=640,
    batch=4,
):
    runs_dir = Path(runs_dir)
    data_yaml = Path(data_yaml)
    model_weights = Path(model_weights)

    if not model_weights.exists():
        raise FileNotFoundError(f"Файл весов не найден: {model_weights}")

    print("=" * 80)
    print(f"Оценка модели: {experiment_name}")
    print(f"Веса: {model_weights}")
    print(f"Тип: {model_type}")
    print("=" * 80)

    model = create_model(model_type, str(model_weights))

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(runs_dir / "detect"),
        name=f"{experiment_name}_eval",
        exist_ok=True,
        plots=True,
    )

    box = metrics.box

    speed = getattr(metrics, "speed", {}) or {}

    row = {
        "experiment": experiment_name,
        "model": str(model_weights),
        "type": model_type,
        "weights_path": str(model_weights),
        "precision": _safe_float(getattr(box, "mp", 0.0)),
        "recall": _safe_float(getattr(box, "mr", 0.0)),
        "mAP50": _safe_float(getattr(box, "map50", 0.0)),
        "mAP50_95": _safe_float(getattr(box, "map", 0.0)),
        "preprocess_ms": _safe_float(speed.get("preprocess", 0.0)),
        "inference_ms": _safe_float(speed.get("inference", 0.0)),
        "postprocess_ms": _safe_float(speed.get("postprocess", 0.0)),
    }

    return row


def evaluate_trained_models(
    training_results,
    data_yaml,
    runs_dir,
    device,
    imgsz=640,
    batch=4,
):
    rows = []

    for result in training_results:
        row = evaluate_single_model(
            experiment_name=result["experiment"],
            model_weights=result["weights_path"],
            model_type=result["type"],
            data_yaml=data_yaml,
            runs_dir=runs_dir,
            device=device,
            imgsz=imgsz,
            batch=batch,
        )

        row["training_time_sec"] = result.get("training_time_sec", 0.0)
        row["source_weights"] = result.get("model", "")

        rows.append(row)

    if not rows:
        return pd.DataFrame()

    metrics_df = pd.DataFrame(rows)

    if "mAP50_95" in metrics_df.columns:
        metrics_df = metrics_df.sort_values("mAP50_95", ascending=False)

    return metrics_df