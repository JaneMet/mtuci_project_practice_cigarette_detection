import json
from pathlib import Path
import pandas as pd

def load_metrics(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def main():
    main_metrics = load_metrics("results/metrics.json")
    test_metrics = load_metrics("results_rtdetr_test/metrics.json")

    rows = []

    # Для основного прогона (5 моделей)
    for item in main_metrics.get("model_comparison", []):
        rows.append({
            "run": "main",
            "experiment": item.get("experiment"),
            "model": item.get("model"),
            "type": item.get("type"),
            "precision": item.get("precision"),
            "recall": item.get("recall"),
            "mAP50": item.get("mAP50"),
            "mAP50_95": item.get("mAP50_95"),
            "f1": item.get("f1"),
            "training_time_sec": item.get("training_time_sec"),
        })

    # Для тестового прогона RT-DETR
    for item in test_metrics.get("model_comparison", []):
        rows.append({
            "run": "test",
            "experiment": item.get("experiment"),
            "model": item.get("model"),
            "type": item.get("type"),
            "precision": item.get("precision"),
            "recall": item.get("recall"),
            "mAP50": item.get("mAP50"),
            "mAP50_95": item.get("mAP50_95"),
            "f1": item.get("f1"),
            "training_time_sec": item.get("training_time_sec"),
        })

    if not rows:
        print("Ошибка: не найдено ни одной модели в файлах (ключ 'model_comparison' отсутствует или пуст).")
        return

    df = pd.DataFrame(rows)
    df = df.sort_values(["run", "mAP50_95"], ascending=[True, False])

    output_path = Path("results/final_comparison.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Сохранено {len(df)} записей в {output_path}")
    print("\nПервые 5 строк объединённой таблицы:")
    print(df.head())

if __name__ == "__main__":
    main()