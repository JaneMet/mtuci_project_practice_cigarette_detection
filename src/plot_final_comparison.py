import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    df = pd.read_csv("results/final_comparison.csv")

    # Только основной прогон
    main_df = df[df["run"] == "main"].copy()

    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = ["precision", "recall", "mAP50", "mAP50_95", "f1"]

    for metric in metrics:
        plt.figure(figsize=(10, 5))
        plt.bar(main_df["experiment"], main_df[metric])
        plt.xticks(rotation=30, ha="right")
        plt.ylabel(metric)
        plt.title(f"Comparison of models by {metric}")
        plt.tight_layout()
        plt.savefig(out_dir / f"comparison_{metric}.png", dpi=200)
        plt.close()

    # Отдельно сравнение базовой и тестовой RT-DETR
    rtdetr_df = df[df["experiment"].str.contains("rtdetr", case=False, na=False)].copy()

    if not rtdetr_df.empty:
        plt.figure(figsize=(10, 5))
        x = range(len(rtdetr_df))
        width = 0.18

        for i, metric in enumerate(["precision", "recall", "mAP50", "mAP50_95"]):
            plt.bar([v + i * width for v in x], rtdetr_df[metric], width=width, label=metric)

        plt.xticks([v + 1.5 * width for v in x], rtdetr_df["experiment"], rotation=20, ha="right")
        plt.ylabel("value")
        plt.title("RT-DETR: base vs test configuration")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "rtdetr_base_vs_test.png", dpi=200)
        plt.close()

    print("Графики сохранены в results/figures/")


if __name__ == "__main__":
    main()