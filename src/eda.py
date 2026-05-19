from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def count_dataset_files(dataset_dir):
    dataset_dir = Path(dataset_dir)

    rows = []

    for split in ["train", "valid", "test"]:
        images_dir = dataset_dir / split / "images"
        labels_dir = dataset_dir / split / "labels"

        image_files = list(images_dir.glob("*.*")) if images_dir.exists() else []
        label_files = list(labels_dir.glob("*.txt")) if labels_dir.exists() else []

        rows.append(
            {
                "split": split,
                "images": len(image_files),
                "labels": len(label_files),
            }
        )

    return pd.DataFrame(rows)


def parse_yolo_labels(dataset_dir):
    dataset_dir = Path(dataset_dir)

    rows = []

    for split in ["train", "valid", "test"]:
        labels_dir = dataset_dir / split / "labels"

        if not labels_dir.exists():
            continue

        for label_path in labels_dir.glob("*.txt"):
            with open(label_path, "r", encoding="utf-8") as file:
                lines = file.readlines()

            for line in lines:
                parts = line.strip().split()

                if len(parts) != 5:
                    continue

                class_id, x_center, y_center, width, height = parts

                width = float(width)
                height = float(height)

                rows.append(
                    {
                        "split": split,
                        "label_file": label_path.name,
                        "class_id": int(class_id),
                        "x_center": float(x_center),
                        "y_center": float(y_center),
                        "width": width,
                        "height": height,
                        "area": width * height,
                    }
                )

    return pd.DataFrame(rows)


def save_dataset_count_plot(dataset_counts, figures_dir):
    figures_dir = Path(figures_dir)

    plt.figure(figsize=(7, 5))
    sns.barplot(data=dataset_counts, x="split", y="images")
    plt.title("Количество изображений по выборкам")
    plt.xlabel("Выборка")
    plt.ylabel("Количество изображений")
    plt.tight_layout()
    plt.savefig(figures_dir / "dataset_split_counts.png", dpi=300)
    plt.close()


def save_bbox_plots(bbox_df, figures_dir):
    figures_dir = Path(figures_dir)

    if bbox_df.empty:
        return

    plt.figure(figsize=(8, 5))
    sns.histplot(data=bbox_df, x="area", hue="split", bins=30, kde=True)
    plt.title("Распределение площади bounding boxes")
    plt.xlabel("Площадь bbox")
    plt.ylabel("Количество")
    plt.tight_layout()
    plt.savefig(figures_dir / "bbox_area_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=bbox_df, x="width", y="height", hue="split", alpha=0.7)
    plt.title("Ширина и высота bounding boxes")
    plt.xlabel("Ширина bbox")
    plt.ylabel("Высота bbox")
    plt.tight_layout()
    plt.savefig(figures_dir / "bbox_width_height_scatter.png", dpi=300)
    plt.close()


def run_eda(dataset_dir, figures_dir, tables_dir):
    dataset_counts = count_dataset_files(dataset_dir)
    bbox_df = parse_yolo_labels(dataset_dir)

    figures_dir = Path(figures_dir)
    tables_dir = Path(tables_dir)

    dataset_counts.to_csv(
        tables_dir / "dataset_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if not bbox_df.empty:
        bbox_df.to_csv(
            tables_dir / "bbox_statistics_raw.csv",
            index=False,
            encoding="utf-8-sig",
        )

        bbox_stats = (
            bbox_df.groupby("split")
            .agg(
                objects=("class_id", "count"),
                mean_width=("width", "mean"),
                mean_height=("height", "mean"),
                mean_area=("area", "mean"),
                median_area=("area", "median"),
            )
            .reset_index()
        )
    else:
        bbox_stats = pd.DataFrame()

    bbox_stats.to_csv(
        tables_dir / "bbox_statistics_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_dataset_count_plot(dataset_counts, figures_dir)
    save_bbox_plots(bbox_df, figures_dir)

    return dataset_counts, bbox_df, bbox_stats