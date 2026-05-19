from pathlib import Path
import random

from src.train import create_model


def save_predictions(
    best_model_type,
    best_weights_path,
    dataset_dir,
    predictions_dir,
    device,
    imgsz=640,
    conf=0.25,
    max_images=10,
):
    dataset_dir = Path(dataset_dir)
    predictions_dir = Path(predictions_dir)
    best_weights_path = Path(best_weights_path)

    predictions_dir.mkdir(parents=True, exist_ok=True)

    if not best_weights_path.exists():
        raise FileNotFoundError(f"Файл весов лучшей модели не найден: {best_weights_path}")

    test_images_dir = dataset_dir / "test" / "images"

    if not test_images_dir.exists():
        print(f"Папка тестовых изображений не найдена: {test_images_dir}")
        return

    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    test_images = []

    for extension in image_extensions:
        test_images.extend(list(test_images_dir.glob(extension)))

    if not test_images:
        print(f"Тестовые изображения не найдены в папке: {test_images_dir}")
        return

    sample_size = min(max_images, len(test_images))
    sample_images = random.sample(test_images, sample_size)

    print(f"Сохраняем предсказания для {sample_size} изображений")
    print(f"Папка с предсказаниями: {predictions_dir / 'best_model_predictions'}")

    model = create_model(best_model_type, str(best_weights_path))

    model.predict(
        source=[str(path) for path in sample_images],
        imgsz=imgsz,
        conf=conf,
        device=device,
        save=True,
        project=str(predictions_dir),
        name="best_model_predictions",
        exist_ok=True,
    )