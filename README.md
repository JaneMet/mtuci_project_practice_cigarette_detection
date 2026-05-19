# Детекция курения и связанных объектов на изображениях

## Описание проекта

Проект посвящён задаче детекции объектов, связанных с курением, на изображениях. Используются модели YOLOv8, YOLO11 и RT-DETR.

## Структура проекта

- `configs/` — конфигурационные файлы
- `src/` — исходный код пайплайна
- `train/`, `valid/`, `test/` — данные
- `results/` — итоговые таблицы, графики и метрики
- `runs/` — результаты обучения Ultralytics

## Установка

```bash
pip install -r requirements.txt

python -m src.pipeline --dataset-config configs/dataset.yaml --experiment-config configs/experiments.yaml --hyperparam-config configs/hyperparams.yaml