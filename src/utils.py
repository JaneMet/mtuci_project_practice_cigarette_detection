from pathlib import Path
import random
import yaml
import numpy as np
import torch


def load_yaml(path):
    path = Path(path)

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(require_gpu=True):
    if torch.cuda.is_available():
        print(f"GPU доступен: {torch.cuda.get_device_name(0)}")
        return 0

    message = "GPU не найден. Запуск будет выполнен на CPU."

    if require_gpu:
        raise RuntimeError(
            "GPU не найден, но в configs/experiments.yaml указано require_gpu: true. "
            "Либо подключи GPU, либо временно поставь require_gpu: false."
        )

    print(message)
    return "cpu"


def prepare_output_dirs(paths_config, project_dir="."):
    project_dir = Path(project_dir)

    output_dirs = {}

    for key, value in paths_config.items():
        output_dirs[key] = ensure_dir(project_dir / value)

    return output_dirs