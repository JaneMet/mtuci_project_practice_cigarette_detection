@echo off
call .venv\Scripts\activate
python -m src.pipeline --dataset-config configs/dataset.yaml --experiment-config configs/experiments.yaml --hyperparam-config configs/hyperparams.yaml
pause