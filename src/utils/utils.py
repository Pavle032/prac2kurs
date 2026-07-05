"""Вспомогательные функции: воспроизводимость, конфиг, визуализация."""
import os
import random
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    """Фиксация случайности для воспроизводимости экспериментов."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str = "configs/default.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_loss_curves(histories: dict, out_path: str):
    plt.figure(figsize=(8, 5))
    for name, h in histories.items():
        plt.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], marker="o", label=name)
    plt.xlabel("Эпоха"); plt.ylabel("Validation loss")
    plt.title("Кривые валидационного loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out_path, dpi=130); plt.close()


def plot_metrics_bar(results: dict, model_order, out_path: str):
    metrics = ["acc", "precision", "recall", "f1", "auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "AUC"]
    x = np.arange(len(model_order)); w = 0.15
    plt.figure(figsize=(11, 5))
    for i, m in enumerate(metrics):
        plt.bar(x + i * w, [results[n][m] for n in model_order], w, label=labels[i])
    plt.xticks(x + 2 * w, model_order, rotation=12)
    plt.ylim(0, 1.05); plt.ylabel("Значение")
    plt.title("Сравнение моделей по метрикам (тест)")
    plt.legend(ncol=5); plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(out_path, dpi=130); plt.close()


def ensure_dirs(results_dir: str):
    os.makedirs(os.path.join(results_dir, "plots"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "logs"), exist_ok=True)
