"""Точка входа в проект.

Примеры запуска:
    python main.py                  # обучить все модели из конфига
    python main.py --model resnet50 # обучить одну модель
"""
import os
import json
import argparse
import pandas as pd

from src.utils.utils import load_config, set_seed, get_device, ensure_dirs, \
    plot_loss_curves, plot_metrics_bar
from src.dataset.dataset import get_dataloaders
from src.training.train import train_model


def main():
    parser = argparse.ArgumentParser(description="Сравнение CV-моделей на PneumoniaMNIST")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None,
                        help="обучить только одну модель (имя из конфига)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    ensure_dirs(cfg["results_dir"])
    print("Устройство:", device)

    train_loader, val_loader, test_loader, n_classes, class_names = get_dataloaders(cfg)
    print("Классы:", class_names)

    model_names = [args.model] if args.model else cfg["models"]
    histories, results = {}, {}

    for name in model_names:
        print("=" * 60, "\nОбучение модели:", name, "\n", "=" * 60)
        _, hist, metrics, _ = train_model(
            name, train_loader, val_loader, test_loader, n_classes, device, cfg)
        histories[name] = hist
        results[name] = metrics
        print(f">>> ТЕСТ [{name}] acc={metrics['acc']:.3f} "
              f"f1={metrics['f1']:.3f} auc={metrics['auc']:.3f}\n")

    # Сохранение результатов
    logs = os.path.join(cfg["results_dir"], "logs")
    with open(os.path.join(logs, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    df = pd.DataFrame([
        {"Модель": n, "Accuracy": r["acc"], "Precision": r["precision"],
         "Recall": r["recall"], "F1": r["f1"], "AUC": r["auc"],
         "Параметров, M": r["params_M"], "Время обуч., с": r["train_time_s"]}
        for n, r in results.items()
    ]).sort_values("F1", ascending=False)
    df.to_csv(os.path.join(logs, "comparison_table.csv"), index=False)
    print(df.to_string(index=False))

    # Графики
    plots = os.path.join(cfg["results_dir"], "plots")
    if len(histories) > 1:
        plot_loss_curves(histories, os.path.join(plots, "loss_curves.png"))
        plot_metrics_bar(results, list(results.keys()),
                         os.path.join(plots, "metrics_comparison.png"))
    print("Готово. Результаты в каталоге", cfg["results_dir"])


if __name__ == "__main__":
    main()
