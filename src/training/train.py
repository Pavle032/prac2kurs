"""Логика обучения одной модели."""
import time
import torch
import torch.nn as nn

from src.models.models import build_model, count_params_m
from src.evaluation.metrics import run_epoch
from src.utils.utils import set_seed


def train_model(name, train_loader, val_loader, test_loader, n_classes, device, cfg):
    set_seed(cfg["seed"])
    model = build_model(name, n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_state = -1, None
    t0 = time.time()
    for ep in range(1, cfg["epochs"] + 1):
        tr, _, _ = run_epoch(model, train_loader, criterion, device, n_classes, optimizer)
        va, _, _ = run_epoch(model, val_loader, criterion, device, n_classes, None)
        history["train_loss"].append(tr["loss"]); history["val_loss"].append(va["loss"])
        history["val_acc"].append(va["acc"]); history["val_f1"].append(va["f1"])
        print(f"[{name}] эпоха {ep}/{cfg['epochs']} | "
              f"train_loss={tr['loss']:.3f} val_loss={va['loss']:.3f} "
              f"val_acc={va['acc']:.3f} val_f1={va['f1']:.3f}")
        if va["f1"] > best_f1:
            best_f1 = va["f1"]
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    train_time = time.time() - t0
    test_metrics, y_true, y_pred = run_epoch(model, test_loader, criterion, device, n_classes, None)
    test_metrics["train_time_s"] = round(train_time, 1)
    test_metrics["params_M"] = round(count_params_m(model), 1)
    return model, history, test_metrics, (y_true, y_pred)
