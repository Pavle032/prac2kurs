"""Прогон эпохи и вычисление метрик качества."""
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)


def run_epoch(model, loader, criterion, device, n_classes, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total_loss, ys, ps, probs = 0.0, [], [], []
    for x, y in loader:
        x = x.to(device); y = y.to(device).long().view(-1)
        with torch.set_grad_enabled(train):
            out = model(x); loss = criterion(out, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        total_loss += loss.item() * x.size(0)
        prob = torch.softmax(out, 1).detach().cpu().numpy()
        ys.extend(y.cpu().numpy()); ps.extend(prob.argmax(1)); probs.extend(prob)

    ys, ps, probs = np.array(ys), np.array(ps), np.array(probs)
    avg = "binary" if n_classes == 2 else "macro"
    metrics = {
        "loss": total_loss / len(loader.dataset),
        "acc": accuracy_score(ys, ps),
        "precision": precision_score(ys, ps, average=avg, zero_division=0),
        "recall": recall_score(ys, ps, average=avg, zero_division=0),
        "f1": f1_score(ys, ps, average=avg, zero_division=0),
    }
    try:
        metrics["auc"] = (roc_auc_score(ys, probs[:, 1]) if n_classes == 2
                          else roc_auc_score(ys, probs, multi_class="ovr"))
    except Exception:
        metrics["auc"] = float("nan")
    return metrics, ys, ps


def get_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)
