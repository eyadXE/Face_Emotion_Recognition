"""One training function and one evaluation function, shared by all models."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from data import batches, class_weights

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS = Path(__file__).parent / "weights"


def to_tensors(split, device=DEVICE):
    """(images, labels) numpy arrays -> tensors on the device."""
    x, y = split
    return torch.as_tensor(x, device=device), torch.as_tensor(y, device=device).long()


@torch.no_grad()
def evaluate(model, split, batch_size=64):
    """Return accuracy, macro F1 and the predicted class of every image."""
    model.eval()
    x, y = to_tensors(split)
    pred = torch.cat([model(xb).argmax(1) for xb, _ in batches(x, y, batch_size)]).cpu().numpy()
    return {
        "acc": accuracy_score(split[1], pred),
        "f1": f1_score(split[1], pred, average="macro"),
        "pred": pred,
    }


def train(model, name, data, epochs, lr, batch_size=128, seed=42):
    """Train a model and keep the weights of the epoch with the best validation accuracy.

    The test split is never used here. Saves weights/<name>.pt and returns the history.
    """
    torch.manual_seed(seed)
    model.to(DEVICE)
    x, y = to_tensors(data["train"])
    weights = class_weights(data["train"][1]).to(DEVICE)
    steps = epochs * int(np.ceil(len(x) / batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler(DEVICE)  # mixed precision: faster, less GPU memory

    WEIGHTS.mkdir(exist_ok=True)
    path, best, history = WEIGHTS / f"{name}.pt", 0.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        start, total_loss, correct = time.time(), 0.0, 0
        for xb, yb in batches(x, y, batch_size, train=True):
            with torch.autocast(DEVICE):
                out = model(xb)
                loss = F.cross_entropy(out, yb, weight=weights, label_smoothing=0.1)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()

        val = evaluate(model, data["val"])
        history.append({
            "epoch": epoch, "loss": total_loss / len(x), "train_acc": correct / len(x),
            "val_acc": val["acc"], "val_f1": val["f1"], "seconds": time.time() - start,
        })
        if val["acc"] > best:
            best = val["acc"]
            torch.save(model.state_dict(), path)
        h = history[-1]
        print(f"epoch {epoch:3d}/{epochs}  loss {h['loss']:.3f}  train acc {h['train_acc']:.3f}  "
              f"val acc {h['val_acc']:.3f}  val F1 {h['val_f1']:.3f}  {h['seconds']:.0f}s")

    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return history


def train_or_load(build, name, data, epochs, lr, batch_size=128, seed=42):
    """Train once, then reuse the saved result. Delete weights/<name>.* to train again."""
    torch.manual_seed(seed)
    model = build()
    log = WEIGHTS / f"{name}.json"
    if log.exists():
        model.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location=DEVICE, weights_only=True))
        return model.to(DEVICE), json.loads(log.read_text())
    history = train(model, name, data, epochs, lr, batch_size, seed)
    log.write_text(json.dumps(history))
    return model, history
