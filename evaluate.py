"""Rigorous evaluation of the trained models. Run with:  python evaluate.py

Goes beyond a single accuracy number:
  - bootstrap 95% confidence intervals for accuracy and macro F1
  - exact McNemar tests: is the best model really better than the others?
  - calibration: expected calibration error before and after temperature scaling
  - soft-voting ensembles

Everything that is fitted (the temperatures) is fitted on the validation split. The
ensembles are fixed in advance (all models, all custom models), not picked by score.
Writes results/metrics.json and the figures in results/.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, f1_score

from data import CLASSES, batches, load_data
from models import CUSTOM, MODELS, count_parameters
from train import DEVICE, WEIGHTS, to_tensors

RESULTS = Path(__file__).parent / "results"
BLUE, ORANGE = "#257de0", "#f47230"


# ---------- metrics (pure functions, covered by tests) ----------
def softmax(logits, temperature=1.0):
    z = logits / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def calibration_bins(probs, y, n_bins=15):
    """Per confidence bin: (share of images, mean confidence, accuracy). Empty bins are skipped."""
    confidence, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    index = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    return [(m.mean(), confidence[m].mean(), correct[m].mean())
            for m in (index == b for b in range(n_bins)) if m.any()]


def expected_calibration_error(probs, y, n_bins=15):
    """Average gap between how sure the model is and how often it is right."""
    return float(sum(share * abs(conf - acc) for share, conf, acc in calibration_bins(probs, y, n_bins)))


def fit_temperature(logits, y):
    """The one number that minimises the validation loss when the logits are divided by it."""
    z, target = torch.tensor(logits, dtype=torch.float64), torch.as_tensor(y).long()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), target)
        loss.backward()
        return loss.detach()

    optimizer.step(closure)
    return float(log_t.detach().exp())


def bootstrap_interval(y, pred, metric, repeats=1000, seed=0):
    """95% interval of a metric when the test images are resampled with replacement."""
    rng = np.random.default_rng(seed)
    scores = [metric(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(repeats))]
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def mcnemar(y, pred_a, pred_b):
    """Exact p-value: do two models differ on the images where only one of them is right?"""
    a, b = pred_a == y, pred_b == y
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b).pvalue)


def accuracy(y, pred):
    return float((y == pred).mean())


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro", labels=range(len(CLASSES)), zero_division=0))


# ---------- running the models ----------
@torch.no_grad()
def get_logits(model, split, batch_size=64):
    x, y = to_tensors(split)
    return torch.cat([model(xb).float() for xb, _ in batches(x, y, batch_size)]).cpu().numpy()


def summarise(y, probs, extra):
    pred = probs.argmax(axis=1)
    return {**extra, "accuracy": accuracy(y, pred), "accuracy_ci95": bootstrap_interval(y, pred, accuracy),
            "macro_f1": macro_f1(y, pred), "macro_f1_ci95": bootstrap_interval(y, pred, macro_f1),
            "ece": expected_calibration_error(probs, y)}


# ---------- figures ----------
def plot_accuracy(report, path):
    rows = sorted([(n, r) for part in ("models", "ensembles") for n, r in report[part].items()],
                  key=lambda item: item[1]["accuracy"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (_, r) in enumerate(rows):
        color = {"custom": BLUE, "prebuilt": ORANGE}.get(r.get("type"), "#191919")
        ax.plot(np.array(r["accuracy_ci95"]) * 100, [i, i], color=color, lw=2)
        ax.plot(r["accuracy"] * 100, i, "o", color=color, ms=7)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.set(xlabel="test accuracy (%), with 95% bootstrap interval",
           title="Custom (blue), pretrained (orange), ensembles (black)")
    ax.grid(axis="x", color="#eeeeee")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reliability(raw, scaled, y, name, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, probs, title in zip(axes, (raw, scaled), ("before", "after temperature scaling")):
        bins = calibration_bins(probs, y)
        ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1)
        ax.plot([b[1] for b in bins], [b[2] for b in bins], "o-", color=BLUE)
        ax.set(title=f"{title}: ECE {expected_calibration_error(probs, y):.3f}", xlabel="confidence", xlim=(0, 1), ylim=(0, 1))
        ax.grid(color="#eeeeee")
    axes[0].set_ylabel("accuracy")
    fig.suptitle(f"Calibration of {name} on the test set")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y, pred, name, path):
    values = confusion_matrix(y, pred, normalize="true")
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "#191919")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="predicted", ylabel="true emotion", title=f"Confusion matrix: {name}")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    data = load_data()
    y_val, y_test = data["val"][1], data["test"][1]
    report = {"test_images": len(y_test), "models": {}, "ensembles": {}}
    raw, scaled, scaled_val = {}, {}, {}
    for name, build in MODELS.items():
        model = build()
        model.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=True))
        model.to(DEVICE).eval()
        logits = get_logits(model, data["test"])
        val_logits = get_logits(model, data["val"])
        temperature = fit_temperature(val_logits, y_val)
        scaled_val[name] = softmax(val_logits, temperature)
        raw[name], scaled[name] = softmax(logits), softmax(logits, temperature)
        report["models"][name] = summarise(y_test, raw[name], {
            "type": "custom" if name in CUSTOM else "prebuilt", "parameters": count_parameters(model),
            "temperature": temperature, "ece_scaled": expected_calibration_error(scaled[name], y_test)})
        del model
        torch.cuda.empty_cache()
        print(name, f"{report['models'][name]['accuracy']:.4f}")

    best = max(report["models"], key=lambda n: report["models"][n]["accuracy"])
    best_pred = raw[best].argmax(axis=1)
    for name in MODELS:
        if name != best:
            report["models"][name]["mcnemar_p_vs_best"] = mcnemar(y_test, best_pred, raw[name].argmax(axis=1))

    ensembles = {"ensemble (4 custom)": list(CUSTOM), "ensemble (all 8)": list(MODELS)}
    ensemble_probs, ensemble_scaled = {}, {}
    for name, members in ensembles.items():
        probs = ensemble_probs[name] = np.mean([scaled[m] for m in members], axis=0)
        # Averaging makes the ensemble under-confident, so it gets its own temperature.
        temperature = fit_temperature(np.log(np.mean([scaled_val[m] for m in members], axis=0)), y_val)
        ensemble_scaled[name] = softmax(np.log(probs), temperature)
        report["ensembles"][name] = summarise(y_test, probs, {
            "members": members, "temperature": temperature,
            "ece_scaled": expected_calibration_error(ensemble_scaled[name], y_test),
            "parameters": sum(report["models"][m]["parameters"] for m in members),
            "mcnemar_p_vs_best": mcnemar(y_test, best_pred, probs.argmax(axis=1))})

    RESULTS.mkdir(exist_ok=True)
    report["best_single_model"] = best
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_accuracy(report, RESULTS / "accuracy.png")
    full = "ensemble (all 8)"
    plot_reliability(ensemble_probs[full], ensemble_scaled[full], y_test, "the 8-model ensemble", RESULTS / "calibration.png")
    plot_confusion(y_test, ensemble_probs[full].argmax(axis=1), "ensemble of all 8", RESULTS / "confusion.png")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
