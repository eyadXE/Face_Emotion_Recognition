"""Model loading and prediction, shared by the Streamlit app and the HTTP API."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import faces
from data import CLASSES, preprocess, to_input
from models import MODELS
from train import DEVICE, WEIGHTS

METRICS = Path(__file__).parent / "results" / "metrics.json"
DEFAULT_MODEL = "gabor_cnn"  # the fastest model, and the second most accurate


def available_models():
    """Models that finished training: both the weights and the training log exist."""
    return [n for n in MODELS if (WEIGHTS / f"{n}.json").exists() and (WEIGHTS / f"{n}.pt").exists()]


@lru_cache(maxsize=len(MODELS))
def load_model(name):
    model = MODELS[name]()
    model.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()


def best_validation_accuracy(name):
    return max(h["val_acc"] for h in json.loads((WEIGHTS / f"{name}.json").read_text()))


@lru_cache(maxsize=1)
def temperatures():
    """Calibration temperatures fitted on the validation split by evaluate.py."""
    report = json.loads(METRICS.read_text())
    return {n: r["temperature"] for part in ("models", "ensembles") for n, r in report[part].items()}


def rescale(probs, temperature):
    """Temperature scaling, applied to probabilities instead of logits (the result is the same)."""
    z = np.exp(np.log(np.clip(probs, 1e-12, 1)) / temperature)
    return z / z.sum(axis=1, keepdims=True)


@torch.inference_mode()
def predict(model, crops):
    """RGB face crops -> one row of 7 probabilities per face."""
    x = np.stack([preprocess(c) for c in crops])
    return model(to_input(x).to(DEVICE)).softmax(1).cpu().numpy()


def predict_ensemble(crops):
    """Soft voting over all 8 models, with calibrated confidence. Same recipe as evaluate.py."""
    t = temperatures()
    mean = np.mean([rescale(predict(load_model(n), crops), t[n]) for n in MODELS], axis=0)
    return rescale(mean, t["ensemble (all 8)"])


def analyse(detector, image, predict_crops):
    """Find every face in an RGB image and classify it. Biggest face first."""
    boxes = faces.find_faces(detector, image)
    if not boxes:
        return []
    probs = predict_crops([faces.crop(image, b) for b in boxes])
    return [{"box": {"x": x, "y": y, "side": side}, "emotion": CLASSES[p.argmax()], "confidence": float(p.max()),
             "probabilities": {c: float(v) for c, v in zip(CLASSES, p)}}
            for (x, y, side), p in zip(boxes, probs)]
