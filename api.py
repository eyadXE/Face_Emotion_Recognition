"""HTTP API. Run with:  uvicorn api:app --port 8000   (interactive docs at /docs)"""
import time
from functools import lru_cache
from threading import Lock
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

import faces
from data import CLASSES
from inference import DEFAULT_MODEL, analyse, available_models, load_model, predict, predict_ensemble
from train import DEVICE

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000

app = FastAPI(title="Facial Emotion Recognition", version="1.0.0",
              description="Finds every face in a photo and classifies its expression into 7 emotions.")
_detector_lock = Lock()  # the OpenCV detector keeps state between calls


@lru_cache(maxsize=1)
def detector():
    return faces.create_detector()


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "models": available_models(), "classes": CLASSES}


@app.post("/predict")
def predict_image(file: Annotated[UploadFile, File(description="A JPEG, PNG or WebP photo")],
                  model: Annotated[str, Query(description="A model name from /health, or 'ensemble'")] = DEFAULT_MODEL):
    names = available_models()
    if model != "ensemble" and model not in names:
        raise HTTPException(404, f"Unknown model '{model}'. Choose one of: {', '.join(names)}, ensemble.")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 10 MB.")
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR) if content else None
    if image is None:
        raise HTTPException(415, "The file is not an image this service can read.")
    if image.shape[0] * image.shape[1] > MAX_PIXELS:
        raise HTTPException(413, "The image has more than 25 million pixels.")

    def predict_crops(crops):
        return predict_ensemble(crops) if model == "ensemble" else predict(load_model(model), crops)

    start = time.perf_counter()
    with _detector_lock:
        found = analyse(detector(), cv2.cvtColor(image, cv2.COLOR_BGR2RGB), predict_crops)
    return {"model": model, "faces": found, "milliseconds": round(1000 * (time.perf_counter() - start), 1)}
