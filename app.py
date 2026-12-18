"""Streamlit demo. Run with:  streamlit run app.py"""
import json
import sys
import time

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

import diagrams
import faces
from data import CLASSES, preprocess, to_input
from models import MODELS, count_parameters
from train import DEVICE, WEIGHTS

st.set_page_config(page_title="Facial Emotion Recognition", page_icon="🙂", layout="wide")


# ---------- loading and prediction ----------
@st.cache_resource(show_spinner="Loading model...")
def load_model(name):
    model = MODELS[name]()
    model.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()


@st.cache_resource
def load_detector():
    return faces.create_detector()


def predict(model, crops):
    """RGB face crops -> one row of 7 probabilities per face."""
    x = np.stack([preprocess(c) for c in crops])
    with torch.no_grad():
        return model(to_input(x).to(DEVICE)).softmax(1).cpu().numpy()


def show_probabilities(probs, place=st):
    """Horizontal bars, always in the same order so they are easy to follow live."""
    top = probs.argmax()
    rows = ""
    for i, (name, p) in enumerate(zip(CLASSES, probs)):
        weight, opacity = (700, 1) if i == top else (400, 0.45)
        rows += (f'<div style="display:flex;align-items:center;gap:10px;margin:7px 0;font-weight:{weight}">'
                 f'<span style="width:72px">{name}</span>'
                 f'<div style="flex:1;background:rgba(128,128,128,.18);border-radius:4px;height:14px">'
                 f'<div style="width:{p:.1%};background:#257de0;opacity:{opacity};height:14px;border-radius:4px"></div></div>'
                 f'<span style="width:44px;text-align:right">{p:.0%}</span></div>')
    place.markdown(rows, unsafe_allow_html=True)


# ---------- sidebar ----------
# A model is ready when its training log exists (it is written when training ends).
ready = [n for n in MODELS if (WEIGHTS / f"{n}.json").exists() and (WEIGHTS / f"{n}.pt").exists()]
if not ready:
    st.error("No trained models found. Copy the `weights` folder next to app.py, or train the models in the notebook.")
    st.stop()


def label(name):
    title, _, kind, _ = diagrams.INFO[name]
    return f"{kind.capitalize()}: {title}"


with st.sidebar:
    st.header("Model")
    name = st.selectbox("Choose a model", ready, format_func=label)
    model = load_model(name)
    history = json.loads((WEIGHTS / f"{name}.json").read_text())
    left, right = st.columns(2)
    left.metric("Parameters", f"{count_parameters(model) / 1e6:.1f} M")
    right.metric("Val. accuracy", f"{max(h['val_acc'] for h in history):.1%}")
    st.caption(f"Member: {diagrams.INFO[name][1]}")
    st.caption(f"Running on: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}")
    if len(ready) < len(MODELS):
        st.caption(f"{len(ready)} of {len(MODELS)} models are trained.")

title, _, _, idea = diagrams.INFO[name]
st.title("Facial Emotion Recognition")
view = st.segmented_control("View", ["Live webcam", "Upload image", "Model architecture"],
                            default="Live webcam", label_visibility="collapsed") or "Live webcam"


# ---------- views ----------
def show_architecture():
    st.subheader(title)
    st.write(idea)
    rows = diagrams.stage_table(name, model)
    st.graphviz_chart(diagrams.model_diagram(rows), width="stretch")
    used = dict.fromkeys(r["kind"] for r in rows)
    st.markdown(" &nbsp; ".join(
        f'<span style="display:inline-block;width:12px;height:12px;border:1px solid #8a8a8a;border-radius:3px;'
        f'background:{diagrams.COLORS[k]}"></span> {diagrams.LEGEND[k]}' for k in used), unsafe_allow_html=True)
    st.caption("The last line in each box is the output size: channels x height x width, or tokens x features in a transformer.")

    block_title, graph = diagrams.block_diagram(name)
    st.subheader(f"Zoom in: {block_title}")
    st.graphviz_chart(graph, width="content")

    with st.expander("Layer details"):
        st.dataframe(pd.DataFrame(rows).drop(columns="kind"), hide_index=True, width="stretch")


def show_upload():
    file = st.file_uploader("Choose a photo with one or more faces", type=["jpg", "jpeg", "png", "webp"])
    if file is None:
        return
    image = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
    boxes = faces.find_faces(load_detector(), image)
    if not boxes:
        st.warning("No face found. Using the middle of the picture as the face.")
        side = min(image.shape[:2])
        boxes = [((image.shape[1] - side) // 2, (image.shape[0] - side) // 2, side)]
    crops = [faces.crop(image, b) for b in boxes]
    probs = predict(model, crops)

    drawn = image.copy()
    for i, (box, p) in enumerate(zip(boxes, probs)):
        number = f"{i + 1}: " if len(boxes) > 1 else ""
        faces.draw(drawn, box, f"{number}{CLASSES[p.argmax()]} {p.max():.0%}")
    left, right = st.columns([3, 2], gap="large")
    left.image(drawn, width="stretch")
    with right:
        k = 0
        if len(boxes) > 1:
            k = st.selectbox("Face", range(len(boxes)), format_func=lambda i: f"Face {i + 1}")
        st.subheader(f"{CLASSES[probs[k].argmax()].capitalize()} ({probs[k].max():.0%})")
        show_probabilities(probs[k])
        st.image(preprocess(crops[k]), caption="What the model sees (48x48)", width=120)

    if len(ready) > 1 and st.toggle("Compare all models on this face"):
        table = []
        for n in ready:
            p = predict(load_model(n), [crops[k]])[0]
            table.append({"model": diagrams.INFO[n][0], "type": diagrams.INFO[n][2],
                          "prediction": CLASSES[p.argmax()], "confidence": f"{p.max():.0%}"})
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")


def show_webcam():
    left, right = st.columns([3, 2], gap="large")
    with right:
        running = st.toggle("Start camera")
        camera = st.number_input("Camera number", 0, 5, 0, help="Try 1 if the wrong camera opens.")
        headline, bars, speed = st.empty(), st.empty(), st.empty()
    picture = left.empty()
    if not running:
        picture.info("Turn on the camera to see live predictions.")
        return

    capture = cv2.VideoCapture(int(camera), cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    try:
        if not capture.isOpened():
            picture.error("Could not open the camera. Close other apps that use it, or try another camera number.")
            return
        detector, smooth, fps, last = load_detector(), None, 0.0, time.time()
        while True:
            ok, frame = capture.read()
            if not ok:
                picture.error("The camera stopped sending images.")
                return
            frame = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)  # mirror view
            boxes = faces.find_faces(detector, frame)
            if boxes:
                probs = predict(model, [faces.crop(frame, b) for b in boxes])
                # Average the main face over recent frames, so the label does not flicker.
                smooth = probs[0] if smooth is None else 0.7 * smooth + 0.3 * probs[0]
                probs[0] = smooth
                for box, p in zip(boxes, probs):
                    faces.draw(frame, box, f"{CLASSES[p.argmax()]} {p.max():.0%}")
                headline.subheader(f"{CLASSES[smooth.argmax()].capitalize()} ({smooth.max():.0%})")
                show_probabilities(smooth, bars)
            else:
                smooth = None
                headline.subheader("No face found")
                bars.empty()
            picture.image(frame, width="stretch")
            now = time.time()
            fps, last = 0.9 * fps + 0.1 / max(now - last, 1e-3), now
            speed.caption(f"{fps:.0f} frames per second")
    finally:
        capture.release()  # also runs when the user switches view or turns the camera off


if view == "Model architecture":
    show_architecture()
elif view == "Upload image":
    show_upload()
else:
    show_webcam()
