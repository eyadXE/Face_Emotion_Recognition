"""Find faces in a photo or webcam frame, and crop them the way FER2013 does."""
from pathlib import Path

import cv2
import numpy as np

DETECTOR_FILE = Path(__file__).parent / "assets" / "face_detection_yunet_2023mar.onnx"
# Measured on FER2013: the image side is about 0.95 x the height of the detected face.
CROP_SCALE = 0.95


def create_detector():
    return cv2.FaceDetectorYN.create(str(DETECTOR_FILE), "", (320, 320), 0.7)


def find_faces(detector, image, max_side=640):
    """Return square boxes (x, y, side) in an RGB image, biggest face first."""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))  # a smaller image is faster to search
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, found = detector.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    boxes = []
    for x, y, bw, bh in (found[:, :4] / scale if found is not None else []):
        side = max(int(bh * CROP_SCALE), 1)
        boxes.append((int(x + bw / 2 - side / 2), int(y + bh / 2 - side / 2), side))
    return sorted(boxes, key=lambda b: -b[2])


def crop(image, box):
    """Cut out a square box. Parts outside the image repeat the edge pixels."""
    x, y, side = box
    rows = np.clip(np.arange(y, y + side), 0, image.shape[0] - 1)
    cols = np.clip(np.arange(x, x + side), 0, image.shape[1] - 1)
    return image[rows][:, cols]


def draw(image, box, text):
    """Draw the box and its label on the image (in place)."""
    x, y, side = box
    size = max(image.shape[1] / 900, 0.6)
    thick = max(round(2 * size), 1)
    cv2.rectangle(image, (x, y), (x + side, y + side), (37, 125, 224), thick)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
    top = max(y - th - 12, 0)
    cv2.rectangle(image, (x, top), (x + tw + 12, top + th + 12), (37, 125, 224), -1)
    cv2.putText(image, text, (x + 6, top + th + 5), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick, cv2.LINE_AA)
