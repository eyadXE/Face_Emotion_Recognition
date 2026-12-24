import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
import explain
import inference
from export_onnx import export, largest_difference, session
from models import light_cnn

client = TestClient(api.app)


def png(image):
    return cv2.imencode(".png", image)[1].tobytes()


def post(content, **params):
    return client.post("/predict", params=params, files={"file": ("photo.png", content, "image/png")})


@pytest.fixture
def one_face(monkeypatch):
    """The detector is tested separately, so here it always reports one box."""
    monkeypatch.setattr(inference.faces, "find_faces", lambda *_: [(20, 20, 100)])


PHOTO = png(np.random.default_rng(0).integers(0, 255, (160, 160, 3), dtype=np.uint8))


def test_health_lists_all_models():
    body = client.get("/health").json()
    assert body["status"] == "ok" and len(body["models"]) == 8


@pytest.mark.parametrize("model", ["gabor_cnn", "ensemble"])
def test_predict_returns_a_probability_per_emotion(one_face, model):
    face = post(PHOTO, model=model).json()["faces"][0]
    assert face["box"] == {"x": 20, "y": 20, "side": 100}
    assert sum(face["probabilities"].values()) == pytest.approx(1, abs=1e-4)
    assert face["confidence"] == max(face["probabilities"].values())


def test_photo_without_a_face_gives_an_empty_list():
    assert post(png(np.full((200, 200, 3), 127, np.uint8))).json()["faces"] == []


@pytest.mark.parametrize("content, params, status", [
    (b"not an image", {}, 415), (b"", {}, 415), (PHOTO, {"model": "../secret"}, 404)])
def test_bad_requests_are_refused(content, params, status):
    assert post(content, **params).status_code == status


def test_too_large_file_is_refused(monkeypatch):
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert post(PHOTO).status_code == 413


def test_occlusion_map_finds_the_only_area_that_matters():
    import torch

    class Corner(torch.nn.Module):
        """Class 2 wins when the top-left corner is bright. Nothing else counts."""
        def __init__(self):
            super().__init__()
            self.unused = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            out = torch.zeros(len(x), 7)
            out[:, 2] = 5 * x[:, 0, :12, :12].mean(dim=(1, 2))
            return out

    face = np.zeros((48, 48), np.uint8)
    face[:12, :12] = 255
    target, heat = explain.occlusion_map(Corner(), face)
    assert target == 2
    assert heat[:4, :4].mean() > 0.1 and abs(heat[24:, 24:]).max() < 1e-6
    assert explain.overlay(face, heat).shape == (240, 240, 3)


def test_onnx_export_matches_pytorch(tmp_path):
    model = light_cnn().eval()
    export(model, tmp_path / "light.onnx")
    assert largest_difference(model, session(tmp_path / "light.onnx")) < 1e-4
