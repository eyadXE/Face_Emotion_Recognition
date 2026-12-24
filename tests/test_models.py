import numpy as np
import pytest
import torch

import diagrams
import models as M


@pytest.mark.parametrize("name", M.MODELS)
def test_model_returns_seven_scores_per_face(name):
    model = M.MODELS[name]().eval()
    with torch.inference_mode():
        assert model(torch.rand(2, 1, 48, 48)).shape == (2, 7)


@pytest.mark.parametrize("name", M.CUSTOM)
def test_custom_model_can_learn(name):
    """Every trainable weight must receive a gradient."""
    model = M.MODELS[name]().train()
    model(torch.rand(4, 1, 48, 48)).sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_gabor_filters_are_fixed_and_ignore_brightness():
    layer = M.GaborLayer()
    assert not list(layer.parameters())
    assert layer.filters.shape == (40, 1, 11, 11)
    np.testing.assert_allclose(layer.filters.sum(dim=(1, 2, 3)), 0, atol=1e-5)


@pytest.mark.parametrize("name", M.MODELS)
def test_diagram_counts_every_parameter(name):
    model = M.MODELS[name]()
    assert sum(r["parameters"] for r in diagrams.stage_table(name, model)) == M.count_parameters(model)
