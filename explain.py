"""Occlusion sensitivity: which parts of the face does a prediction depend on?

A gray patch slides over the 48x48 face. Where covering the face lowers the probability
of the predicted emotion, the model was relying on that area. The method only needs
predictions, so it works the same way for the CNNs and for the transformers.
"""
import cv2
import numpy as np
import torch

from data import IMG_SIZE, to_input


@torch.inference_mode()
def occlusion_map(model, face, patch=12, stride=4, batch_size=32):
    """48x48 preprocessed uint8 face -> (class index, 48x48 map). Positive = the area supports the class."""
    device = next(model.parameters()).device
    base = to_input(face[None]).to(device)
    probs = model(base).softmax(1)[0]
    target = int(probs.argmax())

    corners = [(r, c) for r in range(0, IMG_SIZE - patch + 1, stride) for c in range(0, IMG_SIZE - patch + 1, stride)]
    covered = base.repeat(len(corners), 1, 1, 1)
    for i, (r, c) in enumerate(corners):
        covered[i, :, r:r + patch, c:c + patch] = base.mean()
    after = torch.cat([model(b).softmax(1)[:, target] for b in covered.split(batch_size)])
    drops = (probs[target] - after).cpu().numpy()

    total, count = np.zeros((IMG_SIZE, IMG_SIZE)), np.zeros((IMG_SIZE, IMG_SIZE))
    for (r, c), drop in zip(corners, drops):
        total[r:r + patch, c:c + patch] += drop
        count[r:r + patch, c:c + patch] += 1
    return target, total / count


def overlay(face, heat, size=240):
    """Colour the areas the prediction relied on over the enlarged gray face (RGB)."""
    big = cv2.cvtColor(cv2.resize(face, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
    strength = np.clip(heat, 0, None)
    strength = cv2.resize((strength / max(strength.max(), 1e-8)).astype(np.float32), (size, size))
    colour = cv2.cvtColor(cv2.applyColorMap((strength * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    alpha = 0.65 * strength[..., None]
    return (big * (1 - alpha) + colour * alpha).astype(np.uint8)
