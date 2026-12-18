"""The models. Every model takes N x 1 x 48 x 48 images in [0, 1] and returns 7 class scores.

Each custom model is a sequence of named stages, so it reads from top to bottom
and the GUI can draw its architecture.
"""
import math
from collections import OrderedDict
from functools import partial

import timm
import torch
import torch.nn.functional as F
from torch import nn

N_CLASSES = 7


class Normalize(nn.Module):
    """[0, 1] pixels -> roughly zero mean and unit variance."""

    def forward(self, x):
        return (x - 0.5) / 0.25


def conv_bn(a, b, kernel=3, stride=1, groups=1, act=nn.ReLU):
    """Convolution + batch norm + activation."""
    layers = [nn.Conv2d(a, b, kernel, stride, kernel // 2, groups=groups, bias=False), nn.BatchNorm2d(b)]
    return nn.Sequential(*layers, act()) if act else nn.Sequential(*layers)


def classifier(features, dropout):
    """Average every feature map to one number, then classify."""
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(features, N_CLASSES))


# ---------- Eyad: mini conv-transformer ----------
class ToTokens(nn.Module):
    """Turn the 12 x 12 feature map into 144 tokens and add a learned position to each."""

    def __init__(self, dim, n_tokens):
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)

    def forward(self, x):
        return x.flatten(2).transpose(1, 2) + self.position


class TransformerBlock(nn.Module):
    """Self-attention (tokens exchange information), then a small MLP on each token."""

    def __init__(self, dim, heads, dropout=0.1):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.drop(self.attention(y, y, y, need_weights=False)[0])
        return x + self.drop(self.mlp(self.norm2(x)))


class TokenClassifier(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, N_CLASSES))

    def forward(self, x):
        return self.layers(x.mean(dim=1))


def conv_transformer(dim=256):
    return nn.Sequential(OrderedDict(
        normalize=Normalize(),
        conv_stem=nn.Sequential(
            conv_bn(1, 64), conv_bn(64, 128, stride=2), conv_bn(128, 128), conv_bn(128, dim, stride=2), conv_bn(dim, dim)),
        to_tokens=ToTokens(dim, n_tokens=12 * 12),
        transformer=nn.Sequential(*[TransformerBlock(dim, heads=8) for _ in range(4)]),
        classifier=TokenClassifier(dim, dropout=0.3),
    ))


# ---------- Zeyad: SE-ResNet ----------
class SEBlock(nn.Module):
    """Residual block with channel attention (squeeze-and-excitation)."""

    def __init__(self, a, b, stride=1):
        super().__init__()
        self.conv = nn.Sequential(conv_bn(a, b, stride=stride), conv_bn(b, b, act=None))
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(b, b // 16, 1), nn.ReLU(), nn.Conv2d(b // 16, b, 1), nn.Sigmoid())
        same = a == b and stride == 1
        self.shortcut = nn.Identity() if same else conv_bn(a, b, kernel=1, stride=stride, act=None)

    def forward(self, x):
        y = self.conv(x)
        return F.relu(y * self.attention(y) + self.shortcut(x))


def se_resnet():
    return nn.Sequential(OrderedDict(
        normalize=Normalize(),
        stem=conv_bn(1, 64),
        stage1=nn.Sequential(SEBlock(64, 64), SEBlock(64, 64)),
        stage2=nn.Sequential(SEBlock(64, 128, stride=2), SEBlock(128, 128)),
        stage3=nn.Sequential(SEBlock(128, 256, stride=2), SEBlock(256, 256)),
        stage4=nn.Sequential(SEBlock(256, 384, stride=2), SEBlock(384, 384)),
        classifier=classifier(384, dropout=0.4),
    ))


# ---------- Amr: Gabor-CNN ----------
class GaborLayer(nn.Module):
    """40 fixed Gabor filters (8 orientations x 5 scales). They are never trained.

    The original image is kept as an extra channel, so nothing is lost: 41 channels out.
    """

    def __init__(self, size=11, orientations=8, wavelengths=(3, 4, 6, 8, 11)):
        super().__init__()
        r = torch.arange(size) - size // 2
        y, x = torch.meshgrid(r.float(), r.float(), indexing="ij")
        filters = []
        for wavelength in wavelengths:
            sigma = 0.5 * wavelength
            for k in range(orientations):
                angle = k * math.pi / orientations
                along = x * math.cos(angle) + y * math.sin(angle)
                across = -x * math.sin(angle) + y * math.cos(angle)
                g = torch.exp(-(along**2 + 0.25 * across**2) / (2 * sigma**2)) * torch.cos(2 * math.pi * along / wavelength)
                g = g - g.mean()  # ignore flat areas, respond only to edges and lines
                filters.append(g / g.norm())
        self.register_buffer("filters", torch.stack(filters).unsqueeze(1))

    def forward(self, x):
        x_padded = F.pad(x, [self.filters.shape[-1] // 2] * 4, mode="replicate")
        return torch.cat([x, F.conv2d(x_padded, self.filters)], dim=1)


def vgg_block(a, b):
    return nn.Sequential(conv_bn(a, b), conv_bn(b, b), nn.MaxPool2d(2), nn.Dropout2d(0.1))


def gabor_cnn():
    return nn.Sequential(OrderedDict(
        normalize=Normalize(),
        gabor=nn.Sequential(GaborLayer(), nn.BatchNorm2d(41)),
        block1=vgg_block(41, 64),
        block2=vgg_block(64, 128),
        block3=vgg_block(128, 256),
        block4=vgg_block(256, 512),
        classifier=classifier(512, dropout=0.5),
    ))


# ---------- Fahd: lightweight CNN ----------
class LightBlock(nn.Module):
    """Widen (1x1), filter each channel separately (3x3 depthwise), shrink (1x1)."""

    def __init__(self, a, b, stride=1, expand=4):
        super().__init__()
        wide = a * expand
        self.layers = nn.Sequential(
            conv_bn(a, wide, kernel=1, act=nn.SiLU),
            conv_bn(wide, wide, stride=stride, groups=wide, act=nn.SiLU),
            conv_bn(wide, b, kernel=1, act=None))
        self.residual = a == b and stride == 1

    def forward(self, x):
        y = self.layers(x)
        return x + y if self.residual else y


def light_cnn():
    return nn.Sequential(OrderedDict(
        normalize=Normalize(),
        stem=conv_bn(1, 32, act=nn.SiLU),
        stage1=nn.Sequential(LightBlock(32, 32), LightBlock(32, 32)),
        stage2=nn.Sequential(LightBlock(32, 64, stride=2), LightBlock(64, 64), LightBlock(64, 64)),
        stage3=nn.Sequential(LightBlock(64, 128, stride=2), LightBlock(128, 128), LightBlock(128, 128)),
        stage4=nn.Sequential(LightBlock(128, 160, stride=2), LightBlock(160, 160)),
        classifier=classifier(160, dropout=0.3),
    ))


# ---------- prebuilt models (ImageNet weights from timm) ----------
class Prepare(nn.Module):
    """48x48 gray -> 224x224 with 3 channels, normalised the way the backbone expects."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std


def prebuilt(timm_name, pretrained=False):
    """Pretrained backbone + a new classifier for our 7 emotions.

    pretrained=True downloads the ImageNet weights, which is only needed before training.
    """
    net = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
    cfg, features = net.pretrained_cfg, net.num_features
    if timm_name.startswith("vgg"):  # keep only the conv layers, not the huge dense layers
        net, features = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten()), 512
    return nn.Sequential(OrderedDict(
        prepare=Prepare(cfg["mean"], cfg["std"]),
        backbone=net,
        classifier=nn.Sequential(nn.Dropout(0.3), nn.Linear(features, N_CLASSES)),
    ))


# ---------- list used by the notebook and the GUI ----------
CUSTOM = {
    "conv_transformer": conv_transformer,
    "se_resnet": se_resnet,
    "gabor_cnn": gabor_cnn,
    "light_cnn": light_cnn,
}
PREBUILT = {
    "vit_s16": partial(prebuilt, "vit_small_patch16_224.augreg_in21k_ft_in1k"),
    "resnet50": partial(prebuilt, "resnet50.a1_in1k"),
    "vgg16": partial(prebuilt, "vgg16_bn.tv_in1k"),
    "efficientnet_b0": partial(prebuilt, "efficientnet_b0.ra_in1k"),
}
MODELS = {**CUSTOM, **PREBUILT}


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def stage_shapes(model):
    """List of (stage name, output shape, parameters) for a model made of named stages."""
    model.eval()
    x = torch.zeros(1, 1, 48, 48, device=next(model.parameters()).device)
    rows = []
    for name, stage in model.named_children():
        x = stage(x)
        rows.append((name, tuple(x.shape[1:]), count_parameters(stage)))
    return rows
