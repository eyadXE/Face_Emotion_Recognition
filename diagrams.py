"""Architecture diagrams for the GUI.

The text is written by hand, but the output shapes and parameter counts are
read from the real model, so the diagram always matches the code.
"""
import textwrap

import torch

# Colour of each kind of stage
COLORS = {"input": "#ececec", "conv": "#cce3fd", "attention": "#fddcc8", "fixed": "#c9f0e6", "output": "#ddd6f9"}
LEGEND = {"input": "input / preparation", "conv": "convolution", "attention": "uses attention",
          "fixed": "fixed filters (not trained)", "output": "classifier"}

INFO = {  # title, member, type, main idea
    "conv_transformer": ("Conv-transformer", "Eyad", "custom",
        "Convolutions find local details such as the edges of the eyes and mouth. Self-attention then relates distant parts of the face to each other."),
    "se_resnet": ("SE-ResNet", "Zeyad", "custom",
        "A residual network with channel attention: in every block the network learns which feature maps are useful for this face and turns the others down."),
    "gabor_cnn": ("Gabor-CNN", "Amr", "custom",
        "Classic pattern recognition plus deep learning: 40 fixed Gabor filters find lines and edges at 8 angles and 5 sizes, and a VGG-style CNN learns from them."),
    "light_cnn": ("Light CNN", "Fahd", "custom",
        "Each convolution is split into cheap steps (depthwise separable), so the network needs far fewer parameters."),
    "vit_s16": ("ViT-S/16", "Eyad", "prebuilt",
        "The image is cut into 16x16 patches and every patch looks at every other patch through self-attention. Pretrained on ImageNet."),
    "resnet50": ("ResNet-50", "Zeyad", "prebuilt",
        "A 50-layer network whose skip connections let the signal jump over blocks, which makes deep networks trainable. Pretrained on ImageNet."),
    "vgg16": ("VGG-16", "Amr", "prebuilt",
        "Simple stacks of 3x3 convolutions followed by max pooling. We use the batch-norm version and only its 13 convolutional layers. Pretrained on ImageNet."),
    "efficientnet_b0": ("EfficientNet-B0", "Fahd", "prebuilt",
        "Inverted residual blocks with channel attention, with depth, width and image size balanced for efficiency. Pretrained on ImageNet."),
}

_PREPARE = ("Prepare", "resize to 224x224, 3 channels", ["prepare"], "input")
_SCALE = ("Normalize", "scale pixel values", ["normalize"], "input")
_OUT = ("Classifier", "average + linear, 7 scores", ["classifier"], "output")


def _vgg(i, first, last):
    return (f"Conv block {i}", f"{2 if i < 3 else 3} x conv 3x3, max pool",
            [f"backbone.0.{k}" for k in range(first, last + 1)], "conv")


# Stages of each model: (title, description, modules inside the stage, kind)
STAGES = {
    "conv_transformer": [
        _SCALE,
        ("Conv stem", "5 conv layers, 48 to 12 pixels", ["conv_stem"], "conv"),
        ("To tokens", "144 tokens + positions", ["to_tokens"], "input"),
        ("Transformer", "4 self-attention blocks", ["transformer"], "attention"),
        _OUT],
    "se_resnet": [_SCALE, ("Stem", "conv 3x3", ["stem"], "conv")]
        + [(f"Stage {i}", "2 SE residual blocks", [f"stage{i}"], "attention") for i in range(1, 5)] + [_OUT],
    "gabor_cnn": [_SCALE, ("Gabor layer", "40 fixed filters + the image", ["gabor"], "fixed")]
        + [(f"Block {i}", "2 x conv 3x3, max pool", [f"block{i}"], "conv") for i in range(1, 5)] + [_OUT],
    "light_cnn": [_SCALE, ("Stem", "conv 3x3", ["stem"], "conv")]
        + [(f"Stage {i}", f"{n} light blocks", [f"stage{i}"], "conv") for i, n in zip(range(1, 5), (2, 3, 3, 2))] + [_OUT],
    "vit_s16": [
        _PREPARE,
        ("Patch embedding", "cut into 196 patches", ["backbone.patch_embed"], "conv"),
        ("Transformer", "12 self-attention blocks", ["backbone.blocks"], "attention"),
        ("Class token", "one summary of the face", ["backbone"], "input"),
        ("Classifier", "linear, 7 scores", ["classifier"], "output")],
    "resnet50": [_PREPARE, ("Stem", "conv 7x7, max pool", ["backbone.conv1", "backbone.bn1", "backbone.maxpool"], "conv")]
        + [(f"Stage {i}", f"{n} bottleneck blocks", [f"backbone.layer{i}"], "conv") for i, n in zip(range(1, 5), (3, 4, 6, 3))] + [_OUT],
    "vgg16": [_PREPARE, _vgg(1, 0, 6), _vgg(2, 7, 13), _vgg(3, 14, 23), _vgg(4, 24, 33), _vgg(5, 34, 43), _OUT],
    "efficientnet_b0": [
        _PREPARE,
        ("Stem", "conv 3x3", ["backbone.conv_stem", "backbone.bn1"], "conv"),
        ("Stages 1-3", "5 MBConv blocks", [f"backbone.blocks.{i}" for i in (0, 1, 2)], "attention"),
        ("Stages 4-5", "6 MBConv blocks", [f"backbone.blocks.{i}" for i in (3, 4)], "attention"),
        ("Stages 6-7", "5 MBConv blocks", [f"backbone.blocks.{i}" for i in (5, 6)], "attention"),
        ("Last conv", "conv 1x1", ["backbone.conv_head", "backbone.bn2"], "conv"),
        _OUT],
}

_TRANSFORMER_BLOCK = ["Self-attention\\n(+ skip)", "MLP on each token\\n(+ skip)"]
# Zoom into the main building block: (title, steps, has a skip connection around all steps)
BLOCKS = {
    "conv_transformer": ("one transformer block", _TRANSFORMER_BLOCK, False),
    "vit_s16": ("one transformer block", _TRANSFORMER_BLOCK, False),
    "se_resnet": ("one SE residual block", ["Conv 3x3", "Conv 3x3", "Channel attention\\n(weight each feature map)"], True),
    "gabor_cnn": ("one VGG block", ["Conv 3x3", "Conv 3x3", "Max pool\\n(half the size)"], False),
    "vgg16": ("one VGG block", ["Conv 3x3", "Conv 3x3", "Max pool\\n(half the size)"], False),
    "light_cnn": ("one light block", ["Conv 1x1\\n(4x wider)", "Depthwise conv 3x3\\n(one filter per channel)", "Conv 1x1\\n(narrow again)"], True),
    "resnet50": ("one bottleneck block", ["Conv 1x1\\n(narrow)", "Conv 3x3", "Conv 1x1\\n(wide)"], True),
    "efficientnet_b0": ("one MBConv block", ["Conv 1x1\\n(wider)", "Depthwise conv", "Channel attention", "Conv 1x1\\n(narrow)"], True),
}

_STYLE = ('rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.22; '
          'node [shape=box, style="rounded,filled", color="#8a8a8a", fontcolor="#191919", fontname="Helvetica", fontsize=13, margin="0.1,0.1"]; '
          'edge [color="#8a8a8a", fontcolor="#8a8a8a", fontname="Helvetica", fontsize=12, arrowsize=0.7];')


@torch.no_grad()
def stage_table(name, model):
    """Run one image through the model and record what comes out of every stage."""
    shapes, hooks = {}, []
    for title, _, modules, _ in STAGES[name]:
        def save(module, inputs, output, title=title):
            shapes[title] = tuple(output.shape[1:])
        hooks.append(model.get_submodule(modules[-1]).register_forward_hook(save))
    model.eval()
    model(torch.zeros(1, 1, 48, 48, device=next(model.parameters()).device))
    for hook in hooks:
        hook.remove()

    rows, counted = [], set()
    for title, text, modules, kind in STAGES[name]:
        params = 0
        for module in modules:
            for p in model.get_submodule(module).parameters():
                if id(p) not in counted:  # never count the same weights twice
                    counted.add(id(p))
                    params += p.numel()
        rows.append({"stage": title, "what it does": text, "output": " x ".join(map(str, shapes[title])),
                     "parameters": params, "kind": kind})
    return rows


def model_diagram(rows):
    """Graphviz text for the whole model."""
    lines = [f'input [label="Face\\n\\n48 x 48 gray", fillcolor="{COLORS["input"]}"];']
    previous = "input"
    for i, r in enumerate(rows):
        text = "\\n".join(textwrap.wrap(r["what it does"], 13))  # narrow boxes keep the text large
        lines.append(f's{i} [label="{r["stage"]}\\n\\n{text}\\n\\n{r["output"]}", fillcolor="{COLORS[r["kind"]]}"];')
        lines.append(f"{previous} -> s{i};")
        previous = f"s{i}"
    return "digraph {" + _STYLE + "".join(lines) + "}"


def block_diagram(name):
    """Graphviz text for the zoomed-in building block. Returns (title, graph)."""
    title, steps, skip = BLOCKS[name]
    lines = ['a [label="in", shape=circle, fillcolor="white", margin=0.03];',
             f'z [label="{"+" if skip else "out"}", shape=circle, fillcolor="white", margin=0.03];']
    previous = "a"
    for i, step in enumerate(steps):
        kind = "attention" if "ttention" in step else "conv"
        lines.append(f'b{i} [label="{step}", fillcolor="{COLORS[kind]}"]; {previous} -> b{i};')
        previous = f"b{i}"
    lines.append(f"{previous} -> z;")
    if skip:
        lines.append('a -> z [label="skip connection", style=dashed, constraint=false];')
    return title, "digraph {" + _STYLE + "".join(lines) + "}"
