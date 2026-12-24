"""Export the custom models to ONNX, check them, and compare CPU speed with PyTorch.

    python export_onnx.py            # writes onnx/<model>.onnx and results/onnx.json
"""
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from models import CUSTOM
from train import WEIGHTS

ROOT = Path(__file__).parent


def export(model, path):
    """One file, with a free batch size, so several faces can be classified in one call."""
    path.parent.mkdir(exist_ok=True)
    torch.onnx.export(model, (torch.rand(2, 1, 48, 48),), str(path), input_names=["face"], output_names=["scores"],
                      dynamic_axes={"face": {0: "batch"}, "scores": {0: "batch"}}, opset_version=17, dynamo=False)


def session(path, threads=4):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def largest_difference(model, onnx_session, batch=8):
    x = torch.rand(batch, 1, 48, 48, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        return float(np.abs(model(x).numpy() - onnx_session.run(None, {"face": x.numpy()})[0]).max())


def median_ms(run, repeats=200, warm_up=20):
    times = []
    for i in range(repeats + warm_up):
        start = time.perf_counter()
        run()
        if i >= warm_up:
            times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


def main():
    torch.set_num_threads(4)
    rows, x = {}, torch.rand(1, 1, 48, 48)
    for name, build in CUSTOM.items():
        model = build()
        model.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=True))
        model.eval()
        path = ROOT / "onnx" / f"{name}.onnx"
        export(model, path)
        s = session(path)
        with torch.inference_mode():
            torch_ms = median_ms(lambda: model(x))
        onnx_ms = median_ms(lambda: s.run(None, {"face": x.numpy()}))
        rows[name] = {"max_difference": largest_difference(model, s), "pytorch_ms": round(torch_ms, 2),
                      "onnx_ms": round(onnx_ms, 2), "speedup": round(torch_ms / onnx_ms, 1),
                      "size_mb": round(path.stat().st_size / 1e6, 1)}
        print(name, rows[name])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "onnx.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
