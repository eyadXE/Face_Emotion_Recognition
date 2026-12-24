# Facial Emotion Recognition

[![CI](https://github.com/eyadXE/Face_Emotion_Recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/eyadXE/Face_Emotion_Recognition/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-ee4c2c)

**Can a small network designed for the task match a large pretrained one?** I designed four networks from scratch, fine-tuned four ImageNet models with the same pipeline, and compared them with proper statistics. The result runs as a live webcam app and as an HTTP API.

![The demo app: face detection, class probabilities and an occlusion explanation](docs/app.png)

## Key results

FER2013, 7 emotions, 3,572 test images after removing duplicates. Intervals are 95% bootstrap intervals.

| Model | Type | Accuracy | 95% interval | Macro F1 | Parameters |
|---|---|---|---|---|---|
| **Ensemble of all 8, calibrated** | soft voting | **72.8%** | 71.4 – 74.2 | **0.713** | 80.5M |
| Ensemble of the 4 custom models | soft voting | 71.1% | 69.5 – 72.5 | 0.692 | 16.6M |
| ViT-S/16 | pretrained | 69.8% | 68.4 – 71.3 | 0.678 | 21.7M |
| **Gabor-CNN** | custom | 69.2% | 67.7 – 70.6 | 0.665 | **4.7M** |
| VGG-16 | pretrained | 68.8% | 67.2 – 70.3 | 0.671 | 14.7M |
| ResNet-50 | pretrained | 68.8% | 67.3 – 70.2 | 0.671 | 23.5M |
| EfficientNet-B0 | pretrained | 67.9% | 66.3 – 69.4 | 0.671 | 4.0M |
| SE-ResNet | custom | 67.7% | 66.3 – 69.3 | 0.659 | 7.8M |
| Light CNN | custom | 67.6% | 66.1 – 69.2 | 0.650 | **0.8M** |
| Conv-transformer | custom | 67.1% | 65.6 – 68.6 | 0.645 | 3.3M |

What I take from this:

1. **A 4.7M-parameter custom network is statistically level with a 21.7M-parameter pretrained ViT.** The 0.6-point gap is not significant (exact McNemar test, p = 0.38). Its first layer is 40 fixed Gabor filters, so classic pattern recognition still earns its place.
2. **The ensemble gain is real.** It adds 3.0 points over the best single model (p < 0.000001). For comparison, the four custom models together score higher than the ViT, but that gap is not significant (p = 0.06), so I don't claim it.
3. **Averaging breaks calibration, and one number repairs it.** The ensemble is under-confident. A temperature fitted on the validation split cuts its expected calibration error from 0.091 to 0.021.
4. **Pretrained weights still need tuning.** Raising ResNet-50's learning rate from 1e-4 to 1e-3 added almost 4 points of validation accuracy.

<p>
  <img src="results/accuracy.png" width="49%" alt="Test accuracy with 95% intervals for every model">
  <img src="results/calibration.png" width="49%" alt="Reliability diagram of the ensemble before and after temperature scaling">
</p>

### Deployment

ONNX Runtime against PyTorch for one face, on 4 CPU threads (Intel i7-8750H, median of 200 runs). The outputs agree to within 2 × 10⁻⁶.

| Model | PyTorch | ONNX Runtime | Speed-up | File |
|---|---|---|---|---|
| Light CNN | 7.6 ms | **2.1 ms** | 3.6x | 3.2 MB |
| Gabor-CNN | 7.3 ms | 4.1 ms | 1.8x | 18.9 MB |
| Conv-transformer | 8.5 ms | 6.4 ms | 1.3x | 13.1 MB |
| SE-ResNet | 14.8 ms | 9.3 ms | 1.6x | 31.2 MB |

## How it works

```mermaid
flowchart LR
  A[Photo or webcam] --> B[YuNet<br/>face detector]
  B --> C[Crop, gray,<br/>48x48, CLAHE]
  C --> D[One model<br/>or all 8]
  D --> E[Temperature<br/>scaling]
  E --> F[7 calibrated<br/>probabilities]
  D -.-> G[Occlusion map:<br/>why this answer?]
```

Temperature scaling applies to the ensemble. Single models return their plain softmax, which label smoothing already keeps close to calibrated.

| Custom model | Idea |
|---|---|
| Gabor-CNN | 40 fixed Gabor filters (8 angles x 5 sizes) feed a VGG-style CNN |
| SE-ResNet | residual blocks with channel attention |
| Light CNN | inverted residual blocks with depthwise separable convolutions |
| Conv-transformer | a convolutional stem, then 4 self-attention blocks over 144 tokens |

**Decisions that keep the comparison honest**

- **Data leakage removed.** 692 training images also appeared in validation or test. I kept the evaluation copy and dropped the training copy, along with 12 blank images and every other exact duplicate.
- **One preprocessing function** is shared by training, evaluation, the app and the API, so there is no training/serving skew.
- **Imbalance** (16 to 1 between *happy* and *disgust*) is handled with square-root class weights, and macro F1 is reported next to accuracy.
- **Nothing is fitted on the test split.** Model choices and temperatures use validation data. The two ensembles were fixed in advance (all models, all custom models), not picked by score. They were added after the single models had been scored.

## Run it

```bash
git clone https://github.com/eyadXE/Face_Emotion_Recognition.git   # about 300 MB, trained weights included
cd Face_Emotion_Recognition
python3.13 -m venv .venv && source .venv/bin/activate               # Windows: .venv\Scripts\activate
pip install -r requirements.txt                                     # about 3 GB, mostly PyTorch with CUDA
```

| Command | What you get |
|---|---|
| `streamlit run app.py` | the demo: live webcam, photo upload, explanations, architecture diagrams |
| `uvicorn api:app` | the HTTP API, with interactive docs at http://localhost:8000/docs |
| `python evaluate.py` | every number and figure in *Key results* (downloads FER2013, about 100 MB) |
| `python export_onnx.py` | the ONNX models and the speed table |
| `python -m pytest` | the test suite, no dataset needed |

An NVIDIA GPU is optional. For the API only, on a CPU:

```bash
docker build -t fer . && docker run -p 8000:8000 fer
curl -F "file=@photo.jpg" "localhost:8000/predict?model=ensemble"
```

```json
{"model": "ensemble",
 "faces": [{"box": {"x": 169, "y": 66, "side": 107}, "emotion": "happy", "confidence": 0.905,
            "probabilities": {"angry": 0.009, "disgust": 0.036, "fear": 0.008, "happy": 0.905, "...": 0}}],
 "milliseconds": 74.4}
```

## Project structure

| File | What it does |
|---|---|
| [`models.py`](models.py) | the 8 models |
| [`data.py`](data.py) | download, cleaning, preprocessing, augmentation |
| [`train.py`](train.py) | one training loop for every model: AdamW, one-cycle schedule, mixed precision, label smoothing |
| [`evaluate.py`](evaluate.py) | bootstrap intervals, McNemar tests, calibration, ensembles |
| [`explain.py`](explain.py) | occlusion sensitivity, which works for CNNs and transformers alike |
| [`inference.py`](inference.py) | prediction code shared by the app and the API |
| [`app.py`](app.py), [`api.py`](api.py) | the Streamlit demo and the FastAPI service |
| [`export_onnx.py`](export_onnx.py) | ONNX export, equivalence check and benchmark |
| [`FER_Project.ipynb`](FER_Project.ipynb) | the full experiment log, with the reasoning behind each step |
| [`tests/`](tests) | unit, model and API tests, run by CI on every push |

## Limitations

- Each model was trained once, with one seed. The intervals cover the sampling of test images, not the variation between training runs.
- Custom models trained for 60 epochs and pretrained ones for 15, so this compares practical recipes, not equal budgets.
- FER2013 has noisy labels: 56 duplicated pictures carry two different emotions. *Fear* is the hardest class for every model.
- FER2013 differs from webcam images, so expect lower accuracy live. I have not measured performance across age, gender or ethnicity.
- The model classifies a facial **expression**, not what a person feels. It should not be used to make decisions about people.

## Credits

Dataset: FER2013, from the ICML 2013 workshop "Challenges in Representation Learning". Pretrained weights: [timm](https://github.com/huggingface/pytorch-image-models). Face detector: YuNet, from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) (MIT). Demo photo: Eileen Collins, NASA (public domain).

**Author:** Eyad Magdy · [Portfolio](https://eyadXE.github.io) · [GitHub](https://github.com/eyadXE)
