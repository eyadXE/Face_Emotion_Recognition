# Facial Emotion Recognition: custom vs. prebuilt models

Pattern Recognition course project. We classify a face into one of **7 emotions** (angry, disgust, fear, happy, sad, surprise, neutral) using the **FER2013** dataset. Each team member compares one model we designed ourselves with one well-known pretrained model. A **Streamlit app** runs the models live on a webcam.

| Member | Custom model (trained from scratch) | Prebuilt model (ImageNet weights) |
|---|---|---|
| Eyad | Conv-transformer | ViT-S/16 |
| Zeyad | SE-ResNet | ResNet-50 |
| Amr | Gabor-CNN | VGG-16 |
| Fahd | Light CNN | EfficientNet-B0 |

## Results

Test set: 3,572 images. Each model was scored once, after all training and model choices were finished.

| Model | Type | Test accuracy | Macro F1 | Parameters | CPU time per face |
|---|---|---|---|---|---|
| ViT-S/16 | prebuilt | **69.8%** | **0.678** | 21.7M | 32 ms |
| Gabor-CNN | custom | 69.2% | 0.665 | 4.7M | **5 ms** |
| ResNet-50 | prebuilt | 68.8% | 0.671 | 23.5M | 34 ms |
| VGG-16 | prebuilt | 68.8% | 0.671 | 14.7M | 73 ms |
| EfficientNet-B0 | prebuilt | 68.0% | 0.672 | 4.0M | 15 ms |
| SE-ResNet | custom | 67.7% | 0.659 | 7.8M | 10 ms |
| Light CNN | custom | 67.6% | 0.650 | **0.8M** | 7 ms |
| Conv-transformer | custom | 67.2% | 0.645 | 3.3M | 5 ms |

The margin of error is about ±1.5 points, so most of these differences are not meaningful. Pretraining helped the transformer most (+2.7 points). For the CNN pairs, custom and prebuilt models are within about 1 point. The notebook explains these results.

## Project files

| File | What it is |
|---|---|
| `FER_Project.ipynb` | All experiments, with notes explaining the results |
| `app.py` | The Streamlit demo app |
| `models.py` | The 8 models |
| `data.py` | Dataset download, cleaning and preprocessing |
| `train.py` | One training function and one evaluation function, shared by all models |
| `diagrams.py` | Architecture diagrams shown in the app |
| `faces.py` | Face detection and cropping for the app |
| `weights/` | Trained models (`.pt`) and their training logs (`.json`) |
| `assets/` | Face detector model (YuNet) |
| `requirements.txt` | Python packages, with exact versions |

## Setup

You need **Python 3.13** (other versions are not tested), **Git** and about **5 GB of free disk space**. An NVIDIA GPU is optional.

```
git clone https://github.com/eyadXE/Face_Emotion_Recognition.git
cd Face_Emotion_Recognition
python -m venv .venv
```

Activate the environment:

```
# Windows (PowerShell)
.venv\Scripts\activate

# Linux
source .venv/bin/activate
```

Install the packages. This downloads about 3 GB, mostly PyTorch:

```
pip install -r requirements.txt
```

Check that PyTorch can see your GPU. `True` means the GPU will be used; `False` means the CPU will be used, which also works:

```
python -c "import torch; print(torch.cuda.is_available())"
```

`requirements.txt` installs a PyTorch build for CUDA 12.6 on purpose, because newer builds no longer support older cards such as the GTX 1050 Ti. Don't replace it with a plain `pip install torch`. On a Mac, remove the first three lines of `requirements.txt` and install `torch` and `torchvision` normally (CPU only).

## Run the demo app

```
streamlit run app.py
```

The app opens at http://localhost:8501. It works offline, because the trained models are included in `weights/`.

- **Live webcam:** turn on **Start camera**. If the wrong camera opens, change **Camera number** to 1.
- **Upload image:** works with one or more faces. Turn on **Compare all models** to see what every model predicts for the same face.
- **Model architecture:** a diagram of the selected model, with the real output size and parameter count of every stage.

Choose a model in the sidebar. The sidebar also shows whether the app is running on the GPU or the CPU. Gabor-CNN is the fastest model and among the most accurate, so it's a good default for live use.

## Run the notebook

Open `FER_Project.ipynb` in VS Code or Jupyter and choose the `.venv` environment as the kernel. Then run all cells.

- The first run downloads FER2013 (about 100 MB) from Kaggle. No Kaggle account is needed. The cleaned dataset is saved in `data/`.
- Trained models are loaded from `weights/`, so running the whole notebook takes only a few minutes.
- To train a model again, delete its two files from `weights/` (for example `gabor_cnn.pt` and `gabor_cnn.json`) and run the notebook. This needs an NVIDIA GPU: our training times on an RTX 3060 were about 12 to 25 minutes per custom model, and from about 15 minutes to 2 hours per prebuilt model (VGG-16 is the slowest).

## Troubleshooting

| Problem | Fix |
|---|---|
| "Could not open the camera" | Close other apps that use the camera (Teams, Zoom, Camera), or try camera number 1. |
| The app says "Running on: CPU" although there is an NVIDIA GPU | Update the NVIDIA driver, then check that the setup step above prints `True`. |
| `pip` cannot find `torch==2.8.0+cu126` | Check your Python version (3.13) and that you use the unchanged `requirements.txt`. |
| No trained models found | Make sure the `weights/` folder is next to `app.py`. |

## Credits

- **Dataset:** FER2013, from the ICML 2013 workshop "Challenges in Representation Learning" (downloaded from Kaggle).
- **Pretrained weights:** [timm](https://github.com/huggingface/pytorch-image-models) library.
- **Face detector:** YuNet from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo) (MIT license).
