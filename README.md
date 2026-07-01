# Multi-Modal Deepfake Detection

This repository contains a Jupyter notebook for training a multi-modal deepfake detector using:

- visual frame features from EfficientNet
- rPPG signal features from detected face regions
- audio mel-spectrogram features
- cross-modal attention and contrastive/consistency losses

## Project Structure

```text
.
├── multi_modal_deepfake_detection.ipynb
├── requirements.txt
└── README.md
```

## Dataset Layout

Place the dataset in the following format:

```text
data/
  real/
    video_1.mp4
    video_2.mp4
  fake/
    video_3.mp4
    video_4.mp4
```

The notebook also supports Google Drive paths in Colab. By default:

- Colab dataset path: `/content/drive/MyDrive/Final_Year_Project/Dataset`
- Local dataset path: `./data`
- Local cache path: `./cache`

You can override paths with environment variables:

```bash
DATA_ROOT=/path/to/dataset CACHE_DIR=/path/to/cache jupyter notebook
```

## Setup

Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

For CUDA builds of PyTorch, install the wheel that matches your CUDA version from the official PyTorch instructions.

## Running

Open the notebook:

```bash
jupyter notebook multi_modal_deepfake_detection.ipynb
```

Run cells in order. The notebook saves model checkpoints to `./checkpoints` and final artifacts to `./artifacts` unless `MODEL_DIR` or `EXPORT_DIR` are set.

## Notes

Large generated files are intentionally ignored by Git, including datasets, caches, checkpoints, model weights, and training artifacts.
