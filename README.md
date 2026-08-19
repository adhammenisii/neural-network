# Corn / Maize Leaf Disease Classification

Image classification of corn (maize) leaf diseases, comparing a feed-forward
neural network (FFNN) against a convolutional neural network (CNN) across two
learning rates.

## Results

| Learning Rate | Model | Test Accuracy | Train Time |
|---------------|-------|---------------|------------|
| 0.001         | FFNN  | 81.88%        | 196.2 s    |
| 0.001         | CNN   | 87.76%        | 290.3 s    |
| 0.0005        | FFNN  | 81.40%        | 231.9 s    |
| 0.0005        | CNN   | **88.24%**    | 308.0 s    |

The CNN beats the FFNN by 6-7 points at both learning rates. The learning-rate
difference is within run-to-run noise, so the architecture gap is the reliable
finding. Trained on CPU.

Note: `random_split` and weight init are unseeded, so accuracies vary by a
couple of points between runs.

## Dataset

[Corn or Maize Leaf Disease Dataset](https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset)
by smaranjitghose - 4188 images across 4 classes:

| Class          | Images |
|----------------|--------|
| Blight         | 1146   |
| Common_Rust    | 1306   |
| Gray_Leaf_Spot | 574    |
| Healthy        | 1162   |

The dataset is **not** committed here (161 MB). Download it with the Kaggle API:

```bash
pip install kaggle
kaggle datasets download -d smaranjitghose/corn-or-maize-leaf-disease-dataset --unzip -p .
```

This produces a `data/` folder with one sub-folder per class, which is the
layout `torchvision.datasets.ImageFolder` expects:

```
data/
├── Blight/
├── Common_Rust/
├── Gray_Leaf_Spot/
└── Healthy/
```

The notebook auto-detects `data/` next to it, in the parent directory, or at a
path given by the `MAIZE_DATA_DIR` environment variable.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook neural_networks_project.ipynb
```

Then run all cells in order.

## Method

- Images resized to 32x32, normalized to mean/std 0.5
- Split 70% train / 15% validation / 15% test
- **FFNN**: 3072 -> 256 -> 128 -> 4, ReLU, dropout 0.3
- **CNN**: 3 conv blocks (32/64/128 channels, 3x3, max-pool) -> 128 -> 4, dropout 0.5
- Adam optimizer, cross-entropy loss, 10 epochs
