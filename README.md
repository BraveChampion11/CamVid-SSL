# Improving Semantic Segmentation with Limited Pixel-Level Annotations

## 1. Project Overview

This project investigates semantic segmentation under limited pixel-level annotation budgets. It compares supervised and semi-supervised learning approaches and evaluates how segmentation performance changes as the amount of labeled training data increases.

The experiments use the CamVid dataset and three labeled-data budgets: 10%, 20%, and 30%.

Three experimental configurations are evaluated:

1. Supervised EASegNet
2. Mean Teacher EASegNet
3. Supervised LRASPP with MobileNetV3-Large

Each configuration is evaluated using three random seeds.

## 2. Research Objectives

- Compare supervised and semi-supervised semantic segmentation.
- Investigate performance under different labeled-data budgets.
- Evaluate the effect of increasing labeled training data.
- Compare different segmentation architectures.
- Assess experimental consistency across three random seeds.

## 3. Methods and Models

### 3.1 Supervised EASegNet

- Architecture: EASegNet
- Encoder: MobileNetV2
- Components:
  - Atrous Context Module
  - Progressive decoder
- Training approach: Supervised learning.

### 3.2 Mean Teacher EASegNet

- Architecture: EASegNet
- Encoder: MobileNetV2
- Training approach: Mean Teacher semi-supervised learning.

Key components:

- Student and teacher networks.
- Exponential Moving Average (EMA).
- Weakly augmented teacher inputs.
- Strongly augmented student inputs.
- Confidence-masked pseudo-labels.
- Confidence threshold: 0.70.
- Supervised warmup: 500 updates.

### 3.3 Supervised LRASPP

- Architecture: Lite Reduced Atrous Spatial Pyramid Pooling (LRASPP).
- Backbone: MobileNetV3-Large.
- Training approach: Supervised learning.
- Output classes: 11.

LRASPP is included as an additional supervised segmentation baseline.

## 4. Dataset

The experiments use the CamVid semantic segmentation dataset.

| Dataset split | Number of images |
|---|---:|
| Training | 367 |
| Validation | 101 |
| Testing | 233 |
| **Total** | **701** |

### Selected Classes

The experiments use 11 semantic classes:

1. Bicyclist
2. Building
3. Car
4. Column_Pole
5. Fence
6. Pedestrian
7. Road
8. Sidewalk
9. SignSymbol
10. Sky
11. Tree

- Number of target classes: 11
- Ignore index: 255

## 5. Experimental Setup

### 5.1 Labeled-Data Budgets

| Budget | Number of labeled training images |
|---|---:|
| 10% | 37 |
| 20% | 73 |
| 30% | 110 |

Three random seeds are used:

- Seed 0
- Seed 1
- Seed 2

The labeled subsets are nested within each seed.

### 5.2 Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 4 |
| Training updates | 3,000 |
| Learning-rate scheduler | CosineAnnealingLR |
| Input resolution | 480 × 360 |
| Loss function (supervised) | CrossEntropyLoss |
| Ignore index | 255 |

The Mean Teacher configuration additionally uses:

| Parameter | Configuration |
|---|---|
| Confidence threshold | 0.70 |
| EMA maximum decay | 0.99 |
| Unsupervised loss weight | 1.0 |
| Warmup updates | 500 |
| Labeled batch size | 4 |
| Unlabeled batch size | 4 |

### 5.3 Experimental Comparisons

| Model | Learning approach | Backbone |
|---|---|---|
| EASegNet | Supervised | MobileNetV2 |
| EASegNet | Mean Teacher | MobileNetV2 |
| LRASPP | Supervised | MobileNetV3-Large |

The experiments consist of three labeled-data budgets and three seeds for each configuration.

**Total training runs: 27**

## 6. Evaluation Metrics

The models are evaluated using the following metrics:

- **Mean Intersection over Union (mIoU):** Measures the average overlap between predicted and ground-truth segmentation regions across evaluated classes.
- **Dice Coefficient:** Measures the overlap between predicted and ground-truth regions.
- **Pixel Accuracy:** Measures the proportion of correctly classified pixels.
- **Boundary F1-score:** Measures the agreement between predicted and ground-truth segmentation boundaries.

Results are reported as mean ± standard deviation across three random seeds.

## 7. Experimental Results

### 7.1 Test mIoU Comparison

The following table reports test mIoU averaged across three seeds.

| Labeled Data | Supervised EASegNet | Mean Teacher EASegNet | Supervised LRASPP |
|---|---:|---:|---:|
| 10% | 50.16% | 45.93% | 47.44% |
| 20% | 54.74% | 49.65% | 51.10% |
| 30% | 56.44% | 54.36% | 55.11% |

### 7.2 Supervised EASegNet Results

| Labeled Data | Test mIoU | Dice | Pixel Accuracy | Boundary F1 |
|---|---:|---:|---:|---:|
| 10% | 50.16 ± 2.02% | 59.38 ± 2.57% | 88.77 ± 0.85% | 39.51 ± 0.25% |
| 20% | 54.74 ± 3.04% | 64.64 ± 3.08% | 89.74 ± 1.39% | 42.89 ± 0.92% |
| 30% | 56.44 ± 2.03% | 66.73 ± 1.72% | 89.84 ± 1.44% | 44.36 ± 0.56% |

### 7.3 Mean Teacher EASegNet Results

| Labeled Data | Test mIoU | Dice | Pixel Accuracy | Boundary F1 |
|---|---:|---:|---:|---:|
| 10% | 45.93 ± 3.21% | 53.18 ± 3.72% | 88.37 ± 1.62% | 35.20 ± 0.67% |
| 20% | 49.65 ± 3.68% | 57.77 ± 4.77% | 89.43 ± 1.59% | 38.07 ± 3.98% |
| 30% | 54.36 ± 0.94% | 63.15 ± 1.31% | 90.81 ± 0.23% | 42.91 ± 0.54% |

### 7.4 Supervised LRASPP Results

| Labeled Data | Test mIoU | Dice | Pixel Accuracy | Boundary F1 |
|---|---:|---:|---:|---:|
| 10% | 47.44 ± 2.52% | 57.88 ± 2.34% | 85.71 ± 1.85% | 43.32 ± 1.06% |
| 20% | 51.10 ± 3.92% | 62.51 ± 4.21% | 86.46 ± 1.69% | 46.94 ± 1.05% |
| 30% | 55.11 ± 1.88% | 67.08 ± 1.53% | 87.61 ± 1.39% | 49.50 ± 1.99% |

### 7.5 Comparative Observations

- Supervised EASegNet achieves the highest test mIoU at all three labeled-data budgets.
- LRASPP achieves higher test mIoU than Mean Teacher EASegNet at all three budgets.
- All three configurations show higher test mIoU as the labeled-data budget increases.
- Mean Teacher EASegNet does not outperform its supervised EASegNet counterpart on test mIoU in these experiments.
- LRASPP achieves the highest Boundary F1-score among the three configurations at all three budgets.

These observations describe the results obtained under the implemented experimental configurations and should not be interpreted as universal conclusions about the architectures or learning methods.

## 8. Repository Structure

The repository contains the following main components:

```text
CamVid-SSL/
│
├── data/
│   ├── CamVid/
│   └── splits/
│
├── datasets/
│
├── models/
│
├── training/
│
├── evaluation/
│
├── inference/
│
├── checkpoints/
├── logs/
├── requirements.txt
└── README.md
```

Refer to the individual directories for dataset handling, model definitions, training scripts, evaluation utilities, and inference code.

## 9. Installation and Requirements

Clone the repository:

```bash
git clone https://github.com/BraveChampion11/CamVid-SSL.git
cd CamVid-SSL
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the CamVid dataset in the expected `data/CamVid/` directory structure before running the training or evaluation scripts.

## 10. Limitations

- Experiments use three random seeds per configuration.
- Mean Teacher does not outperform supervised EASegNet on test mIoU in the reported experiments.
- The supervised and Mean Teacher training loaders have a difference in `drop_last` behavior.
- The LRASPP experiments use a separate notebook-based dataset setup. Dataset encoding, class mapping, preprocessing, and split equivalence should be verified before interpreting all three configurations as a strictly controlled architectural comparison.
- Results are specific to the dataset, training configurations, and experimental setup used in this project.

## 11. References and Acknowledgements

- CamVid dataset and associated semantic segmentation resources.
- Relevant research literature on supervised semantic segmentation.
- Relevant research literature on Mean Teacher and semi-supervised learning.
- PyTorch and Torchvision implementations used in the experiments.
