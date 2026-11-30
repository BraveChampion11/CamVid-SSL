# Experiment Configuration

## 1. Project Overview

**Project:** Improving Semantic Segmentation with Limited Pixel-Level Annotations

**Dataset:** CamVid

**Primary architecture:** EASegNet

**Semi-supervised method:** Mean Teacher

The project investigates whether semi-supervised learning can improve semantic
segmentation when only a limited proportion of training images have
pixel-level annotations.

The evaluated annotation budgets are 10%, 20%, and 30%.

---

## 2. Dataset Configuration

The CamVid dataset is divided into:

| Split | Number of images |
|---|---:|
| Training | 367 |
| Validation | 101 |
| Test | 233 |
| Total | 701 |

All images have an original resolution of 960 × 720 pixels.

### Selected classes

Eleven semantic classes are used:

| Class ID | Class |
|---:|---|
| 0 | Bicyclist |
| 1 | Building |
| 2 | Car |
| 3 | Column_Pole |
| 4 | Fence |
| 5 | Pedestrian |
| 6 | Road |
| 7 | Sidewalk |
| 8 | SignSymbol |
| 9 | Sky |
| 10 | Tree |

Pixels belonging to excluded classes are mapped to the ignore index 255.

### Input preprocessing

| Parameter | Configuration |
|---|---|
| Input dimensions | 480 × 360 pixels |
| Image channels | RGB |
| Image interpolation | Bilinear |
| Mask interpolation | Nearest neighbour |
| Normalization | ImageNet mean and standard deviation |
| Ignore index | 255 |

Image masks are converted to class-index masks before resizing.

---

## 3. Labeled Data Configuration

Three annotation budgets are evaluated using three random seeds.

| Budget | Labeled images | Unlabeled images |
|---|---:|---:|
| 10% | 37 | 330 |
| 20% | 73 | 294 |
| 30% | 110 | 257 |

Seeds:

- Seed 0
- Seed 1
- Seed 2

The labeled subsets are nested: the 10% subset is contained in the 20%
subset, which is contained in the 30% subset for each seed.

The validation and test sets are kept separate from the training subsets.

---

## 4. EASegNet Architecture

EASegNet is the project's custom lightweight segmentation architecture.

Its encoder is based on MobileNetV2, initialized with ImageNet-pretrained
weights.

The architecture includes:

- MobileNetV2 feature extraction.
- Atrous context module with depthwise-separable convolution branches.
- Multi-stage decoder with feature skip connections.
- Eleven-class segmentation prediction head.

The model contains approximately 2.30 million parameters.

The network produces full-resolution segmentation logits for the configured
480 × 360 input.

---

## 5. Supervised Training Configuration

| Parameter | Value |
|---|---|
| Model | EASegNet |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 4 |
| Training updates | 3000 |
| Scheduler | CosineAnnealingLR |
| Loss | CrossEntropyLoss |
| Ignore index | 255 |
| Training augmentation | Enabled |
| Validation augmentation | Disabled |

Experiments are conducted using 10%, 20%, and 30% labeled data with three
random seeds per budget.

The best checkpoint is selected using validation mIoU.

---

## 6. Mean Teacher Configuration

Mean Teacher uses a student network and an exponential-moving-average
teacher network.

Both networks use the EASegNet architecture.

| Parameter | Value |
|---|---|
| Student architecture | EASegNet |
| Teacher architecture | EASegNet |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 4 |
| Training updates | 3000 |
| EMA maximum decay | 0.99 |
| Confidence threshold | 0.70 |
| Unsupervised loss weight | 1.0 |
| Supervised-only warmup | First 500 updates |
| Loss | CrossEntropyLoss |
| Ignore index | 255 |

### Training procedure

During the first 500 updates, training uses the supervised objective only.

After warmup:

1. The teacher predicts pseudo-labels for weakly augmented unlabeled images.
2. The student receives strongly colour-augmented versions of those images.
3. Teacher predictions are converted into pseudo-labels.
4. Pixels below the confidence threshold are excluded from the
   unsupervised objective.
5. The student is optimized using supervised and unsupervised losses.
6. The teacher parameters are updated using exponential moving average.

The student network is used for validation and final test evaluation.

**Checkpoint note:** The saved Mean Teacher checkpoints use a confidence
threshold of 0.70. This is the value to report for the completed experiments.

---

## 7. Evaluation Metrics

The following metrics are used:

- Mean Intersection over Union (mIoU)
- Dice coefficient
- Boundary F1
- Pixel accuracy

Ground-truth pixels assigned to ignore index 255 are excluded from evaluation.

Boundary F1 uses a tolerance of two pixels at the 480 × 360 evaluation
resolution.

Metrics are computed over the dataset using accumulated class-level
confusion statistics or boundary counts, as appropriate.

---

## 8. Checkpoint Selection and Test Evaluation

The best checkpoint for each training run is selected according to validation
mIoU.

The final test evaluation uses:

- 10%, 20%, and 30% annotation budgets.
- Three seeds per budget.
- Supervised EASegNet checkpoints.
- Mean Teacher student checkpoints.
- All 233 CamVid test images.

The test set is not used for checkpoint selection or hyperparameter tuning.

A total of 18 checkpoints are evaluated:

- 9 supervised checkpoints.
- 9 Mean Teacher checkpoints.

---

## 9. Hardware and Efficiency Measurement

| Component | Configuration |
|---|---|
| GPU | NVIDIA RTX 4000 Ada |
| GPU memory | 20 GB |
| PyTorch | 2.15.0+cu132 |
| CUDA runtime | 13.2 |

Inference efficiency is measured using:

- Batch size: 1
- Input resolution: 480 × 360
- 50 warmup iterations
- 200 timed iterations
- CUDA synchronization
- `torch.inference_mode()`

The reported latency and throughput measurements are hardware-specific.
They demonstrate performance on the RTX 4000 Ada and do not establish
real-world performance on a mobile or embedded edge device.

---

## 10. Experimental Limitations

The experiments use three random seeds per annotation budget. Results are
reported descriptively; three seeds are insufficient to make strong claims
of statistical significance.

The SignSymbol class is severely underrepresented and obtains zero IoU
across the evaluated supervised and Mean Teacher configurations.

The Mean Teacher method does not outperform supervised EASegNet in test
mIoU at the evaluated annotation budgets.

The project does not include measurements on an actual mobile or embedded
edge device.

Any additional baseline results must use comparable dataset splits,
annotation budgets, input resolution, training conditions, and evaluation
metrics before direct comparisons are made.