1. Project Title
- Improving Semantic Segmentation with Limited Pixel-Level Annotations
2. Project Overview
Explain:
- The semantic segmentation problem.
- Why pixel-level annotations are expensive.
- What you investigate using limited labeled data.
3. Research Objectives
- Compare supervised and semi-supervised segmentation.
- Study performance at 10%, 20%, and 30% labeled-data budgets.
- Evaluate performance across three random seeds.
4.Methods
Include three entries:
1. Supervised EASegNet — MobileNetV2 encoder with Atrous Context Module and progressive decoder.
2. Mean Teacher EASegNet — student–teacher framework using EMA, weak/strong augmentation, confidence-masked pseudo-labels, and a 0.70 confidence threshold.
3. Supervised LRASPP — LRASPP architecture with MobileNetV3-Large backbone, trained as an additional supervised baseline.
5. Dataset
Include:
- CamVid dataset.
- 367 training images.
- 101 validation images.
- 233 test images.
- 11 selected classes.
- Ignore index: 255.
6. Experimental Setup
Include:
- Labeled-data budgets: 10%, 20%, 30%.
- Seeds: 0, 1, 2.
- Optimizer: AdamW.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Batch size: 4.
- Training updates: 3,000.
- Input resolution: 480 × 360.
- Experimental Comparisons
Model	Method	Backbone
EASegNet	Supervised	MobileNetV2
EASegNet	Mean Teacher	MobileNetV2
LRASPP	Supervised	MobileNetV3-Large
7.Results
Keep the existing EASegNet results table. Add a separate LRASPP results table only after its experiments have been completed.

For the final comparison, show:
- Test mIoU
- Dice
- Pixel accuracy
- Boundary F1
- Mean ± standard deviation across three seeds
