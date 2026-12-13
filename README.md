# Image Classification on Tiny ImageNet

A hybrid image-classification study comparing classical machine-learning classifiers trained on engineered or deep visual features for the 200-class Tiny ImageNet task.

## Overview

The project was part of an international AI competition. The objective is to classify images into **200 object categories** and compare two broad strategies:

1. A non-pretrained pipeline using flattened pixels, Incremental PCA, and classical classifiers.
2. A pretrained deep-feature pipeline using CNN feature extractors followed by classical machine-learning classifiers.

## Dataset

Tiny ImageNet contains:

- 200 object classes.
- 500 training images per class.
- 50 validation images per class.
- 50 test images per class, with hidden labels.

Because the official test labels were unavailable, the project split the validation set into two balanced subsets:

- 25 images per class (5,000 total) for validation.
- 25 images per class (5,000 total) for testing.

## Approach 1: No pretrained model

Images were kept at their native **64 × 64** resolution and flattened into vectors of 12,288 values (64 × 64 × 3).

Incremental PCA was fitted on the training data and reduced the representation to **300 principal components**, preserving approximately **84.23% of the total variance**.

Classical classifiers were trained on these features, including Logistic Regression, SVM, Random Forest, and an Artificial Neural Network.

The presentation reports low validation accuracy for this approach:

| Model | Reported accuracy |
|---|---:|
| Logistic Regression | 0.52% |
| Random Forest | 0.50–0.52% |
| SVM | 4% |
| ANN | 10–12% |

The report attributes the difficulty to limited per-class training data and the large number of classes.

## Approach 2: Pretrained deep features + classical ML

The second approach extracts image representations using pretrained CNN architectures and applies classical classifiers to those features.

The presentation describes:

- **EfficientNetB0:** 512-dimensional pretrained features and 1,280-dimensional features after fine-tuning.
- **ConvNeXt-Base:** 1,024-dimensional features.
- Image resizing to 224 × 224.
- Normalization using ImageNet mean and standard deviation.
- Random flips, rotations, and brightness-shift augmentation.
- Ten epochs of fine-tuning with progressive layer unfreezing.

## Best reported result

The best configuration reported in the presentation is:

**ConvNeXt-Base features + SVM — 88.76% accuracy.**

This hybrid approach outperformed several end-to-end CNN baselines in both accuracy and efficiency.

## Challenges and limitations

The project identifies:

- Memory and compute demands of high-dimensional feature extraction (1,024–1,280 dimensions).
- Scaling challenges when applying PCA and classical ML to large feature matrices.
- A relatively small evaluation subset of 50 images per class.
- Difficult examples involving occlusion, low contrast, or visually similar categories.

## Future work

The Future work would focus on evaluating the hybrid pipeline on larger and more diverse datasets, exploring Vision Transformers and other architectures, and studying robustness under domain shift and real-world constraints.

## Methods and tools mentioned

- Tiny ImageNet
- Incremental PCA
- EfficientNetB0
- ConvNeXt-Base
- SVM
- Logistic Regression
- Random Forest
- Artificial Neural Networks
- Image augmentation and fine-tuning


**Presentation date:** June 2, 2025.
