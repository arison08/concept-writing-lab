# Dive into Deep Learning: Study Guide for the Detector Project

Book: `PDF originals/02-Dive-into-Deep-Learning.pdf` (about 4,000 pages; this guide uses roughly 500–600).
Page numbers are the ones printed on the pages. The PDF viewer's page counter runs about 80 pages ahead because of the front matter.

Estimated time: 10–11 weeks at 2–3 hours a day.

## Phase 1: Foundations (Ch. 1), about 1 week

| Section | Page | Notes |
|---|---|---|
| 1.1 Data Manipulation | 3 | Tensors, the basic object of everything that follows |
| 1.3 Linear Algebra | 27 | Matrix multiplication. Don't skip it. |
| 1.4 Calculus | 41 | Derivatives, chain rule |
| 1.5 Automatic Differentiation | 52 | How PyTorch computes gradients |
| 1.6 Probability and Statistics | 59 | Skim |

Skip 1.2. For deeper math, see Ch. 33 (Linear Algebra, p. 2633) and Ch. 34 (Calculus and Automatic Differentiation, p. 2749).

**Checkpoint:** explain what `loss.backward()` actually does.

## Phase 2: First networks (Ch. 2–4), about 2 weeks

| Section | Page | Notes |
|---|---|---|
| 2.1–2.5 Linear Regression, from scratch and concise | 73–111 | The box head is linear regression on features |
| 2.6 Generalization | 114 | Training vs. test error: why held-out splits matter |
| 3.1 Softmax Regression, 3.3 Softmax Regression Implementation | 142, 156 | How a detector scores classes |
| 4.1 Multilayer Perceptrons | 196 | Why activations are needed |
| **4.3 Backpropagation** | 212 | The core idea. Work through it twice. |
| 4.6 Dropout | 237 | Skim |

**Checkpoint:** explain why stacking linear layers without an activation is still just one linear layer.

## Phase 3: CNNs (Ch. 6), about 1.5 weeks

| Section | Page | Notes |
|---|---|---|
| 6.1 From Fully Connected Layers to Convolutions | 343 | Why convolution |
| 6.2 Convolutions for Images | 351 | |
| 6.3 Padding, Stride, and Dilation | 361 | Explains why the level-0 feature map is 20×20 |
| **6.4 Multiple Input and Multiple Output Channels** | 369 | Includes the 1×1 convolution, which is the 112-input projection into channel 229 |
| 6.5 Pooling | 375 | |
| 6.6 LeNet | ~386 | First full CNN |

**Checkpoint:** given a 320×320 input and a stride of 16, what is the feature map size?

## Phase 4: Modern backbones (Ch. 7), about 2 weeks

| Section | Page | Notes |
|---|---|---|
| 7.1 AlexNet and Learned Image Representations | 394 | |
| 7.2 Blocks, Bottlenecks, and Branches: VGG, NiN, GoogLeNet | ~404 | Read 7.2.2 on 1×1 convolutions (p. 408) closely |
| **7.3 Normalization Layers** (Batch Normalization) | 418 | The BatchNorm step in channel 229 |
| **7.4 Residual Networks** | 429 | Used by every modern backbone |
| **7.5 Efficient Convnets** (Depthwise-Separable Networks, MobileNet V1–V3) | 445 | The detector's backbone |

Skip 7.6–7.8 for now. After 7.5, read the MobileNetV2 and MobileNetV3 papers in `CV-Papers/` for the ReLU6 and Hardswish details.

**Checkpoint:** draw the conv → BatchNorm → ReLU6 path for one channel and explain each step.

## Phase 5: Training (Ch. 9), about 3 days

| Section | Page |
|---|---|
| 9.1 Landscapes and Gradient Descent | 594 |
| 9.2 Stochastic and Minibatch Gradient Descent | 608 |
| 9.4 Momentum, 9.5 Adam and AdamW | 627, 636 (skim) |

**Checkpoint:** explain why minibatch gradient descent is used instead of the full-dataset gradient.

## Phase 6: Detection (Ch. 32), about 1.5 weeks

| Section | Page | Notes |
|---|---|---|
| 32.3 Object Detection and Bounding Boxes | 2541 | |
| **32.4 Anchor Boxes** (IoU, labeling, and NMS in 32.4.4) | 2544 | The fixed anchors, including the type-5 tall anchor |
| 32.5 Multiscale Object Detection | 2558 | Why level 0 is 20×20 |
| **32.7 Single Shot Multibox Detection** | 2565 | The detector's architecture |

Read the SSD paper in `CV-Papers/` alongside this phase.

**Checkpoint:** explain how dx, dy, dw, dh turn an anchor into a final box.

## Phase 7: Interpretability (Section 18.6), about 1 week

The examples use language models, but the methods are the ones used on channel 229.

| Section | Page | Project link |
|---|---|---|
| 18.6.2 Activation Patching | 1928 | The donor/recipient swaps |
| 18.6.3 Sparse Autoencoders | 1938 | The SAE track |
| 18.6.1 Reading the Residual Stream | 1913 | Optional; specific to transformers |

## Skip for now

Sequence models, attention, transformers, RL, GANs, diffusion, and language models (Ch. 8, 10–31), apart from Section 18.6.

## Companion material

- `CS231n-Notes/`: short intuition-first notes. Read note 05 before 4.3, notes 07–08 before 7.3, note 10 before Ch. 6–7.
- `CV-Papers/`: ResNet, MobileNet V1–V3, and SSD, after the matching D2L sections.
- Goodfellow, Bengio, and Courville, *Deep Learning*: extra depth for Phases 2–5 (Ch. 6, 8, 9; backpropagation in 6.5, BatchNorm in 8.7.1).
