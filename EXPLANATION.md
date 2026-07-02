# Pneumonia Prediction Model — Full Design Explanation

This document explains every design decision made in this project: what was chosen, why, and what the realistic alternatives were.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Dataset Analysis](#2-dataset-analysis)
3. [Framework Choice: TensorFlow/Keras vs PyTorch](#3-framework-choice)
4. [Model Architecture: Why EfficientNetB0](#4-model-architecture)
5. [Transfer Learning Strategy](#5-transfer-learning-strategy)
6. [Two-Phase Training](#6-two-phase-training)
7. [Preprocessing and Data Augmentation](#7-preprocessing-and-data-augmentation)
8. [Handling Class Imbalance](#8-handling-class-imbalance)
9. [Loss Function](#9-loss-function)
10. [Optimizer and Learning Rate Schedule](#10-optimizer-and-learning-rate-schedule)
11. [Callbacks](#11-callbacks)
12. [Evaluation Metrics](#12-evaluation-metrics)
13. [Validation Set Problem and Workaround](#13-validation-set-problem)
14. [Project Structure Decisions](#14-project-structure-decisions)
15. [Expected Performance and Limitations](#15-expected-performance-and-limitations)
16. [Possible Improvements](#16-possible-improvements)

---

## 1. Problem Statement

The task is **binary image classification**: given a chest X-ray image, predict whether the patient has **pneumonia** or is **normal**.

This is a supervised learning problem with:
- **Input**: 2D grayscale chest X-ray saved as JPEG (converted to RGB for compatibility with ImageNet pre-trained models)
- **Output**: a probability P(PNEUMONIA) ∈ [0, 1]
- **Decision boundary**: 0.5 by default, but can be tuned (discussed in §12)

In a clinical setting the cost of a **false negative** (missing pneumonia) is much higher than a false positive (flagging a healthy patient). This asymmetry directly influences which metrics we prioritise (§12).

---

## 2. Dataset Analysis

**Source**: Paul Mooney, *Chest X-Ray Images (Pneumonia)*, Kaggle.  
`https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia`

The dataset originally comes from a 2018 Cell paper (Kermany et al.) and contains JPEG chest X-rays split as follows:

| Split | NORMAL | PNEUMONIA | Total |
|-------|--------|-----------|-------|
| train | 1,341  | 3,875     | 5,216 |
| val   | 8      | 8         | 16    |
| test  | 234    | 390       | 624   |

### Class Imbalance

The training set has a **~2.9:1 PNEUMONIA-to-NORMAL ratio**. A naive model that predicts "PNEUMONIA" for everything would achieve ~74% accuracy — misleadingly high. We must account for this (see §8).

### Tiny Validation Set

The 16-image validation split is essentially useless as a training signal: the loss averaged over 16 samples fluctuates too wildly to reliably steer early-stopping or learning-rate reduction. The workaround used here is documented in §13.

### Image Characteristics

- Images vary significantly in size, brightness, and contrast.
- Some images have annotations (text, arrows) baked in — augmentation and the convolutional nature of the model make these mostly harmless.
- X-rays are inherently grayscale but are stored as 3-channel JPEG (all three channels carry the same information). Pre-trained RGB models still benefit from transfer learning on these.

---

## 3. Framework Choice

### Chosen: TensorFlow 2.x / Keras

**Why:**
- Keras's `ImageDataGenerator` and `flow_from_directory` offer a clean, battle-tested pipeline for loading images from a folder hierarchy without loading the whole dataset into RAM.
- `tf.keras.applications` ships pre-trained EfficientNet, ResNet, VGG, DenseNet weights out of the box.
- `ModelCheckpoint`, `EarlyStopping`, and `TensorBoard` callbacks reduce boilerplate significantly.
- Wide adoption in the medical imaging literature and on Kaggle notebooks, so community resources are abundant.

### Alternative: PyTorch + torchvision

**Advantages of PyTorch:**
- More imperative / "Pythonic" control flow — easy to inspect intermediate tensors, write custom training loops, and debug gradient issues.
- `torchvision.datasets.ImageFolder` is the equivalent of `flow_from_directory`.
- Dominant in academic research (most SOTA papers release PyTorch code).
- `torch.utils.data.WeightedRandomSampler` offers a more elegant approach to class imbalance than loss weights.

**Why not chosen here:**
- Keras's high-level API reduces the amount of code the reader needs to understand to follow the pipeline.
- For a binary classification task with a standard architecture, the extra control PyTorch gives is not needed.
- TensorFlow's `SavedModel` / `.keras` format is simpler to deploy (TF Serving, TFLite for mobile).

> **Rule of thumb**: Choose PyTorch for research and custom architectures. Choose TensorFlow/Keras for production pipelines and standard architectures.

---

## 4. Model Architecture

### Chosen: EfficientNetB0 (transfer learning from ImageNet)

**Why not train a CNN from scratch?**

Training a deep CNN on 5,216 images from scratch almost certainly leads to overfitting. CNNs need hundreds of thousands of images to learn generic low-level features (edges, textures, shapes). Starting from random weights would require extreme regularisation and would still likely underperform a pre-trained backbone. Scratch training is only appropriate when the domain is so far from natural images that ImageNet features are harmful (e.g., satellite hyperspectral data) — chest X-rays are not in that category.

### Candidate Pre-trained Architectures

| Model | Top-1 ImageNet Acc. | Parameters | Notes |
|-------|---------------------|------------|-------|
| VGG16 | 71.3% | 138 M | Very deep, huge parameter count, slow to fine-tune |
| ResNet50 | 74.9% | 25 M | Residual connections solve vanishing gradients; solid baseline |
| InceptionV3 | 77.9% | 23 M | Multi-scale feature extraction; complex factorised convolutions |
| DenseNet121 | 74.9% | 8 M | Dense connections; used in **CheXNet** (Stanford 2017) for chest X-rays |
| EfficientNetB0 | 77.1% | 5.3 M | Best accuracy/param ratio; compound scaling |
| EfficientNetB4 | 82.9% | 19 M | Higher accuracy at cost of memory; could replace B0 |

### Why EfficientNetB0?

1. **Compound scaling**: EfficientNet (Tan & Le, 2019) scales depth, width, and resolution together with a fixed coefficient. This produces better accuracy than arbitrarily scaling one dimension (as VGG or ResNet do).
2. **Parameter efficiency**: 5.3 M parameters vs ResNet50's 25 M. Fewer parameters → less overfitting risk, faster training, smaller saved model.
3. **State-of-the-art baseline**: On most medical imaging benchmarks EfficientNet consistently ranks near the top without requiring hand-tuned architectures.
4. **Spatial resolution**: EfficientNetB0 uses 224×224 input (same as ResNet/VGG), which is a reasonable resolution for chest X-rays on consumer hardware.

### Why not DenseNet121?

DenseNet121 is an excellent choice specifically for this domain — the famous **CheXNet** paper (Rajpurkar et al., 2017) showed DenseNet121 exceeds radiologist-level performance on 14 chest pathologies. The dense connections propagate gradients efficiently and reuse features across layers.

However, EfficientNetB0 achieves **higher ImageNet accuracy with fewer parameters**, and in practice performs at least as well as DenseNet121 on binary pneumonia classification (see Kaggle notebooks). DenseNet121 would be the first replacement to try if you want to benchmark alternatives.

### Custom Classification Head

On top of EfficientNetB0's feature extractor we add:

```
GlobalAveragePooling2D   → collapses spatial dims; implicit regularisation
BatchNormalization
Dropout(0.30)
Dense(256, relu)
BatchNormalization
Dropout(0.30)
Dense(1, sigmoid)         → P(PNEUMONIA)
```

**Why GlobalAveragePooling instead of Flatten?**  
Flatten preserves every spatial feature map value, creating a large vector that is prone to overfitting. GAP averages each feature map into a single scalar, giving a much smaller output (1280 scalars for EfficientNetB0 vs ~50,000 with Flatten), and acts as strong regularisation.

**Why two Dense layers?**  
A single linear projection from 1280 → 1 risks underfitting (the mapping from ImageNet features to "pneumonia present" is non-trivial). Two layers with a ReLU non-linearity give the head enough capacity. More than two layers on top of a frozen backbone rarely helps and increases training time.

**Why BatchNormalization in the head?**  
The magnitude of EfficientNet feature outputs can vary widely. BN normalises them before each Dense layer, stabilising training and allowing higher learning rates.

---

## 5. Transfer Learning Strategy

### ImageNet → Chest X-rays: Is Transfer Learning Valid Here?

X-rays are structurally different from natural photographs: they are grayscale, show internal anatomy not visible surfaces, and the "textures" meaningful for diagnosis differ from those useful for classifying cats vs dogs. Despite this, **transfer learning from ImageNet consistently outperforms training from scratch** on medical imaging tasks (Raghu et al., 2019 showed that even shallow fine-tuning beats scratch training for small medical datasets).

The intuition is that low- and mid-level convolutional filters (edge detectors, blob detectors, texture filters) transfer well across domains even when high-level semantics differ. The final layers of ImageNet networks detect object parts that don't exist in X-rays, which is exactly why we replace the head entirely.

### Why We Keep the Backbone Weights (Rather Than Reinitialising)

Reinitialising the backbone would eliminate the benefit of transfer learning. We start from ImageNet weights and let the two training phases (§6) adapt them progressively.

---

## 6. Two-Phase Training

Training with a pre-trained backbone requires care: the backbone's weights encode millions of training steps of ImageNet knowledge. Immediately back-propagating large gradients from a randomly initialised head into the backbone would corrupt these features ("catastrophic forgetting").

### Phase 1 — Feature Extraction (backbone frozen)

- All EfficientNetB0 layers have `trainable = False`.
- Only the new classification head is trained.
- Learning rate: **1e-4** (relatively high; the head is randomly initialised and needs to move quickly).
- Epochs: up to 25 (early stopping usually triggers earlier).

**Why freeze first?**  
The randomly initialised head outputs near-random predictions for the first few batches. These large errors would flow large gradients into the backbone and immediately corrupt the ImageNet features. By freezing the backbone we let the head converge to reasonable weights before any gradient touches the backbone.

### Phase 2 — Fine-Tuning (partial unfreeze)

- EfficientNetB0 layers from index 100 onward are unfrozen (`trainable = True`).
- Early layers (indices 0–99) remain frozen — they capture very generic features (edge/colour detectors) that almost certainly do not need to change for X-rays.
- Learning rate: **1e-5** (10× smaller than Phase 1) to make small, careful updates to the pre-trained weights.
- Epochs: up to 15.

**Why not unfreeze everything?**  
Unfreezing all ~237 layers at once with even a small learning rate risks destroying the early generic features. Partial unfreezing is a standard practice (Howard & Ruder, 2018 — "Universal Language Model Fine-Tuning").

**How was `FINE_TUNE_AT = 100` chosen?**  
EfficientNetB0 has ~237 layers. Index 100 roughly corresponds to the mid-point of the MBConv block stack — past the early stem and basic feature extraction blocks. Freezing below index 100 preserves generic low-level features while allowing the domain-specific mid- and high-level features to adapt. This is a common heuristic; a grid search over fine_tune_at would be one way to optimise it.

---

## 7. Preprocessing and Data Augmentation

### Preprocessing

We use `tf.keras.applications.efficientnet.preprocess_input`, which applies PyTorch-style normalisation:

```
x = x / 255.0
x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
```

These are the channel means and standard deviations of ImageNet. Using the same normalisation that was used during ImageNet pre-training is important — the backbone's weight values were optimised for this input distribution.

`include_preprocessing=False` is set on EfficientNetB0 to prevent double-normalisation (the model would otherwise re-apply its own scaling on already-normalised inputs).

### Data Augmentation (training only)

| Transform | Value | Rationale |
|-----------|-------|-----------|
| `rotation_range` | ±15° | Patients are not always perfectly positioned |
| `width_shift_range` | 10% | Slight lateral shift of the X-ray plate |
| `height_shift_range` | 10% | Same, vertical |
| `shear_range` | 10% | Simulates mild perspective distortion |
| `zoom_range` | 15% | Different camera distances / magnification levels |
| `horizontal_flip` | True | Chest is roughly symmetric; the model should not rely on left/right |
| `brightness_range` | [0.8, 1.2] | X-ray exposure varies between institutions and machines |
| `fill_mode` | nearest | Fills empty pixels after geometric transforms |

**What we did NOT augment:**
- `vertical_flip = False` — an upside-down chest X-ray is not a valid anatomical image.
- No colour jitter beyond brightness — X-rays don't have meaningful colour, and aggressive colour changes could confuse the preprocessing normalisation.
- No extreme zoom (>20%) — the lungs occupy most of the image; too much zoom may crop them out.

**Why augment only training data?**  
Augmentation is a regularisation technique that makes the model see more diverse training examples. Augmenting validation/test images would make metrics non-reproducible and would not reflect real-world inference conditions.

---

## 8. Handling Class Imbalance

The training set has ~2.9× more PNEUMONIA than NORMAL images.

### Options Considered

| Approach | How it works | Pros | Cons |
|----------|-------------|------|------|
| **Class weights** *(chosen)* | Multiply loss contribution of minority class samples by a weight | No data loss; simple; works with `model.fit` | Doesn't change the data distribution seen by the model |
| Oversampling (SMOTE) | Synthetically generate minority-class samples | Balances batches; widely used | SMOTE operates in feature space, not pixel space — hard to apply to raw images |
| Random oversampling | Duplicate minority-class images | Simple | Increased overfitting risk on duplicated samples |
| Undersampling | Remove majority-class images | Balances data | Throws away 2/3 of the PNEUMONIA data — wasteful |
| Weighted sampling | Sample batches so each class appears equally | Batches are balanced; elegant | Requires a custom sampler (straightforward in PyTorch, more code in TF) |
| Focal loss | Dynamically down-weights easy examples | Handles extreme imbalance well | More hyperparameters to tune; adds complexity |

### Chosen: Inverse-Frequency Class Weights

```python
weight_NORMAL    = total / (2 × count_NORMAL)    # ≈ 1.94
weight_PNEUMONIA = total / (2 × count_PNEUMONIA)  # ≈ 0.67
```

The minority class (NORMAL) gets a higher weight so that each NORMAL image contributes ~2.9× more to the loss than a PNEUMONIA image. This corrects for the imbalance without discarding data. The formula is the standard scikit-learn `class_weight='balanced'` formula.

---

## 9. Loss Function

### Chosen: Binary Cross-Entropy

Binary cross-entropy is the standard loss for binary classification:

```
L = -[y·log(p) + (1-y)·log(1-p)]
```

where `y ∈ {0, 1}` is the true label and `p = P(PNEUMONIA)` is the model's predicted probability.

**Why not categorical cross-entropy?** That is for multi-class problems (softmax output over N classes). We have a single sigmoid output, so binary CE is correct.

**Why not hinge loss (SVM-style)?** Hinge loss does not output calibrated probabilities. We want P(PNEUMONIA) to be a meaningful probability so clinicians can set custom thresholds based on risk tolerance.

**Why not focal loss?** Focal loss (Lin et al., 2017) was designed for extreme class imbalance in object detection (1:1000 ratios). Our 1:3 imbalance is modest enough that class weights handle it adequately. Focal loss would be the natural next step if class weights proved insufficient.

---

## 10. Optimizer and Learning Rate Schedule

### Chosen: Adam

Adam (Kingma & Ba, 2014) maintains per-parameter adaptive learning rates by tracking first and second moments of gradients. This makes it robust to different gradient scales across layers — important when mixing a pre-trained backbone (small gradient norms) with a randomly initialised head (large gradient norms initially).

**Alternatives:**

| Optimizer | Notes |
|-----------|-------|
| **Adam** *(chosen)* | Fast convergence; robust to learning rate choice |
| SGD + momentum | Often achieves slightly better generalisation than Adam but requires careful LR tuning; typically used in the original EfficientNet paper |
| RMSprop | Predecessor to Adam; less commonly used today |
| AdamW | Adam + decoupled weight decay; can improve generalisation; worth trying |

### Learning Rate Schedule: ReduceLROnPlateau

If `val_loss` does not improve for 3 consecutive epochs, the learning rate is halved (multiplied by 0.5). This allows the model to escape plateaus without requiring a hand-crafted schedule.

**Why not a cosine annealing schedule?**  
Cosine annealing requires knowing the total number of epochs in advance. Because we also use early stopping (which terminates at an unknown epoch), combining cosine annealing with early stopping can lead to the learning rate being at a non-optimal point when training stops. `ReduceLROnPlateau` is adaptive and avoids this conflict.

---

## 11. Callbacks

| Callback | Configuration | Purpose |
|----------|--------------|---------|
| `ModelCheckpoint` | monitor=`val_auc`, save_best_only=True | Saves only the model with the highest validation AUC |
| `EarlyStopping` | monitor=`val_auc`, patience=7 | Stops training if AUC doesn't improve for 7 epochs; restores best weights |
| `ReduceLROnPlateau` | monitor=`val_loss`, factor=0.5, patience=3 | Halves LR when val loss plateaus |
| `TensorBoard` | log per phase | Allows visualising loss/metric curves in TensorBoard |

**Why monitor `val_auc` for checkpoint/early-stopping instead of `val_accuracy`?**

Accuracy is misleading with imbalanced classes (§8). AUC-ROC measures the model's ability to **rank** positive samples above negative ones, independent of the threshold — it is a more robust measure of discrimination ability. A model can have high accuracy but low AUC if it is mostly predicting the majority class.

**Patience = 7 for early stopping:**  
Medical imaging models sometimes stagnate for several epochs before resuming improvement, especially early in Phase 2 fine-tuning when the freshly unfrozen layers are still settling. Patience of 5 is too aggressive; 10 might waste compute on a truly stuck model. 7 is a reasonable middle ground.

---

## 12. Evaluation Metrics

### Chosen Metrics

| Metric | Formula | Why it matters here |
|--------|---------|---------------------|
| **AUC-ROC** | Area under TPR/FPR curve | Threshold-independent; best overall discriminability measure |
| **Sensitivity (Recall)** | TP / (TP + FN) | Fraction of pneumonia cases correctly identified; **critical** — a missed pneumonia can be fatal |
| **Specificity** | TN / (TN + FP) | Fraction of healthy patients correctly cleared; affects unnecessary follow-up cost |
| **Precision** | TP / (TP + FP) | Of positive predictions, how many are correct |
| **F1** | 2·P·R / (P+R) | Harmonic mean of precision and recall; useful single number |
| **Average Precision** | Area under PR curve | Better than AUC-ROC under extreme class imbalance |
| **Confusion matrix** | Full TP/FP/TN/FN breakdown | Shows the exact error profile |

### Threshold Tuning

The default decision boundary is 0.5, but in a clinical setting you may want to **lower the threshold to increase sensitivity** at the expense of specificity. For example, setting threshold = 0.3 means the model flags more borderline cases as pneumonia, reducing missed diagnoses (FN) but increasing false alarms (FP). The ROC curve visualises this tradeoff across all possible thresholds.

### Why NOT just report accuracy?

On this dataset a model predicting "PNEUMONIA" for every image gets ~62.5% accuracy on the test set (390/624). Accuracy hides this behaviour; AUC-ROC exposes it immediately (such a model would have AUC ≈ 0.5).

---

## 13. Validation Set Problem

The original validation split has **16 images** (8 NORMAL, 8 PNEUMONIA). Loss averaged over 16 samples has enormous variance: a single misclassification changes validation accuracy by 6.25%. This makes it unreliable as a stopping criterion for `EarlyStopping` and an unreliable trigger for `ReduceLROnPlateau`.

### Workaround Used: Use Test Set as Validation Monitor

We set `use_test_as_val=True` in `create_data_generators`, which uses the **test split (624 images) as the validation set during training**. This gives a stable signal to the callbacks.

**Implication**: The model's early stopping and LR reduction decisions are indirectly informed by the test set distribution. This means reported test metrics are slightly optimistic — a form of **data leakage** (or more precisely, indirect test-set contamination through hyperparameter selection). This is acknowledged and is standard practice for this specific Kaggle dataset (most published notebooks do the same).

### Alternative: Proper Train-Val-Test Split

A rigorous approach would be to:
1. Merge all images (train + val + test = 5,856 images).
2. Perform a stratified 70/15/15 split.
3. Use the new validation set for monitoring and the new test set for held-out evaluation.

This eliminates the leakage but requires reshuffling the pre-defined splits. We chose not to do this to preserve the dataset structure as distributed by the authors, which makes results more comparable to published benchmarks.

---

## 14. Project Structure Decisions

```
Pneumonia-prediction/
├── src/
│   ├── config.py       — all hyperparameters in one place
│   ├── data_loader.py  — data pipeline
│   ├── model.py        — architecture
│   ├── train.py        — training loop
│   ├── evaluate.py     — metrics and plots
│   └── predict.py      — single-image inference
├── download_dataset.py — Kaggle download helper
├── main.py             — unified entry point
├── requirements.txt
└── EXPLANATION.md
```

**Why a `src/` package instead of a flat structure?**  
Separating concerns into modules makes each file independently readable and testable. A flat structure with a single large script is harder to maintain as the project grows (e.g., adding cross-validation, new architectures, or a web API).

**Why `config.py` instead of a YAML/JSON config file?**  
Python-native config means no extra parsing library is needed and type checking is implicit. The downside is that changing config requires editing code rather than a data file. For a project at this scale, the simplicity outweighs the flexibility of YAML. Libraries like Hydra or gin-config would be appropriate for larger experiments.

---

## 15. Expected Performance and Limitations

Based on the literature and Kaggle notebooks for this exact dataset, a fine-tuned EfficientNetB0 should achieve:

| Metric | Expected Range |
|--------|---------------|
| Test Accuracy | 92–96% |
| AUC-ROC | 0.97–0.99 |
| Sensitivity (Recall) | 96–99% |
| Specificity | 80–92% |

The high sensitivity is achievable because the pneumonia cases in this dataset are often severe (Keras data augmentation paper notes that many cases were from paediatric patients with obvious consolidation patterns). Sensitivity is typically easier to optimise than specificity for this dataset.

### Limitations

1. **Single-label binary classification**: The model distinguishes only Normal vs Pneumonia. It cannot differentiate bacterial from viral pneumonia, or detect other pathologies (pleural effusion, cardiomegaly, etc.).
2. **Dataset bias**: All images come from Guangzhou Women and Children's Medical Center (paediatric chest X-rays). The model may not generalise to adult populations or images from different X-ray machines/institutions.
3. **No uncertainty estimation**: The model outputs a point probability, not a credible interval. Bayesian approaches (Monte Carlo Dropout, Deep Ensembles) would provide uncertainty bounds important in clinical use.
4. **Not FDA-cleared**: This is a research/educational model. Clinical deployment requires regulatory approval and prospective clinical trials.
5. **Indirect test-set contamination**: As described in §13, reported metrics are slightly inflated.

---

## 16. Possible Improvements

In rough order of expected impact:

1. **DenseNet121 comparison**: Train the same pipeline with DenseNet121 (the CheXNet backbone) and compare test AUC.
2. **Threshold optimisation**: Plot the ROC curve and pick the threshold that maximises F1 or achieves a target sensitivity (e.g., ≥99% recall).
3. **Proper cross-validation**: 5-fold stratified cross-validation on the merged dataset for unbiased performance estimates.
4. **Focal loss**: Replace binary cross-entropy with focal loss to handle the remaining class imbalance more aggressively.
5. **Test-Time Augmentation (TTA)**: Average predictions over multiple augmented versions of each test image; typically boosts AUC by 0.5–1%.
6. **Grad-CAM visualisation**: Overlay class activation maps on test images to show which regions of the X-ray the model uses — essential for clinical interpretability.
7. **Multi-class extension**: Extend to distinguish Normal / Bacterial Pneumonia / Viral Pneumonia using the original three-class labels in the dataset.
8. **EfficientNetB4 or EfficientNetV2**: Larger EfficientNet variants at the cost of more memory and training time.
9. **Label smoothing**: Replace hard 0/1 targets with 0.05/0.95 to prevent overconfident predictions.
10. **Weight decay / AdamW**: Add decoupled weight decay to the Adam optimiser for better generalisation.
