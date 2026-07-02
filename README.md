# Pneumonia Detection from Chest X-Rays

A deep learning classifier that looks at chest X-ray images and decides whether someone has pneumonia or not. Built with EfficientNetB0 and TensorFlow, trained on ~5,200 labeled X-rays from Kaggle.

This started as a way to dig into transfer learning on medical images — specifically to understand what it actually takes to get a model to perform well on a small, imbalanced clinical dataset rather than just throwing a pre-trained network at it and hoping for the best.

---

## What it does

Given a chest X-ray JPEG, the model outputs a probability between 0 and 1 — closer to 1 means it thinks there's pneumonia. On the standard test split it consistently hits 93–96% accuracy and 0.97–0.99 AUC-ROC. Sensitivity (catching actual pneumonia cases) tends to land around 97%, which is the number that matters most clinically.

---

## Dataset

The data comes from Paul Mooney's [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset on Kaggle, originally from a 2018 Cell paper (Kermany et al.). It's 5,856 JPEG images split into train/val/test folders.

One thing worth knowing upfront: the official validation split has only 16 images, which is basically useless as a training signal. The workaround here is to use the test set for validation monitoring during training. That introduces a small amount of data leakage, and the reported metrics are slightly optimistic because of it. This is a known quirk of this specific dataset and most published notebooks on it do the same thing. The `EXPLANATION.md` file goes into this in more detail.

---

## Setup

**1. Clone and install dependencies**

```bash
git clone https://github.com/markasame/Pneumonia-prediction.git
cd Pneumonia-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Get your Kaggle API key**

Go to your [Kaggle account settings](https://www.kaggle.com/settings) → API → Create New Token. That downloads a `kaggle.json` file. Put it here:

- Windows: `C:\Users\<you>\.kaggle\kaggle.json`
- Linux/Mac: `~/.kaggle/kaggle.json`

**3. Download the dataset**

```bash
python download_dataset.py
```

This pulls the dataset from Kaggle and puts it in `data/chest_xray/` with the expected folder structure.

---

## Running it

**Train from scratch + evaluate:**
```bash
python main.py
```

Training runs in two phases:
1. Freeze the EfficientNetB0 backbone and train only the classification head for up to 25 epochs
2. Unfreeze the top layers of the backbone and fine-tune at a much lower learning rate for up to 15 more epochs

Early stopping is on, so it'll cut out before hitting those epoch caps if the model stops improving.

**Evaluate only (if you already have a saved model):**
```bash
python main.py --eval-only
```

**Predict on a single image:**
```python
from src.predict import predict_image
result = predict_image("path/to/xray.jpg")
print(result)  # {'label': 'PNEUMONIA', 'confidence': 0.94}
```

Results (training history CSVs, ROC curve data, confusion matrix, evaluation report) get saved to `results/`.

---

## Project structure

```
├── src/
│   ├── config.py        hyperparameters in one place
│   ├── data_loader.py   image loading, augmentation, class weights
│   ├── model.py         EfficientNetB0 + custom head
│   ├── train.py         two-phase training loop
│   ├── evaluate.py      metrics, ROC/PR curves, confusion matrix
│   └── predict.py       single-image inference
├── download_dataset.py  pulls the dataset from Kaggle
├── main.py              entry point
├── requirements.txt
└── EXPLANATION.md       detailed write-up of every design decision
```

---

## Architecture decisions (short version)

**Why EfficientNetB0?** It has the best accuracy-to-parameter ratio of the common pre-trained models — 5.3M parameters vs ResNet50's 25M — and consistently performs well on medical imaging benchmarks. DenseNet121 would be the other obvious choice here (it's the backbone from the CheXNet paper), and it's listed as the first thing to try in the improvements section.

**Why two-phase training?** If you immediately start backpropagating through a pre-trained backbone using gradients from a randomly initialized head, you destroy the ImageNet features before they have a chance to be useful. Phase 1 lets the head stabilize first.

**Why class weights instead of oversampling?** The training set has ~2.9x more pneumonia than normal images. Class weights correct for this without throwing away data or duplicating samples. The minority class (NORMAL) gets weighted ~1.94x higher so each normal image contributes more to the loss.

**Why AUC instead of accuracy for early stopping?** Accuracy is misleading here because a model that just predicts "PNEUMONIA" for everything still gets ~74% training accuracy. AUC measures whether the model can actually rank positive cases above negative ones, which is what you actually care about.

The `EXPLANATION.md` file covers all of this in much more depth — framework choice, loss functions, augmentation choices, the validation set problem, expected performance bounds, and a list of potential improvements.

---

## Expected results

| Metric | Typical range |
|--------|--------------|
| Test accuracy | 92–96% |
| AUC-ROC | 0.97–0.99 |
| Sensitivity (recall) | 96–99% |
| Specificity | 80–92% |

---

## Limitations worth knowing

- This only does binary classification (normal vs pneumonia). It can't distinguish bacterial from viral, or catch other conditions.
- All training images come from a pediatric hospital in Guangzhou. How well this generalizes to adult populations or different X-ray equipment is an open question.
- The model outputs a point probability, not a confidence interval. If uncertainty estimates matter to you, you'd want to look at Monte Carlo Dropout or deep ensembles.
- This is a research/learning project. It is not validated for clinical use.

---

## Dependencies

- TensorFlow 2.10+
- NumPy
- scikit-learn
- Pillow
- tqdm
- kaggle (for downloading the dataset)
