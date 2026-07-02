import os
import csv
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
)
import tensorflow as tf

from src.config import RESULTS_DIR, MODEL_DIR, CLASS_NAMES


def _load_best_model(model_tag: str = "phase2"):
    path = os.path.join(MODEL_DIR, f"{model_tag}_best.keras")
    print(f"Loading model from {path} ...")
    return tf.keras.models.load_model(path)


def _get_predictions(model, test_gen):
    test_gen.reset()
    logits = model.predict(test_gen, verbose=1).flatten()
    # Model outputs raw logits; convert to probabilities for metrics/plots.
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)
    labels = test_gen.classes
    return labels, probs, preds


def _save_confusion_matrix(cm, save_dir: str):
    path = os.path.join(save_dir, "confusion_matrix.txt")
    tn, fp, fn, tp = cm.ravel()
    lines = [
        "Confusion Matrix",
        "                  Pred NORMAL   Pred PNEUMONIA",
        f"True NORMAL       {tn:<14d}{fp}",
        f"True PNEUMONIA    {fn:<14d}{tp}",
        "",
        f"TN={tn}  FP={fp}  FN={fn}  TP={tp}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Saved -> {path}")


def _save_roc_csv(labels, probs, save_dir: str):
    fpr, tpr, thresholds = roc_curve(labels, probs)
    path = os.path.join(save_dir, "roc_curve.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fpr", "tpr", "threshold"])
        for row in zip(fpr, tpr, thresholds):
            writer.writerow(row)
    auc = roc_auc_score(labels, probs)
    print(f"ROC data saved -> {path}  (AUC = {auc:.4f})")
    return auc


def _save_pr_csv(labels, probs, save_dir: str):
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)
    path = os.path.join(save_dir, "precision_recall_curve.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["precision", "recall", "threshold"])
        # precision/recall have one more entry than thresholds
        for row in zip(precision, recall, list(thresholds) + [float("nan")]):
            writer.writerow(row)
    print(f"PR data saved  -> {path}  (AP = {ap:.4f})")
    return ap


def evaluate(model=None, test_gen=None, model_tag: str = "phase2"):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if model is None:
        model = _load_best_model(model_tag)

    print("\n[Evaluate] Running inference on test set ...")
    labels, probs, preds = _get_predictions(model, test_gen)

    print("\n=== Classification Report ===")
    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)
    print(report)

    cm = confusion_matrix(labels, preds)
    _save_confusion_matrix(cm, RESULTS_DIR)
    auc = _save_roc_csv(labels, probs, RESULTS_DIR)
    ap = _save_pr_csv(labels, probs, RESULTS_DIR)

    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    metrics = {
        "accuracy": float(np.mean(preds == labels)),
        "auc_roc": float(auc),
        "average_precision": float(ap),
        "f1": float(f1_score(labels, preds)),
        "sensitivity_recall": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

    print("\n=== Summary ===")
    for k, v in metrics.items():
        print(f"  {k:25s}: {v}")

    report_path = os.path.join(RESULTS_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write("=== Classification Report ===\n")
        f.write(report)
        f.write("\n=== Summary Metrics ===\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    print(f"\nFull report saved -> {report_path}")

    return metrics
