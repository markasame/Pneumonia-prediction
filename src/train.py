import os
import csv
import tensorflow as tf

from src.config import (
    MODEL_DIR, RESULTS_DIR,
    EPOCHS_PHASE1, EPOCHS_PHASE2,
    FINE_TUNE_AT, LEARNING_RATE_PHASE2,
)
from src.data_loader import create_data_generators
from src.model import build_model, prepare_fine_tuning


def _get_callbacks(tag: str, monitor: str = "val_auc"):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, f"{tag}_best.keras"),
            monitor=monitor,
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=7,
            restore_best_weights=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-8,
            verbose=1,
        ),
    ]


def _save_history_csv(history, save_path: str):
    keys = list(history.history.keys())
    rows = zip(*[history.history[k] for k in keys])
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + keys)
        for i, row in enumerate(rows, start=1):
            writer.writerow([i] + list(row))
    print(f"Training history saved -> {save_path}")


def train():
    """
    Two-phase training:
    1. Train only the new classification head with the EfficientNet backbone frozen.
    2. Unfreeze the top portion of the backbone and fine-tune with a lower LR.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n[Data] Loading generators ...")
    train_gen, val_gen, test_gen = create_data_generators(use_test_as_val=True)

    # Phase 1 — frozen backbone
    print("\n=== Phase 1: Training classification head (backbone frozen) ===")
    model, base_model = build_model()
    model.summary(line_length=100)

    history1 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE1,
        validation_data=val_gen,
        callbacks=_get_callbacks("phase1"),
    )
    _save_history_csv(history1, os.path.join(RESULTS_DIR, "phase1_history.csv"))

    # Phase 2 — fine-tune top layers
    print("\n=== Phase 2: Fine-tuning backbone ===")
    model = prepare_fine_tuning(model, base_model, FINE_TUNE_AT, LEARNING_RATE_PHASE2)

    history2 = model.fit(
        train_gen,
        epochs=EPOCHS_PHASE2,
        validation_data=val_gen,
        callbacks=_get_callbacks("phase2"),
    )
    _save_history_csv(history2, os.path.join(RESULTS_DIR, "phase2_history.csv"))

    final_path = os.path.join(MODEL_DIR, "final_model.keras")
    model.save(final_path)
    print(f"\nFinal model saved -> {final_path}")

    return model, test_gen
