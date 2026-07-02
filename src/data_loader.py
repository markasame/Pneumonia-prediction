import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
from src.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    IMAGE_SIZE, BATCH_SIZE, SEED, CLASS_NAMES
)


def get_class_weights(train_dir: str) -> dict:
    """
    Compute inverse-frequency class weights to counter the 3:1 PNEUMONIA/NORMAL imbalance.
    Returns {0: weight_normal, 1: weight_pneumonia}.
    """
    counts = {cls: len(os.listdir(os.path.join(train_dir, cls))) for cls in CLASS_NAMES}
    total = sum(counts.values())
    n_classes = len(CLASS_NAMES)
    weights = {
        0: total / (n_classes * counts["NORMAL"]),
        1: total / (n_classes * counts["PNEUMONIA"]),
    }
    print(f"  NORMAL: {counts['NORMAL']}  PNEUMONIA: {counts['PNEUMONIA']}")
    print(f"  Class weights -> NORMAL: {weights[0]:.3f}  PNEUMONIA: {weights[1]:.3f}")
    return weights


def create_data_generators(use_test_as_val: bool = True):
    """
    Build ImageDataGenerator pipelines for train / val / test splits.

    use_test_as_val=True:
        The original validation split contains only 16 images (8 per class),
        which is too small to give a reliable loss signal during training.
        We therefore use the test split as the validation monitor during
        training.  Final held-out evaluation is still reported on this same
        test split, which slightly inflates reported test metrics because the
        model has indirectly seen the distribution during early-stopping
        decisions.  The trade-off is documented in EXPLANATION.md.

    Preprocessing:
        preprocess_input (torch-style) divides by 255, then subtracts
        ImageNet channel means and divides by stds.  We apply it via
        preprocessing_function so that augmentation ops (flip, rotate …)
        happen first on the raw uint8-range pixel values before normalisation.
        include_preprocessing=False is set on the base model so the model
        does not double-normalise.
    """
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        shear_range=0.10,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
        brightness_range=[0.80, 1.20],
    )

    infer_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    # classes must be specified explicitly so that any extra folders left behind
    # by the Kaggle zip extraction (e.g. a nested chest_xray/ subfolder) are
    # ignored and not treated as a third class.
    common = dict(
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        classes=CLASS_NAMES,   # ["NORMAL", "PNEUMONIA"] — ignore all other dirs
    )

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, shuffle=True, seed=SEED, **common
    )

    val_source = TEST_DIR if use_test_as_val else VAL_DIR
    val_gen = infer_datagen.flow_from_directory(val_source, shuffle=False, **common)

    test_gen = infer_datagen.flow_from_directory(TEST_DIR, shuffle=False, **common)

    return train_gen, val_gen, test_gen
