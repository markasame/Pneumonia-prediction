import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
from src.config import (
    IMAGE_SIZE, LEARNING_RATE_PHASE1, LEARNING_RATE_PHASE2, FINE_TUNE_AT
)


def _compile(model: Model, lr: float) -> None:
    # from_logits=True uses the stable log-sum-exp path and avoids
    # log(0) overflow that causes negative loss with a sigmoid output.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc", from_logits=True),
            tf.keras.metrics.Precision(name="precision", thresholds=0.0),
            tf.keras.metrics.Recall(name="recall", thresholds=0.0),
        ],
    )


def build_model(learning_rate: float = LEARNING_RATE_PHASE1):
    """
    Build a binary classifier on top of an EfficientNetB0 backbone.

    Architecture decisions:
    - GlobalAveragePooling2D instead of Flatten: reduces parameters and
      acts as implicit spatial regularisation.
    - Two Dense layers with BatchNorm + Dropout: gives the head enough
      capacity to map EfficientNet features to the binary task without
      over-relying on a single linear projection.
    - Linear (logit) output: raw score passed to from_logits=True loss for
      numerical stability. Sigmoid is applied at inference time.

    include_preprocessing=False: we apply preprocess_input in the data
    pipeline (see data_loader.py) so the model itself must NOT normalise
    again.  Wrapped in try/except for TF < 2.4 compatibility.
    """
    try:
        base_model = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(*IMAGE_SIZE, 3),
            include_preprocessing=False,
        )
    except TypeError:
        base_model = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=(*IMAGE_SIZE, 3),
        )

    # Phase-1: freeze the entire backbone; only train the new head.
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(0.30, name="drop_1")(x)
    x = layers.Dense(256, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Dropout(0.30, name="drop_2")(x)
    outputs = layers.Dense(1, name="output")(x)   # logits — no activation

    model = Model(inputs, outputs, name="pneumonia_classifier")
    _compile(model, learning_rate)
    return model, base_model


def prepare_fine_tuning(
    model: Model,
    base_model,
    fine_tune_at: int = FINE_TUNE_AT,
    learning_rate: float = LEARNING_RATE_PHASE2,
) -> Model:
    """
    Unfreeze EfficientNet layers from fine_tune_at onward and recompile
    with a lower learning rate so early representations are not destroyed.
    """
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    n_trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"Fine-tuning: {n_trainable} of {len(base_model.layers)} base layers unfrozen")

    _compile(model, learning_rate)
    return model
