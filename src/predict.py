import os
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

from src.config import IMAGE_SIZE, MODEL_DIR, CLASS_NAMES


def load_model(model_path: str = None) -> tf.keras.Model:
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, "final_model.keras")
        if not os.path.exists(model_path):
            model_path = os.path.join(MODEL_DIR, "phase2_best.keras")
    print(f"Loading model from {model_path}")
    return tf.keras.models.load_model(model_path)


def predict_image(image_path: str, model: tf.keras.Model, threshold: float = 0.5) -> dict:
    """
    Predict pneumonia probability for a single chest X-ray image.

    Returns:
        dict with keys: class_name, confidence, probability_pneumonia, threshold_used
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)      # add batch dimension

    logit = float(model.predict(arr, verbose=0)[0][0])
    prob_pneumonia = 1.0 / (1.0 + float(__import__("math").exp(-logit)))
    predicted_class = 1 if prob_pneumonia >= threshold else 0
    confidence = prob_pneumonia if predicted_class == 1 else (1.0 - prob_pneumonia)

    return {
        "class_name": CLASS_NAMES[predicted_class],
        "confidence": round(confidence, 4),
        "probability_pneumonia": round(prob_pneumonia, 4),
        "probability_normal": round(1.0 - prob_pneumonia, 4),
        "threshold_used": threshold,
    }


def predict_batch(image_paths: list, model: tf.keras.Model, threshold: float = 0.5) -> list:
    results = []
    for path in image_paths:
        try:
            result = predict_image(path, model, threshold)
            result["image_path"] = path
            results.append(result)
        except Exception as e:
            results.append({"image_path": path, "error": str(e)})
    return results


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <image_path> [threshold]")
        sys.exit(1)

    image_path = sys.argv[1]
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    mdl = load_model()
    result = predict_image(image_path, mdl, threshold)

    print(f"\n{'='*40}")
    print(f"Image     : {image_path}")
    print(f"Prediction: {result['class_name']}")
    print(f"Confidence: {result['confidence']*100:.1f}%")
    print(f"P(PNEUMONIA) = {result['probability_pneumonia']:.4f}")
    print(f"P(NORMAL)    = {result['probability_normal']:.4f}")
    print(f"{'='*40}")
