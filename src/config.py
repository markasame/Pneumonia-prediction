import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "chest_xray")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Phase 1: train classification head only (base frozen)
EPOCHS_PHASE1 = 25
LEARNING_RATE_PHASE1 = 1e-4

# Phase 2: fine-tune top portion of base model
FINE_TUNE_AT = 100        # unfreeze EfficientNet layers from this index onward
EPOCHS_PHASE2 = 15
LEARNING_RATE_PHASE2 = 1e-5

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
