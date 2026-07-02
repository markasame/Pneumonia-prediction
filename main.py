"""
Entry point for the Pneumonia Prediction pipeline.

Usage:
  python main.py              # train + evaluate
  python main.py --eval-only  # evaluate using saved model (skips training)
"""

import argparse
import os
import sys

from src.config import DATA_DIR, TRAIN_DIR, TEST_DIR, MODEL_DIR


def check_dataset():
    required = [TRAIN_DIR, TEST_DIR]
    missing = [p for p in required if not os.path.isdir(p)]
    if missing:
        print("ERROR: Dataset not found. Run the download script first:")
        print("  python download_dataset.py")
        print(f"\nExpected directories:\n  " + "\n  ".join(required))
        sys.exit(1)


def run_train():
    from src.train import train
    model, test_gen = train()
    return model, test_gen


def run_evaluate(model=None, test_gen=None):
    from src.evaluate import evaluate
    from src.data_loader import create_data_generators

    if test_gen is None:
        _, _, test_gen = create_data_generators(use_test_as_val=True)

    metrics = evaluate(model=model, test_gen=test_gen)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Pneumonia Prediction Pipeline")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; load best saved model and evaluate on test set",
    )
    parser.add_argument(
        "--model-tag",
        default="phase2",
        help="Which saved model to load when --eval-only (default: phase2)",
    )
    args = parser.parse_args()

    check_dataset()

    if args.eval_only:
        print("Skipping training — loading saved model …")
        run_evaluate()
    else:
        model, test_gen = run_train()
        run_evaluate(model=model, test_gen=test_gen)

    print("\nDone.  Results saved in the results/ directory.")


if __name__ == "__main__":
    main()
