"""
Download the Chest X-Ray Pneumonia dataset from Kaggle.

Prerequisites:
  1. pip install kaggle
  2. Create an API token at https://www.kaggle.com/settings -> API -> Create New Token
     This downloads kaggle.json.
  3. Place kaggle.json at:
       Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json
       Linux/Mac: ~/.kaggle/kaggle.json
  4. Run: python download_dataset.py
"""

import os
import zipfile
import sys

DATASET_SLUG = "paultimothymooney/chest-xray-pneumonia"
DEST_DIR = os.path.join(os.path.dirname(__file__), "data")


def check_kaggle_credentials():
    kaggle_dir = os.path.join(os.path.expanduser("~"), ".kaggle")
    cred_file = os.path.join(kaggle_dir, "kaggle.json")
    if not os.path.exists(cred_file):
        print("ERROR: kaggle.json not found.")
        print("  1. Go to https://www.kaggle.com/settings -> API -> Create New Token")
        print(f"  2. Move the downloaded kaggle.json to: {cred_file}")
        sys.exit(1)


def download_and_extract():
    check_kaggle_credentials()

    import kaggle  # imported here so missing package gives a clear error

    os.makedirs(DEST_DIR, exist_ok=True)

    print(f"Downloading '{DATASET_SLUG}' …")
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        DATASET_SLUG,
        path=DEST_DIR,
        unzip=False,
        quiet=False,
    )

    zip_name = DATASET_SLUG.split("/")[1] + ".zip"
    zip_path = os.path.join(DEST_DIR, zip_name)

    print(f"\nExtracting {zip_path} …")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DEST_DIR)
    os.remove(zip_path)

    # Kaggle extracts to data/chest_xray/chest_xray/... on some versions.
    # Flatten one extra level if present.
    nested = os.path.join(DEST_DIR, "chest_xray", "chest_xray")
    if os.path.isdir(nested):
        import shutil
        target = os.path.join(DEST_DIR, "chest_xray")
        for item in os.listdir(nested):
            shutil.move(os.path.join(nested, item), os.path.join(target, item))
        os.rmdir(nested)

    print("\nDataset ready.  Expected structure:")
    print("  data/chest_xray/train/NORMAL/")
    print("  data/chest_xray/train/PNEUMONIA/")
    print("  data/chest_xray/val/NORMAL/")
    print("  data/chest_xray/val/PNEUMONIA/")
    print("  data/chest_xray/test/NORMAL/")
    print("  data/chest_xray/test/PNEUMONIA/")


if __name__ == "__main__":
    download_and_extract()
