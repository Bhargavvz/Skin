"""
Skin Cancer Detection — Dataset Download & Preparation
======================================================
Downloads the ISIC 2019 dataset from Kaggle, organizes images into class
folders, computes class weights, and creates stratified train/val/test splits.

Usage:
    python data/download_data.py --config configs/config.yaml
"""

import os
import sys
import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def extract_zip_with_progress(zip_path: str, extract_to: str) -> None:
    """Extract a zip file with a tqdm progress bar."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        total_size = sum(m.file_size for m in members)
        
        desc = f"  Extracting {Path(zip_path).name}"
        with tqdm(total=total_size, unit="B", unit_scale=True, desc=desc, dynamic_ncols=True) as pbar:
            for member in members:
                zf.extract(member, extract_to)
                pbar.update(member.file_size)


def download_isic2019(raw_dir: str) -> None:
    """
    Download ISIC 2019 dataset from Kaggle with progress bars.
    
    Uses Kaggle CLI (subprocess) for visible download progress,
    and tqdm for extraction progress.
    
    Requires ~/.kaggle/kaggle.json credentials.
    """
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    if (raw_path / "ISIC_2019_Training_Input").exists():
        print("[INFO] ISIC 2019 images already downloaded. Skipping.")
        return

    # Also check for extracted images in subdirectories
    found_images = list(raw_path.rglob("ISIC_2019_Training_Input"))
    if found_images:
        print(f"[INFO] Found images at {found_images[0]}. Skipping download.")
        return

    print("=" * 70)
    print("  📥 Downloading ISIC 2019 Dataset from Kaggle")
    print("=" * 70)
    print("  Dataset: andrewmvd/isic-2019 (~9 GB)")
    print("  This may take 15-30 minutes depending on connection speed.")
    print("")

    # ── Method 1: Kaggle CLI (best progress output) ──────────────────
    try:
        print("[1/2] Downloading dataset via Kaggle CLI...")
        print("─" * 50)
        
        result = subprocess.run(
            [
                sys.executable, "-m", "kaggle",
                "datasets", "download",
                "-d", "andrewmvd/isic-2019",
                "-p", str(raw_path),
                "--force",
            ],
            capture_output=False,  # Show output directly to terminal
            text=True,
            timeout=7200,  # 2 hour timeout
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"Kaggle CLI returned exit code {result.returncode}")
        
        print("─" * 50)
        print("[INFO] Download complete!")

    except FileNotFoundError:
        # Kaggle CLI not found — try Python API with manual progress
        print("[WARN] Kaggle CLI not in PATH. Trying Python API...")
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()

            print("[1/2] Downloading training images (this may appear stuck — it's a ~9GB download)...")
            print("      Check disk usage with: watch -n5 'du -sh data/raw/'")
            api.dataset_download_files(
                "andrewmvd/isic-2019",
                path=str(raw_path),
                unzip=False,
                quiet=False,
            )
            print("[INFO] Download complete!")

        except ImportError:
            print("[ERROR] Kaggle package not installed!")
            print("  Run: pip install kaggle")
            print("  Then place your API key at ~/.kaggle/kaggle.json")
            sys.exit(1)

    except subprocess.TimeoutExpired:
        print("[ERROR] Download timed out after 2 hours.")
        print("  Try downloading manually from:")
        print("  https://www.kaggle.com/datasets/andrewmvd/isic-2019")
        sys.exit(1)

    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print("\n[FALLBACK] Manual download options:")
        print("  Option 1 — Kaggle CLI:")
        print("    kaggle datasets download -d andrewmvd/isic-2019 -p data/raw/")
        print("")
        print("  Option 2 — Browser:")
        print("    1. Go to https://www.kaggle.com/datasets/andrewmvd/isic-2019")
        print("    2. Click 'Download' and extract to:", raw_dir)
        print("    3. Re-run: python data/download_data.py --skip-download")
        sys.exit(1)

    # ── Extract with progress bar ─────────────────────────────────────
    zip_files = list(raw_path.glob("*.zip"))
    if zip_files:
        print(f"\n[2/2] Extracting {len(zip_files)} archive(s)...")
        for zf in zip_files:
            extract_zip_with_progress(str(zf), str(raw_path))
            os.remove(str(zf))
            print(f"  ✓ Removed archive: {zf.name}")
    else:
        print("[INFO] No zip files found — data may already be extracted.")

    print("\n[INFO] ✅ Download & extraction complete!")


def organize_images(raw_dir: str, processed_dir: str, classes: list) -> pd.DataFrame:
    """
    Read ground truth CSV and organize images into class folders.
    Returns a DataFrame with columns: [image, label, label_idx]
    """
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)

    # Find the ground truth CSV
    gt_csv = None
    for candidate in [
        raw_path / "ISIC_2019_Training_GroundTruth.csv",
        raw_path / "ISIC2019" / "ISIC_2019_Training_GroundTruth.csv",
    ]:
        if candidate.exists():
            gt_csv = candidate
            break

    if gt_csv is None:
        # Try to find it anywhere in raw_dir
        found = list(raw_path.rglob("*GroundTruth*.csv"))
        if found:
            gt_csv = found[0]
        else:
            print("[ERROR] Ground truth CSV not found!")
            print(f"  Searched in: {raw_dir}")
            sys.exit(1)

    print(f"\n[INFO] Loading ground truth from: {gt_csv}")
    df = pd.read_csv(gt_csv)

    # The CSV has one-hot encoded columns for each class
    # Find the class for each image
    image_col = df.columns[0]  # Usually 'image'
    class_cols = [c for c in df.columns[1:] if c in classes]

    if not class_cols:
        # Try matching case-insensitively
        class_cols = [c for c in df.columns[1:] if c.upper() in [cl.upper() for cl in classes]]

    print(f"[INFO] Found {len(df)} images across {len(class_cols)} classes")

    # Find image directory
    img_dir = None
    for candidate in [
        raw_path / "ISIC_2019_Training_Input",
        raw_path / "ISIC2019" / "ISIC_2019_Training_Input",
    ]:
        if candidate.exists():
            img_dir = candidate
            break

    if img_dir is None:
        found = list(raw_path.rglob("ISIC_2019_Training_Input"))
        if found:
            img_dir = found[0]
        else:
            # Try any directory with images
            for d in raw_path.rglob("*"):
                if d.is_dir() and list(d.glob("*.jpg")):
                    img_dir = d
                    break

    if img_dir is None:
        print("[ERROR] Image directory not found!")
        sys.exit(1)

    print(f"[INFO] Image directory: {img_dir}")

    # Build records
    records = []
    skipped = 0

    for _, row in df.iterrows():
        img_name = row[image_col]

        # Find the class (column with value 1.0)
        label = None
        for col in class_cols:
            if float(row[col]) == 1.0:
                label = col
                break

        if label is None:
            skipped += 1
            continue

        # Find the image file
        img_file = None
        for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
            candidate = img_dir / f"{img_name}{ext}"
            if candidate.exists():
                img_file = candidate
                break

        if img_file is None:
            # Try with original name (might already have extension)
            if (img_dir / img_name).exists():
                img_file = img_dir / img_name

        if img_file is None:
            skipped += 1
            continue

        label_idx = classes.index(label) if label in classes else -1
        if label_idx == -1:
            # Case-insensitive match
            for i, cl in enumerate(classes):
                if cl.upper() == label.upper():
                    label_idx = i
                    label = cl
                    break

        if label_idx == -1:
            skipped += 1
            continue

        # Copy to class folder
        class_dir = proc_path / label
        class_dir.mkdir(parents=True, exist_ok=True)
        dest = class_dir / img_file.name

        if not dest.exists():
            shutil.copy2(str(img_file), str(dest))

        records.append({
            "image": str(dest),
            "filename": img_file.name,
            "label": label,
            "label_idx": label_idx,
        })

    if skipped > 0:
        print(f"[WARN] Skipped {skipped} images (missing file or label)")

    result_df = pd.DataFrame(records)
    print(f"\n[INFO] Organized {len(result_df)} images into {len(result_df['label'].unique())} classes")

    # Print class distribution
    print("\n" + "=" * 50)
    print("  Class Distribution")
    print("=" * 50)
    for label in classes:
        count = len(result_df[result_df["label"] == label])
        bar = "█" * (count // 200)
        print(f"  {label:>5s}: {count:>6d}  {bar}")
    print("=" * 50)

    return result_df


def create_splits(
    df: pd.DataFrame,
    csv_dir: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict:
    """
    Create stratified train/val/test splits preserving class distribution.
    Saves split CSVs and returns class weights.
    """
    csv_path = Path(csv_dir)
    csv_path.mkdir(parents=True, exist_ok=True)

    # Stratified split
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["label_idx"],
        random_state=seed,
    )

    relative_test = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["label_idx"],
        random_state=seed,
    )

    # Save splits
    train_df.to_csv(csv_path / "train.csv", index=False)
    val_df.to_csv(csv_path / "val.csv", index=False)
    test_df.to_csv(csv_path / "test.csv", index=False)

    print(f"\n[INFO] Split sizes:")
    print(f"  Train: {len(train_df):>6d} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Val:   {len(val_df):>6d} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  Test:  {len(test_df):>6d} ({len(test_df)/len(df)*100:.1f}%)")

    # Compute class weights (inverse frequency)
    class_counts = train_df["label_idx"].value_counts().sort_index()
    total = len(train_df)
    num_classes = len(class_counts)
    class_weights = total / (num_classes * class_counts.values)

    # Normalize weights
    class_weights = class_weights / class_weights.sum() * num_classes

    weights_df = pd.DataFrame({
        "class_idx": range(num_classes),
        "class_name": [df[df["label_idx"] == i]["label"].iloc[0] for i in range(num_classes)],
        "count": class_counts.values,
        "weight": class_weights,
    })
    weights_df.to_csv(csv_path / "class_weights.csv", index=False)

    print(f"\n[INFO] Class weights (for handling imbalance):")
    for _, row in weights_df.iterrows():
        print(f"  {row['class_name']:>5s}: count={int(row['count']):>5d}  weight={row['weight']:.4f}")

    return {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "class_weights": class_weights.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Download and prepare ISIC 2019 dataset")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--skip-download", action="store_true", help="Skip download, only reorganize")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["data"]

    print("\n" + "=" * 70)
    print("  Skin Cancer Detection — Data Preparation Pipeline")
    print("=" * 70)

    # Step 1: Download
    if not args.skip_download:
        download_isic2019(data_cfg["raw_dir"])

    # Step 2: Organize into class folders
    df = organize_images(
        raw_dir=data_cfg["raw_dir"],
        processed_dir=data_cfg["processed_dir"],
        classes=data_cfg["classes"],
    )

    # Step 3: Create stratified splits
    splits = create_splits(
        df=df,
        csv_dir=data_cfg["csv_dir"],
        train_ratio=data_cfg["train_ratio"],
        val_ratio=data_cfg["val_ratio"],
        test_ratio=data_cfg["test_ratio"],
        seed=config["project"]["seed"],
    )

    print("\n" + "=" * 70)
    print("  ✅ Data preparation complete!")
    print(f"  Processed images: {data_cfg['processed_dir']}")
    print(f"  Split CSVs:       {data_cfg['csv_dir']}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
