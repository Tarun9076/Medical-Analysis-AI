#!/usr/bin/env python3
"""
Data Preparation Script for Medical Image Classification

This script helps prepare your medical image dataset for training.
"""

import argparse
import shutil
from pathlib import Path
from PIL import Image
import os


def validate_image_file(file_path: Path) -> bool:
    """Check if file is a valid image."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def organize_dataset(source_dir: Path, target_dir: Path):
    """
    Organize images from source directory into train/normal and train/abnormal folders.

    Args:
        source_dir: Directory containing mixed images
        target_dir: Target data directory
    """
    if not source_dir.exists():
        print(f"Source directory {source_dir} does not exist!")
        return

    # Create target directories
    normal_dir = target_dir / "train" / "normal"
    abnormal_dir = target_dir / "train" / "abnormal"
    test_dir = target_dir / "test"

    normal_dir.mkdir(parents=True, exist_ok=True)
    abnormal_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # Find all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
    image_files = []

    for ext in image_extensions:
        image_files.extend(source_dir.glob(f"**/*{ext}"))
        image_files.extend(source_dir.glob(f"**/*{ext.upper()}"))

    if not image_files:
        print(f"No image files found in {source_dir}")
        return

    print(f"Found {len(image_files)} image files")

    # For now, we'll copy all files to normal directory
    # User will need to manually move abnormal images
    copied_count = 0
    for img_file in image_files:
        if validate_image_file(img_file):
            # Copy to normal directory initially
            target_file = normal_dir / img_file.name
            counter = 1
            while target_file.exists():
                stem = img_file.stem
                suffix = img_file.suffix
                target_file = normal_dir / f"{stem}_{counter}{suffix}"
                counter += 1

            shutil.copy2(img_file, target_file)
            copied_count += 1
        else:
            print(f"Skipping invalid image: {img_file}")

    print(f"Successfully copied {copied_count} images to {normal_dir}")
    print("\nNext steps:")
    print("1. Review the images in the 'normal' folder")
    print("2. Move any abnormal/disease images to the 'abnormal' folder")
    print("3. Optionally, move some images to the 'test' folder for final evaluation")
    print("4. Run the training script: python scripts/train_model.py")


def check_dataset_balance(data_dir: Path):
    """Check the balance of normal vs abnormal images."""
    normal_dir = data_dir / "train" / "normal"
    abnormal_dir = data_dir / "train" / "abnormal"

    normal_files = [f for f in normal_dir.glob("*") if f.is_file() and f.name != ".gitkeep"] if normal_dir.exists() else []
    abnormal_files = [f for f in abnormal_dir.glob("*") if f.is_file() and f.name != ".gitkeep"] if abnormal_dir.exists() else []
    normal_count = len(normal_files)
    abnormal_count = len(abnormal_files)

    print("Dataset Statistics:")
    print(f"Normal images: {normal_count}")
    print(f"Abnormal images: {abnormal_count}")
    print(f"Total: {normal_count + abnormal_count}")

    if normal_count > 0 and abnormal_count > 0:
        ratio = abnormal_count / normal_count
        print(f"Ratio: {ratio:.2f}")
        if ratio < 0.5 or ratio > 2.0:
            print("⚠️  Warning: Dataset is imbalanced. Consider collecting more images for the minority class.")
        else:
            print("✅ Dataset appears balanced.")
    else:
        print("❌ Need images in both normal and abnormal folders to train.")


def create_sample_data(data_dir: Path):
    """Create sample data structure with placeholder files."""
    print("Creating sample data structure...")

    # Create directories
    dirs = [
        data_dir / "train" / "normal",
        data_dir / "train" / "abnormal",
        data_dir / "test"
    ]

    for dir_path in dirs:
        dir_path.mkdir(parents=True, exist_ok=True)

    # Create README files
    readme_content = """
Medical Image Dataset Structure:

train/
├── normal/     # Put normal medical images here (X-rays, MRIs, etc.)
└── abnormal/   # Put abnormal/disease images here

test/           # Optional test images for final evaluation

Supported formats: PNG, JPG, JPEG, BMP, TIFF

Recommendations:
- Use consistent image sizes (e.g., 512x512 or larger)
- Include at least 50-100 images per class for good results
- Ensure images are properly labeled (normal vs abnormal)
- Use high-quality, medical-grade images when possible

After organizing your images, run:
python scripts/train_model.py
"""

    with open(data_dir / "README.md", 'w') as f:
        f.write(readme_content)

    print(f"Created sample structure in {data_dir}")
    print("See README.md in the data directory for instructions.")


def main():
    parser = argparse.ArgumentParser(description='Prepare Medical Image Dataset')
    parser.add_argument('--source-dir', type=str,
                        help='Source directory containing mixed images')
    parser.add_argument('--target-dir', type=str, default='../data',
                        help='Target data directory')
    parser.add_argument('--check-balance', action='store_true',
                        help='Check dataset balance')
    parser.add_argument('--create-sample', action='store_true',
                        help='Create sample data structure')

    args = parser.parse_args()

    script_dir = Path(__file__).parent
    target_dir = script_dir.parent / "data"

    if args.create_sample:
        create_sample_data(target_dir)
    elif args.check_balance:
        check_dataset_balance(target_dir)
    elif args.source_dir:
        source_dir = Path(args.source_dir)
        organize_dataset(source_dir, target_dir)
    else:
        print("Usage examples:")
        print("1. Create sample structure: python scripts/prepare_data.py --create-sample")
        print("2. Organize existing images: python scripts/prepare_data.py --source-dir /path/to/images")
        print("3. Check dataset balance: python scripts/prepare_data.py --check-balance")


if __name__ == "__main__":
    main()