#!/usr/bin/env python3
"""
Test script to verify the AI model setup and basic functionality.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing imports...")
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")

        import torchvision
        print(f"✅ TorchVision {torchvision.__version__}")

        from sklearn.metrics import classification_report
        print("✅ Scikit-learn")

        import matplotlib.pyplot as plt
        print("✅ Matplotlib")

        from model import MedicalImageClassifier, predict_abnormality
        print("✅ Custom model module")

        from utils import load_image_to_grayscale_array, augment_image
        print("✅ Utils module")

        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_model_creation():
    """Test CNN model creation."""
    print("\nTesting model creation...")
    try:
        import torch
        from model import MedicalImageClassifier

        classifier = MedicalImageClassifier()
        model = classifier.build_model()

        print(f"✅ Model created with {sum(p.numel() for p in model.parameters())} parameters")
        print(f"✅ Model device: {next(model.parameters()).device}")

        # Test forward pass with dummy input
        model.eval()  # Set to eval mode for batch norm
        dummy_input = torch.randn(1, 1, 224, 224)
        with torch.no_grad():
            output = model(dummy_input)
            print(f"✅ Forward pass successful, output shape: {output.shape}")

        return True
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False

def create_test_image(size=(224, 224), pattern="gradient"):
    """Create a simple test image."""
    img = Image.new('L', size, color=128)  # Grayscale

    if pattern == "gradient":
        # Create a simple gradient
        draw = ImageDraw.Draw(img)
        for x in range(size[0]):
            for y in range(size[1]):
                color = int(255 * (x / size[0]))
                draw.point((x, y), fill=color)
    elif pattern == "circles":
        # Create some circles
        draw = ImageDraw.Draw(img)
        draw.ellipse([50, 50, 150, 150], fill=255)
        draw.ellipse([100, 100, 200, 200], fill=0)

    return img

def test_image_processing():
    """Test image loading and preprocessing."""
    print("\nTesting image processing...")
    try:
        from utils import load_image_to_grayscale_array, augment_image

        # Create test image
        test_img = create_test_image()
        print(f"✅ Created test image: {test_img.size}")

        # Test loading
        img_array = load_image_to_grayscale_array(test_img, size=224)
        print(f"✅ Image loaded as array: {img_array.shape}, dtype: {img_array.dtype}")

        # Test augmentation
        aug_img = augment_image(test_img)
        print(f"✅ Image augmented: {aug_img.size}")

        return True
    except Exception as e:
        print(f"❌ Image processing failed: {e}")
        return False

def test_prediction_pipeline():
    """Test the full prediction pipeline."""
    print("\nTesting prediction pipeline...")
    try:
        from model import predict_abnormality
        from utils import load_image_to_grayscale_array

        # Create test image
        test_img = create_test_image()

        # Convert to array
        img_array = load_image_to_grayscale_array(test_img, size=224)

        # Test prediction (should fall back to heuristic since no trained model)
        result = predict_abnormality(img_array, modality="X-ray")

        print("✅ Prediction result:")
        print(f"  Label: {result.label}")
        print(f"  Confidence: {result.confidence:.3f}")
        print(f"  Anomaly Score: {result.anomaly_score:.3f}")
        print(f"  Disease Prediction: {result.disease_prediction}")

        return True
    except Exception as e:
        print(f"❌ Prediction pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_data_directories():
    """Check if data directories exist and have content."""
    print("\nChecking data directories...")

    data_dir = Path(__file__).parent.parent / "data"
    train_normal = data_dir / "train" / "normal"
    train_abnormal = data_dir / "train" / "abnormal"

    print(f"Data directory: {data_dir}")

    if data_dir.exists():
        print("✅ Data directory exists")
    else:
        print("❌ Data directory missing - run: python scripts/prepare_data.py --create-sample")

    if train_normal.exists():
        normal_count = len(list(train_normal.glob("*")))
        print(f"✅ Normal training images: {normal_count}")
    else:
        print("❌ Normal training directory missing")

    if train_abnormal.exists():
        abnormal_count = len(list(train_abnormal.glob("*")))
        print(f"✅ Abnormal training images: {abnormal_count}")
    else:
        print("❌ Abnormal training directory missing")

def main():
    """Run all tests."""
    print("=== Medical AI Model Test Suite ===\n")

    tests = [
        ("Package Imports", test_imports),
        ("Model Creation", test_model_creation),
        ("Image Processing", test_image_processing),
        ("Prediction Pipeline", test_prediction_pipeline),
    ]

    passed = 0
    total = len(tests)

    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print('='*50)

        if test_func():
            passed += 1
            print(f"✅ {test_name}: PASSED")
        else:
            print(f"❌ {test_name}: FAILED")

    print(f"\n{'='*50}")
    print(f"Test Results: {passed}/{total} tests passed")
    print('='*50)

    if passed == total:
        print("🎉 All tests passed! Your setup is ready.")
        print("\nNext steps:")
        print("1. Add training images to data/train/normal/ and data/train/abnormal/")
        print("2. Run: python scripts/train_model.py")
        print("3. Run: streamlit run app.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")

    # Check data directories
    check_data_directories()

if __name__ == "__main__":
    main()