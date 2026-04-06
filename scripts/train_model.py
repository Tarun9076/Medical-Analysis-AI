#!/usr/bin/env python3
"""
Medical Image Classification Training Script

This script trains a CNN model to classify medical images as normal or abnormal.
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from PIL import Image
import torchvision.transforms as transforms

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))
from model import MedicalImageClassifier, MedicalImageDataset
from utils import count_images_in_folder, get_class_weights


def load_dataset(data_dir: Path, img_size: int = 224, validation_split: float = 0.2, max_normal: int = None, max_abnormal: int = None, test_size: int = 0):
    """
    Load and prepare dataset for PyTorch training.

    Args:
        data_dir: Path to data directory containing train/normal and train/abnormal folders
        img_size: Target image size
        validation_split: Fraction of data to use for validation

    Returns:
        Tuple of (train_loader, val_loader, class_weights)
    """
    normal_dir = data_dir / "train" / "normal"
    abnormal_dir = data_dir / "train" / "abnormal"

    if not normal_dir.exists() or not abnormal_dir.exists():
        raise ValueError(f"Training directories not found: {normal_dir}, {abnormal_dir}")

    # Collect all image paths and labels
    normal_files = list(normal_dir.glob("*.png")) + list(normal_dir.glob("*.jpg")) + list(normal_dir.glob("*.jpeg"))
    abnormal_files = list(abnormal_dir.glob("*.png")) + list(abnormal_dir.glob("*.jpg")) + list(abnormal_dir.glob("*.jpeg"))

    # Sample images if limits specified
    if max_normal and len(normal_files) > max_normal:
        normal_files = np.random.choice(normal_files, max_normal, replace=False).tolist()
    if max_abnormal and len(abnormal_files) > max_abnormal:
        abnormal_files = np.random.choice(abnormal_files, max_abnormal, replace=False).tolist()

    print(f"Loading {len(normal_files)} normal images...")
    print(f"Loading {len(abnormal_files)} abnormal images...")

    # Create augmented datasets
    all_normal_files = []
    all_abnormal_files = []

    # Original images
    all_normal_files.extend(normal_files)
    all_abnormal_files.extend(abnormal_files)

    # Augmented images (create 2 versions each)
    from utils import augment_image
    for img_file in normal_files:
        try:
            img = Image.open(img_file)
            for _ in range(2):
                aug_img = augment_image(img)
                # Save augmented image temporarily
                temp_path = img_file.parent / f"aug_{np.random.randint(10000)}_{img_file.name}"
                aug_img.save(temp_path)
                all_normal_files.append(temp_path)
        except Exception as e:
            print(f"Error augmenting {img_file}: {e}")

    for img_file in abnormal_files:
        try:
            img = Image.open(img_file)
            for _ in range(2):
                aug_img = augment_image(img)
                temp_path = img_file.parent / f"aug_{np.random.randint(10000)}_{img_file.name}"
                aug_img.save(temp_path)
                all_abnormal_files.append(temp_path)
        except Exception as e:
            print(f"Error augmenting {img_file}: {e}")

    print(f"After augmentation: {len(all_normal_files)} normal, {len(all_abnormal_files)} abnormal samples")

    # Combine all file paths and labels
    all_files = all_normal_files + all_abnormal_files
    all_labels = [0] * len(all_normal_files) + [1] * len(all_abnormal_files)

    # Split into train/validation/test
    if test_size > 0:
        # First split out test set
        train_val_files, test_files, train_val_labels, test_labels = train_test_split(
            all_files, all_labels, test_size=test_size, random_state=42, stratify=all_labels
        )
        # Then split remaining into train/validation
        train_files, val_files, train_labels, val_labels = train_test_split(
            train_val_files, train_val_labels, test_size=validation_split, random_state=42, stratify=train_val_labels
        )
    else:
        # Split into train/validation only
        train_files, val_files, train_labels, val_labels = train_test_split(
            all_files, all_labels, test_size=validation_split, random_state=42, stratify=all_labels
        )
        test_files, test_labels = [], []

    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Create datasets
    train_dataset = MedicalImageDataset(train_files, train_labels, transform=train_transform)
    val_dataset = MedicalImageDataset(val_files, val_labels, transform=val_transform)

    if test_size > 0:
        test_dataset = MedicalImageDataset(test_files, test_labels, transform=val_transform)
        print(f"Test set: {len(test_dataset)} samples")
    else:
        test_dataset = None

    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")

    # Calculate class weights
    class_weights = get_class_weights(data_dir)
    class_weights = torch.tensor([class_weights[0], class_weights[1]], dtype=torch.float32)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    class_weights = class_weights.to(device)

    return train_dataset, val_dataset, test_dataset, class_weights


def plot_training_history(history, save_path: Path):
    """Plot and save training history."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    # Accuracy
    ax1.plot(history['train_acc'], label='Training Accuracy')
    ax1.plot(history['val_acc'], label='Validation Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.legend()
    ax1.grid(True)

    # Loss
    ax2.plot(history['train_loss'], label='Training Loss')
    ax2.plot(history['val_loss'], label='Validation Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path / "training_history.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Save history as CSV
    history_df = pd.DataFrame(history)
    history_df.to_csv(save_path / "training_history.csv")


def plot_confusion_matrix(cm, save_path: Path, labels=None):
    """Plot and save a confusion matrix."""
    if labels is None:
        labels = ['Normal', 'Abnormal']

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=labels,
           yticklabels=labels,
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')

    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')

    fig.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def evaluate_model(model, val_loader, device, save_path: Path):
    """Evaluate model performance and save results."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Classification report
    report = classification_report(all_labels, all_preds, target_names=['Normal', 'Abnormal'])
    print("\nClassification Report:")
    print(report)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)

    # Save results
    with open(save_path / "evaluation_report.txt", 'w') as f:
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))

    # Plot confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=['Normal', 'Abnormal'],
           yticklabels=['Normal', 'Abnormal'],
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')

    # Rotate tick labels and set alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Loop over data dimensions and create text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    plt.savefig(save_path / "confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    accuracy = np.mean(np.array(all_preds) == np.array(all_labels)) if len(all_labels) > 0 else 0.0
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'classification_report': report,
        'confusion_matrix': cm
    }


def main():
    parser = argparse.ArgumentParser(description='Train Medical Image Classification Model')
    parser.add_argument('--data-dir', type=str, default='../data',
                        help='Path to data directory')
    parser.add_argument('--img-size', type=int, default=224,
                        help='Image size for training')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--validation-split', type=float, default=0.2,
                        help='Validation split ratio')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--model-save-dir', type=str, default='../models',
                        help='Directory to save trained model')
    parser.add_argument('--results-dir', type=str, default='../results',
                        help='Directory to save training results')
    parser.add_argument('--max-normal', type=int, default=None,
                        help='Maximum number of normal images to use (None = use all)')
    parser.add_argument('--max-abnormal', type=int, default=None,
                        help='Maximum number of abnormal images to use (None = use all)')
    parser.add_argument('--test-size', type=int, default=0,
                        help='Number of images to reserve for testing (0 = no separate test set)')

    args = parser.parse_args()

    # Setup paths
    script_dir = Path(__file__).parent
    data_dir = script_dir.parent / "data"
    model_save_dir = script_dir.parent / "models"
    results_dir = script_dir.parent / "results"

    # Create directories
    model_save_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    # Create timestamped results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = results_dir / f"training_{timestamp}"
    results_dir.mkdir(exist_ok=True)

    print("=== Medical Image Classification Training ===")
    print(f"Data directory: {data_dir}")
    print(f"Image size: {args.img_size}x{args.img_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Results directory: {results_dir}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    try:
        # Load dataset
        print("\nLoading dataset...")
        train_dataset, val_dataset, test_dataset, class_weights = load_dataset(
            data_dir, args.img_size, args.validation_split, args.max_normal, args.max_abnormal, args.test_size
        )

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0) if test_dataset else None

        # Build model
        print("\nBuilding model...")
        classifier = MedicalImageClassifier(input_shape=(args.img_size, args.img_size, 1))
        model = classifier.build_model()

        print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

        # Train model
        print("\nTraining model...")
        history = classifier.train(
            train_loader, val_loader,
            num_epochs=args.epochs,
            learning_rate=args.learning_rate,
            class_weights=class_weights
        )

        # Save training history
        plot_training_history(history, results_dir)

        # Evaluate on test set if available
        if test_loader:
            print("\nEvaluating on test set...")
            test_dir = results_dir / "test_evaluation"
            test_dir.mkdir(parents=True, exist_ok=True)
            test_metrics = evaluate_model(model, test_loader, device, test_dir)
            print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
            print(f"Test Precision: {test_metrics['precision']:.4f}")
            print(f"Test Recall: {test_metrics['recall']:.4f}")
            print(f"Test F1-Score: {test_metrics['f1']:.4f}")

        # Evaluate validation set
        print("\nEvaluating validation set...")
        val_dir = results_dir / "validation_evaluation"
        val_dir.mkdir(parents=True, exist_ok=True)
        evaluate_model(model, val_loader, device, val_dir)

        # Save final model
        model_path = model_save_dir / "medical_classifier.pth"
        classifier.save_model(str(model_path))
        print(f"\nModel saved to: {model_path}")

        # Save model architecture
        with open(results_dir / "model_architecture.txt", 'w') as f:
            f.write(str(model))
            f.write(f"\n\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

        print(f"\nTraining completed! Results saved to: {results_dir}")

    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()