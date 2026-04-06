from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms


@dataclass
class PredictionResult:
    label: str
    disease_prediction: str
    confidence: float
    anomaly_score: float
    details: dict


class MedicalImageDataset(Dataset):
    """Custom dataset for medical images."""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(image_path).convert('L')  # Grayscale

        if self.transform:
            image = self.transform(image)

        return image, label


class MedicalCNN(nn.Module):
    """CNN for medical image classification."""

    def __init__(self, num_classes=2):
        super(MedicalCNN, self).__init__()

        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Conv Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Conv Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),

            # Conv Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class MedicalImageClassifier:
    """PyTorch-based classifier for medical images."""

    def __init__(self, input_shape=(224, 224, 1), num_classes=2, device=None):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.history = None

        # Define transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # For grayscale
        ])

    def build_model(self):
        """Build CNN model."""
        self.model = MedicalCNN(num_classes=self.num_classes).to(self.device)
        return self.model

    def load_model(self, model_path: str):
        """Load a trained model from disk."""
        if self.model is None:
            self.build_model()
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        return self.model

    def save_model(self, model_path: str, optimizer=None, epoch=None, loss=None):
        """Save the trained model to disk."""
        if self.model is not None:
            checkpoint = {
                'model_state_dict': self.model.state_dict(),
                'input_shape': self.input_shape,
                'num_classes': self.num_classes
            }
            if optimizer:
                checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            if epoch is not None:
                checkpoint['epoch'] = epoch
            if loss is not None:
                checkpoint['loss'] = loss

            torch.save(checkpoint, model_path)

    def preprocess_image(self, image_array: np.ndarray) -> torch.Tensor:
        """Preprocess image for model input."""
        # Convert numpy array to PIL Image
        if image_array.dtype != np.uint8:
            image_array = (image_array * 255).astype(np.uint8)
        image = Image.fromarray(image_array.squeeze(), mode='L')

        # Apply transforms
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        return tensor

    def predict(self, image_array: np.ndarray) -> PredictionResult:
        """Make prediction on a single image."""
        if self.model is None:
            raise ValueError("Model not loaded. Call build_model() or load_model() first.")

        self.model.eval()
        with torch.no_grad():
            tensor = self.preprocess_image(image_array)
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()

            # Anomaly score is probability of abnormal class (class 1)
            anomaly_score = probabilities[0][1].item()

        # Determine label
        label = "Abnormal" if predicted_class == 1 else "Normal"

        # Disease prediction based on modality and prediction
        modality = "X-ray"  # Default, could be passed as parameter
        if label == "Abnormal":
            if modality == "X-ray":
                disease_prediction = "Potential Abnormal Finding"
            else:  # MRI
                disease_prediction = "Potential Abnormal Finding"
        else:
            disease_prediction = "No significant abnormality detected"

        # Calculate basic image statistics for details
        img_normalized = image_array.astype(np.float32) / 255.0
        mean_intensity = float(np.mean(img_normalized))
        std_intensity = float(np.std(img_normalized))

        # Edge detection
        gx = np.abs(np.diff(img_normalized, axis=1))
        gy = np.abs(np.diff(img_normalized, axis=0))
        edge_energy = float((gx.mean() + gy.mean()) / 2.0)

        bright_ratio = float((img_normalized > 0.8).sum() / img_normalized.size)

        return PredictionResult(
            label=label,
            disease_prediction=disease_prediction,
            confidence=confidence,
            anomaly_score=anomaly_score,
            details={
                "mean_intensity": mean_intensity,
                "std_intensity": std_intensity,
                "edge_energy": edge_energy,
                "bright_ratio": bright_ratio,
                "predicted_class": predicted_class,
                "class_probabilities": probabilities[0].cpu().numpy().tolist()
            }
        )

    def train(self, train_loader, val_loader, num_epochs=50, learning_rate=0.001,
              patience=10, class_weights=None):
        """Train the model."""
        if self.model is None:
            self.build_model()

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

        # Early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }

        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

            train_loss /= len(train_loader)
            train_acc = 100 * train_correct / train_total

            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)

                    outputs = self.model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

            val_loss /= len(val_loader)
            val_acc = 100 * val_correct / val_total

            # Update learning rate
            scheduler.step(val_loss)

            # Record history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            print(f'Epoch [{epoch+1}/{num_epochs}], '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = self.model.state_dict()
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping at epoch {epoch+1}')
                    break

        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)

        self.history = history
        return history


# Global model instance
_classifier = None


def get_classifier() -> MedicalImageClassifier:
    """Get or create the global classifier instance."""
    global _classifier
    if _classifier is None:
        _classifier = MedicalImageClassifier()
    return _classifier


def predict_abnormality(gray_img: np.ndarray, modality: str = "X-ray") -> PredictionResult:
    """
    Predict abnormality using the trained CNN model.
    Falls back to heuristic if model not available.
    """
    classifier = get_classifier()

    try:
        # Try to load saved model
        model_path = Path(__file__).parent.parent / "models" / "medical_classifier.pth"
        if model_path.exists() and classifier.model is None:
            classifier.load_model(str(model_path))

        if classifier.model is not None:
            return classifier.predict(gray_img)
        else:
            # Fallback to heuristic model
            return _heuristic_predict(gray_img, modality)

    except Exception as e:
        print(f"Model prediction failed: {e}. Using heuristic fallback.")
        return _heuristic_predict(gray_img, modality)


def _heuristic_predict(gray_img: np.ndarray, modality: str) -> PredictionResult:
    """Fallback heuristic prediction (original logic)."""
    img = gray_img.astype(np.float32)
    img = img / 255.0

    mean_intensity = float(np.mean(img))
    std_intensity = float(np.std(img))

    gx = np.abs(np.diff(img, axis=1))
    gy = np.abs(np.diff(img, axis=0))
    edge_energy = float((gx.mean() + gy.mean()) / 2.0)

    bright_ratio = float((img > 0.8).sum() / img.size)

    if modality == "MRI":
        raw_score = (
            0.30 * std_intensity
            + 0.40 * edge_energy
            + 0.30 * bright_ratio
            + 0.10 * abs(mean_intensity - 0.45)
        )
    else:
        raw_score = (
            0.25 * std_intensity
            + 0.45 * edge_energy
            + 0.25 * bright_ratio
            + 0.10 * abs(mean_intensity - 0.50)
        )

    anomaly_score = float(max(0.0, min(1.0, raw_score * 5.0)))
    is_abnormal = anomaly_score >= 0.45

    if is_abnormal:
        label = "Abnormal"
        confidence = 0.55 + 0.45 * anomaly_score
    else:
        label = "Normal"
        confidence = 0.55 + 0.45 * (1.0 - anomaly_score)

    if modality == "X-ray":
        if anomaly_score >= 0.70:
            disease_prediction = "Possible Pneumonia"
        elif anomaly_score >= 0.45:
            disease_prediction = "Possible Tuberculosis"
        else:
            disease_prediction = "No major disease detected"
    else:
        if anomaly_score >= 0.70:
            disease_prediction = "Possible Brain Tumor"
        elif anomaly_score >= 0.45:
            disease_prediction = "Possible Stroke Lesion"
        else:
            disease_prediction = "No major disease detected"

    confidence = float(max(0.0, min(1.0, confidence)))

    return PredictionResult(
        label=label,
        disease_prediction=disease_prediction,
        confidence=confidence,
        anomaly_score=anomaly_score,
        details={
            "mean_intensity": mean_intensity,
            "std_intensity": std_intensity,
            "edge_energy": edge_energy,
            "bright_ratio": bright_ratio,
            "modality": modality,
        },
    )
