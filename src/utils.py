from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
from typing import Tuple, List
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def load_image_to_grayscale_array(image: Image.Image, size: int = 256) -> np.ndarray:
    """
    Load and convert an image to a grayscale numpy array.

    Args:
        image: PIL Image object
        size: Target size for resizing (square)

    Returns:
        Grayscale image as numpy array with shape (size, size), values 0-255
    """
    if image is None:
        raise ValueError("Image cannot be None")

    # Convert to grayscale
    image = image.convert("L")

    # Resize
    image = image.resize((size, size), Image.Resampling.LANCZOS)

    # Convert to array
    img_array = np.array(image, dtype=np.float32)

    return img_array


def preprocess_image(image: Image.Image, size: int = 224) -> np.ndarray:
    """
    Preprocess an image for model input: convert to grayscale, resize, and reshape.

    Args:
        image: PIL Image object
        size: Target size for resizing (square)

    Returns:
        Preprocessed image as numpy array with shape (1, size, size, 1), values 0-255
    """
    if image is None:
        raise ValueError("Image cannot be None")

    # Convert to grayscale
    image = image.convert("L")

    # Resize with high-quality resampling
    image = image.resize((size, size), Image.Resampling.LANCZOS)

    # Convert to array
    img_array = np.array(image, dtype=np.float32)

    # Add channel dimension for grayscale
    img_array = np.expand_dims(img_array, axis=-1)

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def count_images_in_folder(folder: Path) -> int:
    """
    Count the number of valid image files in a folder.

    Args:
        folder: Path to the folder

    Returns:
        Number of image files
    """
    if not folder.exists() or not folder.is_dir():
        return 0

    valid_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in valid_ext)


def augment_image(image: Image.Image) -> Image.Image:
    """
    Apply random augmentations to an image: flip and rotation.

    Args:
        image: PIL Image object

    Returns:
        Augmented PIL Image
    """
    if image is None:
        raise ValueError("Image cannot be None")

    # Convert to grayscale if not already
    image = image.convert("L")

    # Random horizontal flip
    if np.random.rand() > 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    # Random vertical flip
    if np.random.rand() > 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    # Random rotation (-15 to 15 degrees)
    angle = np.random.uniform(-15, 15)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)

    # Random brightness adjustment
    if np.random.rand() > 0.5:
        enhancer = ImageEnhance.Brightness(image)
        factor = np.random.uniform(0.8, 1.2)
        image = enhancer.enhance(factor)

    # Random contrast adjustment
    if np.random.rand() > 0.5:
        enhancer = ImageEnhance.Contrast(image)
        factor = np.random.uniform(0.8, 1.2)
        image = enhancer.enhance(factor)

    return image


def highlight_area(image: Image.Image, contrast_factor: float = 2.0, brightness_factor: float = 1.5) -> Image.Image:
    """
    Enhance image contrast and brightness to highlight areas.

    Args:
        image: PIL Image object
        contrast_factor: Factor for contrast enhancement
        brightness_factor: Factor for brightness enhancement

    Returns:
        Enhanced PIL Image
    """
    if image is None:
        raise ValueError("Image cannot be None")

    # Ensure RGB mode for enhancement
    image = image.convert("RGB")

    # Enhance contrast
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(contrast_factor)

    # Enhance brightness
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(brightness_factor)

    return image


def interpret_prediction(prediction: float) -> Tuple[str, float]:
    """
    Interpret a model prediction into a label and confidence score.

    Args:
        prediction: Float between 0 and 1 representing abnormality probability

    Returns:
        Tuple of (label, confidence)
    """
    if not (0 <= prediction <= 1):
        raise ValueError("Prediction must be between 0 and 1")

    confidence = prediction if prediction > 0.5 else 1 - prediction
    label = "Abnormal (Disease Detected)" if prediction > 0.5 else "Normal"

    return label, confidence


def create_data_generator(data_dir: Path, batch_size: int = 32, img_size: int = 224,
                         validation_split: float = 0.2, augment: bool = True):
    """
    Create TensorFlow data generators for training and validation.

    Args:
        data_dir: Path to data directory
        batch_size: Batch size for generators
        img_size: Target image size
        validation_split: Validation split ratio
        augment: Whether to apply data augmentation

    Returns:
        Tuple of (train_generator, validation_generator, train_samples, val_samples)
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split,
        horizontal_flip=augment,
        vertical_flip=augment,
        rotation_range=15 if augment else 0,
        brightness_range=[0.8, 1.2] if augment else None,
        fill_mode='nearest'
    )

    train_generator = train_datagen.flow_from_directory(
        str(data_dir / "train"),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        color_mode='grayscale',
        subset='training',
        shuffle=True
    )

    validation_generator = train_datagen.flow_from_directory(
        str(data_dir / "train"),
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        color_mode='grayscale',
        subset='validation',
        shuffle=False
    )

    return train_generator, validation_generator


def load_dataset_from_directory(data_dir: Path, img_size: int = 224,
                               validation_split: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load entire dataset into memory for training.

    Args:
        data_dir: Path to data directory
        img_size: Target image size
        validation_split: Validation split ratio

    Returns:
        Tuple of (X_train, X_val, y_train, y_val)
    """
    train_gen, val_gen = create_data_generator(
        data_dir, batch_size=1000, img_size=img_size,
        validation_split=validation_split, augment=False
    )

    # Load all training data
    X_train_list = []
    y_train_list = []
    for batch_x, batch_y in train_gen:
        X_train_list.append(batch_x)
        y_train_list.append(batch_y)
        if len(X_train_list) * train_gen.batch_size >= train_gen.samples:
            break

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)

    # Load all validation data
    X_val_list = []
    y_val_list = []
    for batch_x, batch_y in val_gen:
        X_val_list.append(batch_x)
        y_val_list.append(batch_y)
        if len(X_val_list) * val_gen.batch_size >= val_gen.samples:
            break

    X_val = np.concatenate(X_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)

    return X_train, X_val, y_train, y_val


def get_class_weights(data_dir: Path) -> dict:
    """
    Calculate class weights to handle imbalanced datasets.

    Args:
        data_dir: Path to data directory

    Returns:
        Dictionary of class weights
    """
    normal_count = count_images_in_folder(data_dir / "train" / "normal")
    abnormal_count = count_images_in_folder(data_dir / "train" / "abnormal")

    total = normal_count + abnormal_count
    if total == 0:
        return {0: 1.0, 1: 1.0}

    # Calculate weights inversely proportional to class frequency
    weight_normal = total / (2 * normal_count)
    weight_abnormal = total / (2 * abnormal_count)

    return {0: weight_normal, 1: weight_abnormal}


def highlight_area(image: Image.Image, contrast_factor: float = 2.0, brightness_factor: float = 1.5) -> Image.Image:
    """
    Enhance image contrast and brightness to highlight areas.

    Args:
        image: PIL Image object
        contrast_factor: Factor for contrast enhancement
        brightness_factor: Factor for brightness enhancement

    Returns:
        Enhanced PIL Image
    """
    if image is None:
        raise ValueError("Image cannot be None")

    # Ensure RGB mode for enhancement
    image = image.convert("RGB")

    # Enhance contrast
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(contrast_factor)

    # Enhance brightness
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(brightness_factor)

    return image


def interpret_prediction(prediction: float) -> Tuple[str, float]:
    """
    Interpret a model prediction into a label and confidence score.

    Args:
        prediction: Float between 0 and 1 representing abnormality probability

    Returns:
        Tuple of (label, confidence)
    """
    if not (0 <= prediction <= 1):
        raise ValueError("Prediction must be between 0 and 1")

    confidence = prediction if prediction > 0.5 else 1 - prediction
    label = "Abnormal (Disease Detected)" if prediction > 0.5 else "Normal"

    return label, confidence