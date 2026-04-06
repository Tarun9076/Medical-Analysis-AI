from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PredictionResult:
    label: str
    disease_prediction: str
    confidence: float
    anomaly_score: float
    details: dict


def _normalize_score(score: float) -> float:
    return float(max(0.0, min(1.0, score)))


def predict_abnormality(gray_img: np.ndarray, modality: str = "X-ray") -> PredictionResult:
    """
    Minimal, heuristic-based detector for demo purposes.
    Not for medical use.
    """
    img = gray_img.astype(np.float32)
    img = img / 255.0

    # Basic image signals that can act like "abnormality indicators"
    mean_intensity = float(np.mean(img))
    std_intensity = float(np.std(img))

    # Edge energy can represent unusual structures.
    gx = np.abs(np.diff(img, axis=1))
    gy = np.abs(np.diff(img, axis=0))
    edge_energy = float((gx.mean() + gy.mean()) / 2.0)

    # Highlight very bright regions as potential suspicious zones.
    bright_ratio = float((img > 0.8).sum() / img.size)

    # Modality-aware weighted scoring.
    if modality == "MRI":
        raw_score = (
            0.30 * std_intensity
            + 0.40 * edge_energy
            + 0.30 * bright_ratio
            + 0.10 * abs(mean_intensity - 0.45)
        )
    else:  # X-ray default
        raw_score = (
            0.25 * std_intensity
            + 0.45 * edge_energy
            + 0.25 * bright_ratio
            + 0.10 * abs(mean_intensity - 0.50)
        )

    anomaly_score = _normalize_score(raw_score * 2.2)
    is_abnormal = anomaly_score >= 0.45

    if is_abnormal:
        label = "Abnormal"
        confidence = 0.55 + 0.45 * anomaly_score
    else:
        label = "Normal"
        confidence = 0.55 + 0.45 * (1.0 - anomaly_score)

    # Minimal disease-style class for MVP presentation only.
    if modality == "X-ray":
        if anomaly_score >= 0.70:
            disease_prediction = "Possible Pneumonia"
        elif anomaly_score >= 0.45:
            disease_prediction = "Possible Tuberculosis"
        else:
            disease_prediction = "No major disease detected"
    else:  # MRI
        if anomaly_score >= 0.70:
            disease_prediction = "Possible Brain Tumor"
        elif anomaly_score >= 0.45:
            disease_prediction = "Possible Stroke Lesion"
        else:
            disease_prediction = "No major disease detected"

    confidence = _normalize_score(confidence)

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
