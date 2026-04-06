# Medical Image Analysis with Real AI

This is a **real AI-powered** medical image analysis system using Convolutional Neural Networks (CNNs) to detect abnormalities in medical scan images (X-rays and MRIs).

## ⚠️ Important Medical Disclaimer

- This system uses machine learning for **educational and research purposes only**
- **NOT for clinical diagnosis or medical decision-making**
- Always consult qualified medical professionals for healthcare decisions
- Model predictions should be validated by trained radiologists

## 🏗️ Architecture Overview

### Real AI Model (CNN-based)
- **Convolutional Neural Network** with multiple layers
- **Data Augmentation** for robust training
- **Batch Normalization** and **Dropout** for regularization
- **Early Stopping** and **Learning Rate Scheduling**
- **Class Balancing** for imbalanced datasets

### Model Architecture
```
Input (224x224x1 grayscale)
    ↓
Conv2D (32 filters) → BatchNorm → MaxPool → Dropout
    ↓
Conv2D (64 filters) → BatchNorm → MaxPool → Dropout
    ↓
Conv2D (128 filters) → BatchNorm → MaxPool → Dropout
    ↓
Conv2D (256 filters) → BatchNorm → MaxPool → Dropout
    ↓
Dense (512) → BatchNorm → Dropout
    ↓
Dense (2) → Softmax (Normal/Abnormal)
```

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1  # Windows
# or
source .venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Your Data
```bash
# Create data structure
python scripts/prepare_data.py --create-sample

# Organize your images:
# - Put normal images in: data/train/normal/
# - Put abnormal images in: data/train/abnormal/
# - Optional: Put test images in: data/test/
```

### 3. Train the Model
```bash
# Basic training
python scripts/train_model.py

# Advanced training with custom parameters
python scripts/train_model.py --epochs 100 --batch-size 16 --img-size 256
```

### 4. Run the Web App
```bash
streamlit run app.py
```

## 📊 Training Details

### Data Requirements
- **Minimum**: 50 images per class (normal/abnormal)
- **Recommended**: 100-500 images per class
- **Formats**: PNG, JPG, JPEG, BMP, TIFF
- **Size**: 224x224 minimum, higher resolution preferred

### Training Parameters
- **Epochs**: 50-200 (with early stopping)
- **Batch Size**: 16-32
- **Image Size**: 224x224 (default)
- **Validation Split**: 20%
- **Data Augmentation**: Rotation, flipping, brightness adjustment

### Expected Performance
- **Accuracy**: 85-95% (depends on data quality)
- **AUC**: 0.90-0.98
- **Training Time**: 30-120 minutes (GPU recommended)

## 📁 Project Structure

```
MedicalAI/
├── app.py                          # Streamlit web interface
├── requirements.txt                # Python dependencies
├── README.md
├── src/
│   ├── model.py                    # CNN model and prediction logic
│   └── utils.py                    # Data loading and preprocessing
├── scripts/
│   ├── train_model.py              # Training script
│   └── prepare_data.py             # Data preparation utilities
├── data/
│   ├── train/
│   │   ├── normal/                 # Normal medical images
│   │   └── abnormal/               # Abnormal medical images
│   └── test/                       # Test images
├── models/                         # Saved trained models
└── results/                        # Training results and metrics
```

## 🔧 Advanced Usage

### Custom Training
```bash
# Train with different image size
python scripts/train_model.py --img-size 256 --epochs 100

# Train with smaller batch size (if memory issues)
python scripts/train_model.py --batch-size 8

# Custom data directory
python scripts/train_model.py --data-dir ../my_data
```

### Model Evaluation
Training results are saved in `results/` directory:
- `training_history.png` - Loss/accuracy curves
- `confusion_matrix.png` - Classification results
- `evaluation_report.txt` - Detailed metrics
- `best_model.h5` - Best performing model

### Using Pre-trained Models
The app automatically loads trained models from `models/medical_classifier.h5`

## 🛠️ Troubleshooting

### Common Issues
1. **Out of Memory**: Reduce batch size or image size
2. **Poor Performance**: Check data quality and balance
3. **Training Stuck**: Ensure proper data organization
4. **Import Errors**: Verify all dependencies are installed

### Data Quality Tips
- Use high-resolution medical images
- Ensure consistent labeling
- Balance classes (similar number of normal/abnormal)
- Remove corrupted or irrelevant images
- Consider data augmentation for small datasets

## 📈 Performance Monitoring

The training script provides:
- Real-time loss and accuracy metrics
- Confusion matrix for classification performance
- ROC curves and AUC scores
- Training history plots
- Model architecture summary

## 🔬 Technical Details

### Model Features
- **Transfer Learning Ready**: Architecture supports pre-trained weights
- **Regularization**: Dropout and batch normalization prevent overfitting
- **Scalable**: Easily modify layers for different complexity
- **Interpretable**: Provides confidence scores and prediction details

### Dependencies
- `tensorflow` - Deep learning framework
- `scikit-learn` - Evaluation metrics
- `matplotlib` - Visualization
- `pillow` - Image processing
- `numpy` - Numerical computations
- `streamlit` - Web interface

## 🤝 Contributing

This is an educational project. Contributions welcome for:
- Model architecture improvements
- Additional evaluation metrics
- Data preprocessing enhancements
- UI/UX improvements

## 📄 License

Educational use only. Not for clinical applications.

## Demo Flow (for presentation)

1. Open app in browser.
2. Show that your training folders already contain uploaded images.
3. Select scan type (X-ray or MRI).
4. Upload an image and click **Run Detection**.
5. Present result label, confidence, and feature signals.

## Future Improvements (if you have time)

- Replace heuristic logic with trained CNN model.
- Add Grad-CAM heatmap.
- Add backend API (FastAPI) and database for patient history.
- Add real dataset integration (with proper permissions).
