# Medical Image Analysis MVP (Beginner Friendly)

This is a **minimal demo project** for detecting suspicious abnormalities in medical scan images (X-ray and MRI style input).

## Important Note

- This project is for **academic/demo use only**.
- It uses a simple heuristic model, not a clinical AI model.
- Do not use it for real diagnosis.

## Project Structure

```text
MedicalIMagingAI/
├── app.py                          # Streamlit UI app
├── requirements.txt                # Python dependencies
├── README.md
├── .gitignore
├── src/
│   ├── model.py                    # Minimal detection logic
│   └── utils.py                    # Image loading helpers
└── data/
    ├── train/
    │   ├── normal/                 # Put normal images here (10-15)
    │   └── abnormal/               # Put abnormal images here (10-15)
    └── test/                       # Optional test images
```

## Setup

1. Create and activate virtual environment:
   - Windows PowerShell:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Add your images:
   - Put your dataset images in:
     - `data/train/normal`
     - `data/train/abnormal`
   - Recommended: total 20-30 images for your MVP demo.
4. Run app:
   ```powershell
   streamlit run app.py
   ```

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
