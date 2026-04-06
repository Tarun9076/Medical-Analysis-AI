from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from src.model import predict_abnormality
from src.utils import count_images_in_folder, load_image_to_grayscale_array


def get_sample_paths(directory: Path, limit: int = 3) -> list[Path]:
    """Return a small list of sample image paths from the given directory."""
    if not directory.exists():
        return []
    return sorted([path for path in directory.glob("*") if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}])[:limit]


def load_sample_image(path: Path) -> Image.Image:
    return Image.open(path)


ROOT_DIR = Path(__file__).parent
TRAIN_NORMAL_DIR = ROOT_DIR / "data" / "train" / "normal"
TRAIN_ABNORMAL_DIR = ROOT_DIR / "data" / "train" / "abnormal"


# Chatbot responses database
CHATBOT_RESPONSES = {
    "what is": {
        "abnormal": "An abnormal scan indicates potential disease or unusual structures detected in the medical image. Always consult a physician for proper diagnosis.",
        "anomaly": "Anomaly score measures the likelihood of disease presence. Higher scores indicate more suspicious findings.",
        "confidence": "Confidence indicates how certain the AI is about its prediction. Higher confidence = more reliable analysis.",
        "this app": "This is MediScan AI - an intelligent medical image analysis system using AI to detect abnormalities in X-rays and MRI scans.",
        "x-ray": "X-rays are electromagnetic radiation used to image the inside of objects. Commonly used for chest, bone, and dental imaging.",
        "mri": "Magnetic Resonance Imaging (MRI) uses strong magnetic fields to create detailed images of soft tissues, organs, and the brain.",
    },
    "how": {
        "use": "1. Select scan type (X-ray or MRI)\n2. Upload a medical image\n3. Click 'Run Analysis'\n4. View results and metrics",
        "works": "The AI analyzes image intensity, edges, and bright regions using a heuristic model to detect potential abnormalities.",
        "accurate": "This is a demonstration model. For real medical use, consult qualified radiologists and medical professionals.",
    },
    "tell me about": {
        "results": "Results show: Label (Normal/Abnormal), Disease Prediction, Confidence score, and Anomaly score.",
        "model": "This uses a simple heuristic-based detector analyzing image features. Not for clinical use - demonstration only.",
        "metrics": "Mean Intensity: average brightness\nStd Intensity: brightness variation\nEdge Energy: structure detection\nBright Ratio: high-value pixel percentage",
    },
    "what does": {
        "normal": "Normal indicates no significant abnormalities detected. However, always follow up with a medical professional.",
        "mean intensity": "Average brightness level of the image (0-1 range).",
        "edge energy": "Detects image edges and structures. Higher values = more complex structures.",
        "bright ratio": "Percentage of very bright pixels in the image.",
    },
    "help": "I can help with: What is (abnormal/anomaly/X-ray/MRI), How to use, Tell me about (results/model/metrics), What does (normal/mean intensity/etc)",
    "hi": "Hello! 👋 Welcome to MediScan AI. Ask me anything about medical imaging, this app, or how to interpret results!",
    "hello": "Hello! 👋 Welcome to MediScan AI. Ask me anything about medical imaging, this app, or how to interpret results!",
    "disclaimer": "⚠️ This system is for DEMONSTRATION only. NOT for clinical diagnosis. Always consult qualified medical professionals.",
}


def get_chatbot_response(user_message: str) -> str:
    """Generate chatbot response based on user message."""
    message_lower = user_message.lower().strip()
    
    # Direct matches
    if message_lower in CHATBOT_RESPONSES:
        return CHATBOT_RESPONSES[message_lower]
    
    # Check for keyword matches
    for keyword, responses in CHATBOT_RESPONSES.items():
        if isinstance(responses, dict):
            for subkey, response in responses.items():
                if keyword in message_lower and subkey in message_lower:
                    return response
        elif keyword in message_lower:
            return responses
    
    # Default response
    return "I didn't understand that question. Try asking about: abnormal results, how to use, X-ray, MRI, confidence, or type 'help' for more options!"


st.set_page_config(
    page_title="Medical Analysis with AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("MediScan AI")
st.sidebar.markdown(
    """
    **How to use**
    1. Select the scan type.
    2. Upload a medical image.
    3. Click **Run Analysis**.
    4. Review the result and detailed metrics.

    **Supported formats:** PNG, JPG, JPEG

    ⚠️ This app is a demonstration only and is not a medical diagnosis tool.
    """,
)
st.sidebar.markdown("---")
st.sidebar.markdown("Need help? Ask using the chatbot area below the result card.")

st.markdown(
    """
    <style>
    * {
        margin: 0;
        padding: 0;
    }
    
    body {
        background: linear-gradient(135deg, #f0f4f8 0%, #ffffff 100%);
    }
    
    .header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #0ea5e9 0%, #0369a1 100%);
        color: white;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(2, 132, 199, 0.2);
    }
    
    .header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .header p {
        font-size: 1.1rem;
        opacity: 0.9;
        font-weight: 300;
    }
    
    .input-card {
        background: white;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border: 1px solid #eef2f6;
        transition: all 0.3s ease;
    }
    
    .input-card:hover {
        box-shadow: 0 8px 24px rgba(14, 165, 233, 0.1);
        border-color: #bae6fd;
    }
    
    .result-card {
        background: white;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        border-left: 5px solid #0ea5e9;
    }
    
    .result-card.abnormal {
        border-left-color: #f97316; /* Softer orange instead of bright red */
    }
    
    .result-card.normal {
        border-left-color: #22c55e;
    }
    
    .metric-box {
        background: linear-gradient(135deg, #0ea5e9 0%, #0369a1 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 12px rgba(14, 165, 233, 0.15);
        margin: 0.5rem 0;
    }
    
    .metric-box.confidence {
        background: linear-gradient(135deg, #38bdf8 0%, #0284c7 100%);
    }
    
    .metric-box.anomaly {
        background: linear-gradient(135deg, #818cf8 0%, #4f46e5 100%);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.75rem 1.5rem;
        border-radius: 25px;
        font-weight: 600;
        font-size: 1.1rem;
        margin: 1rem 0;
    }
    
    .status-badge.normal {
        background: #f0fdf4;
        color: #166534;
        border: 2px solid #86efac;
    }
    
    .status-badge.abnormal {
        background: #fff7ed;
        color: #9a3412;
        border: 2px solid #fdba74;
    }
    
    .dataset-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid #eef2f6;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    }
    
    .dataset-card h3 {
        color: #0369a1;
        font-size: 1rem;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .dataset-count {
        font-size: 2.5rem;
        font-weight: 700;
        color: #0284c7;
    }
    
    .button-primary {
        background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%);
        color: white;
        padding: 0.75rem 2rem;
        border-radius: 8px;
        border: none;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    
    .section-title {
        color: #0369a1;
        font-size: 1.5rem;
        font-weight: 700;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 3px solid #e0f2fe;
        padding-bottom: 0.5rem;
    }
    
    .small-muted {
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 1rem;
    }
    
    .disclaimer {
        background: #f8fafc;
        color: #475569;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #cbd5e1;
        margin-top: 1.5rem;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown(
    """
    <div class="header">
        <h1>🩺 Medical Analysis with AI</h1>
        <p>Intelligent Medical Image Analysis System</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_left, col_right = st.columns([2, 1], gap="large")

with col_left:
    st.markdown('<div class="section-title">📁 Image Acquisition</div>', unsafe_allow_html=True)

    modality = st.selectbox(
        "🔬 Imaging Modality",
        ["X-ray", "MRI"],
        help="Select the type of medical scan"
    )

    uploaded_file = st.file_uploader(
        "📤 Secure Scan Upload",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
        help="Supported formats: PNG, JPG, JPEG, BMP, TIFF"
    )

    active_image = None
    image_name = None

    if uploaded_file is not None:
        active_image = Image.open(uploaded_file)
        image_name = uploaded_file.name
        st.image(
            active_image,
            caption=f"Uploaded image: {image_name}",
            use_container_width=True,
            clamp=True
        )

    if active_image is not None:
        if st.button("🔍 Execute Clinical Analysis", use_container_width=True):
            with st.spinner("⏳ Analyzing image..."):
                gray_array = load_image_to_grayscale_array(active_image, size=256)
                result = predict_abnormality(gray_array, modality=modality)
                st.session_state["last_result"] = result
                st.session_state["last_image_name"] = image_name
                st.success("✓ Analysis complete!")

        if st.button("♻️ Reset Dashboard", use_container_width=True):
            st.session_state.pop("last_result", None)
            st.session_state.pop("last_image_name", None)
            st.experimental_rerun()
    else:
        st.info("👆 Upload a medical image to begin analysis")

with col_right:
    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        image_name = st.session_state.get("last_image_name", "unknown")
        
        # Add class based on result
        is_abnormal = result.label == "Abnormal"
        
        # Status Badge
        badge_class = "abnormal" if is_abnormal else "normal"
        status_text = "⚠️ Findings Detected (Consult Physician)" if is_abnormal else "✅ Normal (No Action Required)"
        st.markdown(
            f'<div class="status-badge {badge_class}">{status_text}</div>',
            unsafe_allow_html=True
        )
        
        st.markdown(f"**Diagnostic Assessment:** {result.disease_prediction}", unsafe_allow_html=True)
        
        # Metrics in gradient boxes
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"""
                <div class="metric-box confidence" title="How certain the AI is about this result based on its training.">
                    <div class="metric-label">Confidence</div>
                    <div class="metric-value">{result.confidence * 100:.0f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        with col2:
            st.markdown(
                f"""
                <div class="metric-box anomaly" title="Measures the likelihood of disease presence. Higher scores indicate more suspicious findings.">
                    <div class="metric-label">Anomaly Score</div>
                    <div class="metric-value">{result.anomaly_score * 100:.0f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        st.markdown("<small style='color: #64748b; display: block; text-align: center; margin-bottom: 1rem;'>Hover over the boxes above to understand what these numbers mean.</small>", unsafe_allow_html=True)
        
        with st.expander("🩺 Advanced Details for Medical Professionals", expanded=False):
            st.markdown("<p style='color: #64748b; font-size: 0.85rem; margin-bottom: 1rem;'>These raw metrics are intended for your physician to review alongside your clinical history.</p>", unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Mean Intensity", f"{result.details['mean_intensity']:.3f}")
                st.metric("Edge Energy", f"{result.details['edge_energy']:.3f}")
            with col_b:
                st.metric("Std Intensity", f"{result.details['std_intensity']:.3f}")
                st.metric("Bright Ratio", f"{result.details['bright_ratio']:.3f}")
    else:
        st.markdown(
            """
            <div style="border: 1px solid #eef2f6; border-radius: 15px; padding: 2rem; text-align: center; color: #64748b; background: white;">
                <p style="margin-bottom: 0;">
                    No clinical data loaded.<br>
                    Please upload a scan and execute the analysis to view results.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    st.markdown(
        '<p class="small-muted">⚕️ Heuristic model for demonstration only</p>',
        unsafe_allow_html=True,
    )

# Chatbot Section
st.markdown("---")
st.markdown('<div class="section-title">💬 Ask our AI Assistant</div>', unsafe_allow_html=True)
st.markdown("<p style='color: #64748b;'>Have questions about your results or medical imaging? Ask our virtual assistant below!</p>", unsafe_allow_html=True)

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = [
        {"role": "assistant", "content": "Hello! I'm here to help explain your results. You can ask me what 'anomaly score' means, or what an X-ray is."}
    ]

# Display chat messages
for msg in st.session_state["chat_messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if prompt := st.chat_input("Type your question here... e.g. 'What is a normal result?'"):
    st.session_state["chat_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
        
    # Generate response from backend
    with st.spinner("Thinking..."):
        response = get_chatbot_response(prompt)
        
    st.session_state["chat_messages"].append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.write(response)

st.markdown(
    """
    <div class="disclaimer">
        <strong>⚕️ Important Disclaimer:</strong> This system is a demonstration model and should NOT be used for clinical diagnosis. Always consult qualified medical professionals for medical decisions.
    </div>
    """,
    unsafe_allow_html=True
)
