import streamlit as st
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import pandas as pd
import sys
import os
from datetime import datetime

# ==========================================================
# Project Path
# ==========================================================

sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

# ==========================================================
# Imports
# ==========================================================

from models.model import get_model

from xia.gradcam import generate_gradcam

from reports.report_generator import generate_medical_report

from database.database import (
    create_database,
    insert_prediction,
    get_history
)

# ==========================================================
# Database
# ==========================================================

create_database()

# ==========================================================
# Device
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Advanced AI Medical Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# Custom CSS
# ==========================================================

st.markdown(
    """
<style>

.main{
background:#F5F9FC;
}

.block-container{
padding-top:1rem;
padding-bottom:1rem;
}

.title{
font-size:40px;
font-weight:700;
color:#0B5ED7;
}

.subtitle{
font-size:18px;
color:#555;
}

.card{
background:white;
padding:18px;
border-radius:12px;
box-shadow:0px 3px 10px rgba(0,0,0,0.08);
margin-bottom:15px;
}

.metric{
text-align:center;
padding:15px;
background:white;
border-radius:12px;
box-shadow:0px 2px 8px rgba(0,0,0,0.08);
}

.footer{
text-align:center;
padding:20px;
color:gray;
font-size:14px;
}

</style>
""",
    unsafe_allow_html=True
)

# ==========================================================
# Sidebar
# ==========================================================

with st.sidebar:

    st.image(
        "https://img.icons8.com/color/480/stethoscope.png",
        width=100
    )

    st.title("AI Medical Dashboard")

    st.markdown("---")

    st.write("### Features")

    st.write("✔ AI Disease Prediction")
    st.write("✔ Grad-CAM Explainability")
    st.write("✔ Medical Report")
    st.write("✔ Prediction History")
    st.write("✔ Report Download")

    st.markdown("---")

    st.success(
        "Model Ready"
    )

# ==========================================================
# Header
# ==========================================================

st.markdown(
"""
<div class='title'>
🩺 Advanced AI Medical Intelligence Platform
</div>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<div class='subtitle'>
Deep Learning Based Chest X-ray Disease Detection with Explainable AI
</div>
""",
unsafe_allow_html=True
)

st.markdown("---")

# ==========================================================
# Load Model
# ==========================================================

model = get_model()

model.load_state_dict(
    torch.load(
        "models/model.pth",
        map_location=device
    )
)

model.to(device)

model.eval()

classes = [
    "NORMAL",
    "PNEUMONIA"
]

transform = transforms.Compose(
[
    transforms.Resize((224,224)),
    transforms.ToTensor()
]
)

# ==========================================================
# Dashboard Metrics
# ==========================================================

col1,col2,col3,col4 = st.columns(4)

with col1:
    st.markdown(
        """
<div class='metric'>
<h3>🤖 AI Model</h3>
<h2>Ready</h2>
</div>
""",
unsafe_allow_html=True
)

with col2:
    st.markdown(
        """
<div class='metric'>
<h3>📷 Image Size</h3>
<h2>224 × 224</h2>
</div>
""",
unsafe_allow_html=True
)

with col3:
    st.markdown(
        """
<div class='metric'>
<h3>🩺 Diseases</h3>
<h2>2</h2>
</div>
""",
unsafe_allow_html=True
)

with col4:
    st.markdown(
        """
<div class='metric'>
<h3>⚡ Device</h3>
<h2>GPU</h2>
</div>
""" if torch.cuda.is_available() else
"""
<div class='metric'>
<h3>⚡ Device</h3>
<h2>CPU</h2>
</div>
""",
unsafe_allow_html=True
)

st.markdown("---")
# ==========================================================
# Upload Section
# ==========================================================

st.markdown(
    """
<div class="card">
    <h3>📤 Upload Chest X-ray Image</h3>
    <p>Upload a chest X-ray (JPG, JPEG, PNG) for AI-powered diagnosis.</p>
</div>
""",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================================
# Prediction
# ==========================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_resized = image.resize((224, 224))

    image_np = np.array(image_resized).astype(np.float32) / 255.0

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probabilities, 1)

    prediction_name = classes[prediction.item()]

    confidence_score = confidence.item() * 100

    # ======================================================
    # Save Prediction
    # ======================================================

    current_date = datetime.now().strftime("%d-%m-%Y")

    current_time = datetime.now().strftime("%H:%M:%S")

    insert_prediction(
        uploaded_file.name,
        prediction_name,
        confidence_score,
        current_date,
        current_time
    )

    # ======================================================
    # Side-by-Side Layout
    # ======================================================

    left_col, right_col = st.columns(2)

    # ======================================================
    # Left Column
    # ======================================================

    with left_col:

        st.markdown(
            """
<div class="card">
<h3>🖼 Uploaded Chest X-ray</h3>
</div>
""",
            unsafe_allow_html=True
        )

        st.image(
            image,
            use_container_width=True
        )

    # ======================================================
    # Right Column
    # ======================================================

    with right_col:

        st.markdown(
            """
<div class="card">
<h3>🤖 AI Prediction</h3>
</div>
""",
            unsafe_allow_html=True
        )

        if prediction_name == "NORMAL":

            st.success("✅ NORMAL")

        else:

            st.error("🫁 PNEUMONIA DETECTED")

        st.metric(
            "Confidence Score",
            f"{confidence_score:.2f}%"
        )

        st.progress(
            min(int(confidence_score), 100)
        )

        st.markdown("### Prediction Probabilities")

        prob1 = probabilities[0][0].item() * 100
        prob2 = probabilities[0][1].item() * 100

        st.write(f"**NORMAL :** {prob1:.2f}%")
        st.write(f"**PNEUMONIA :** {prob2:.2f}%")

        st.info(
            "Prediction generated using the trained Deep Learning CNN model."
        )

    # ======================================================
    # Grad-CAM
    # ======================================================

    st.markdown("---")

    st.markdown(
        """
<div class="card">
<h3>🔥 Explainable AI (Grad-CAM)</h3>
</div>
""",
        unsafe_allow_html=True
    )

    try:

        heatmap = generate_gradcam(
            model,
            input_tensor,
            image_np
        )

        st.image(
            heatmap,
            caption="Grad-CAM Heatmap",
            use_container_width=True
        )

    except Exception as e:

        st.warning(
            f"Grad-CAM could not be generated.\n\n{e}"
        )

    # ======================================================
    # PART 3 STARTS BELOW THIS LINE
    # ======================================================
    # ==========================================================
# Medical Report
# ==========================================================

    report = generate_medical_report(
        prediction_name,
        confidence_score
    )

    st.markdown("---")

    st.markdown(
        """
<div class="card">
<h2>📄 AI Medical Report</h2>
</div>
""",
        unsafe_allow_html=True
    )

    # ======================================================
    # Diagnosis Summary Cards
    # ======================================================

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Diagnosis",
            prediction_name
        )

    with c2:
        st.metric(
            "Confidence",
            f"{confidence_score:.2f}%"
        )

    with c3:
        st.metric(
            "Analysis Status",
            "Completed"
        )

    st.markdown("")

    # ======================================================
    # Medical Report Display
    # ======================================================

    st.markdown("### 📝 Generated Medical Report")

    st.text_area(
        "",
        value=report,
        height=280,
        disabled=True
    )

    # ======================================================
    # Download Report
    # ======================================================

    col1, col2 = st.columns([1, 5])

    with col1:

        st.download_button(
            label="📥 Download",
            data=report,
            file_name=f"Medical_Report_{uploaded_file.name}.txt",
            mime="text/plain"
        )

    with col2:

        st.success(
            "Medical report generated successfully."
        )

    # ======================================================
    # Analysis Summary
    # ======================================================

    st.markdown("---")

    st.subheader("📊 Analysis Summary")

    if prediction_name == "NORMAL":

        st.success(
            """
The uploaded Chest X-ray appears **NORMAL** according to the AI model.

No signs of pneumonia were detected in this analysis.

Please consult a qualified medical professional for final confirmation.
"""
        )

    else:

        st.error(
            """
The AI model detected features consistent with **PNEUMONIA**.

This prediction should be considered an AI-assisted assessment only.

Please consult a qualified radiologist or physician immediately for clinical diagnosis.
"""
        )

    st.info(
        """
⚠ Disclaimer

This application is intended for educational and research purposes only.

It is not a substitute for professional medical advice, diagnosis, or treatment.
"""
    )

# ==========================================================
# PART 4 STARTS BELOW
# ==========================================================
# ==========================================================
# Prediction History
# ==========================================================

st.markdown("---")

st.header("📜 Prediction History")

history = get_history()

if history:

    df = pd.DataFrame(
        history,
        columns=[
            "ID",
            "Image Name",
            "Prediction",
            "Confidence (%)",
            "Date",
            "Time"
        ]
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # ======================================================
    # Dashboard Statistics
    # ======================================================

    st.markdown("## 📊 Dashboard Statistics")

    total_predictions = len(df)

    normal_cases = len(
        df[df["Prediction"] == "NORMAL"]
    )

    pneumonia_cases = len(
        df[df["Prediction"] == "PNEUMONIA"]
    )

    avg_confidence = df["Confidence (%)"].mean()

    s1, s2, s3, s4 = st.columns(4)

    with s1:
        st.metric(
            "Total Predictions",
            total_predictions
        )

    with s2:
        st.metric(
            "Normal Cases",
            normal_cases
        )

    with s3:
        st.metric(
            "Pneumonia Cases",
            pneumonia_cases
        )

    with s4:
        st.metric(
            "Average Confidence",
            f"{avg_confidence:.2f}%"
        )

else:

    st.info(
        "No prediction history available."
    )

# ==========================================================
# About the AI Model
# ==========================================================

st.markdown("---")

st.header("🤖 About the AI Model")

col1, col2 = st.columns(2)

with col1:

    st.markdown(
        """
### Deep Learning Model

- CNN-based Chest X-ray Classifier
- Binary Classification
- Explainable AI using Grad-CAM
- Built with PyTorch
- Optimized for Chest X-ray Analysis
"""
    )

with col2:

    st.markdown(
        """
### Platform Features

✅ AI Disease Prediction

✅ Medical Report Generation

✅ Explainable AI Visualization

✅ SQLite Prediction Database

✅ Report Download

✅ Prediction History Dashboard
"""
    )

# ==========================================================
# Workflow
# ==========================================================

st.markdown("---")

st.header("⚙ AI Workflow")

st.info(
    """
1️⃣ Upload Chest X-ray Image

⬇

2️⃣ Image Preprocessing

⬇

3️⃣ Deep Learning Prediction

⬇

4️⃣ Grad-CAM Explainability

⬇

5️⃣ AI Medical Report Generation

⬇

6️⃣ Store Prediction in Database
"""
)

# ==========================================================
# Footer
# ==========================================================

st.markdown("---")

st.markdown(
    """
<div class="footer">

<h3>🩺 Advanced AI Medical Intelligence Platform</h3>

Built using

<b>Streamlit • PyTorch • CNN • Explainable AI (Grad-CAM) • SQLite</b>

<br><br>

© 2026 All Rights Reserved

</div>
""",
    unsafe_allow_html=True
)