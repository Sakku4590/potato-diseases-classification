import streamlit as st
import pickle
import numpy as np
from PIL import Image
import time

# ------------------------------------------------------------
# Load Model
# ------------------------------------------------------------
MODEL_PATH = "potato_clasification.pkl"  # change if needed

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# ------------------------------------------------------------
# Prediction Function
# ------------------------------------------------------------
def predict(image: Image.Image):
    img = image.resize((256, 256))
    arr = np.array(img) / 255.0
    arr = arr.reshape(1, 256, 256, 3)

    preds = model.predict(arr)[0]
    idx = np.argmax(preds)
    confidence = float(preds[idx]) * 100
    return CLASS_NAMES[idx], confidence


# ------------------------------------------------------------
# Streamlit Config
# ------------------------------------------------------------
st.set_page_config(
    page_title="Potato Disease Classification",
    layout="wide",
    page_icon="🥔"
)

# ------------------------------------------------------------
# Custom CSS (Animations + Glass UI)
# ------------------------------------------------------------
st.markdown("""
<style>

body {
    background-color: #f5f5f7;
    font-family: 'Inter', sans-serif;
}

/* HEADER */
.hero {
    background: linear-gradient(90deg, #005bea, #00c6fb);
    padding: 30px;
    color: white;
    font-size: 34px;
    font-weight: 700;
    border-radius: 0;
    text-align: left;
    letter-spacing: 1px;
}

/* CENTERED CARD */
.card {
    backdrop-filter: blur(18px);
    background: rgba(255, 255, 255, 0.65);
    border-radius: 20px;
    padding: 25px;
    width: 480px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
    animation: fadeIn 0.6s ease-in-out;
}

/* ANIMATION */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(15px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* RESULT TEXT */
.label-text {
    font-size: 26px;
    font-weight: 700;
    color: #005bea;
    padding-top: 5px;
}
.conf-text {
    font-size: 22px;
    font-weight: 600;
    color: #007600;
}

/* FOOTER */
.footer {
    margin-top: 40px;
    text-align: center;
    color: #666;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown('<div class="hero">🥔 Potato Disease Classification</div>', unsafe_allow_html=True)
st.write("")
st.write("")

# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.write("""
    This AI model identifies common potato leaf diseases:
    - **Early Blight**  
    - **Late Blight**  
    - **Healthy Leaf**

    Upload an image and let the model classify it.
    """)

    st.subheader("📘 Model Details")
    st.write("• Input: 256×256 image\n• Output: 3 classes\n• Scaling: 0–1")

    st.markdown("---")
    st.markdown("Built with ❤️ using Streamlit + Machine Learning")


# ------------------------------------------------------------
# Main Card (Centered)
# ------------------------------------------------------------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    uploaded = st.file_uploader("📤 Upload Potato Leaf Image", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Loader animation
        with st.spinner("🔍 Analyzing image..."):
            time.sleep(1.2)
            label, conf = predict(image)

        # Store history
        if "history" not in st.session_state:
            st.session_state["history"] = []

        st.session_state["history"].append((label, conf))

        st.markdown("---")
        st.markdown(f"<div class='label-text'>Prediction: {label}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='conf-text'>Confidence: {conf:.2f}%</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# ------------------------------------------------------------
# Prediction History
# ------------------------------------------------------------
if "history" in st.session_state and len(st.session_state["history"]) > 0:
    st.subheader("📊 Prediction History")
    for i, (lab, cf) in enumerate(reversed(st.session_state["history"])):
        st.write(f"**{i+1}. {lab}** — {cf:.2f}%")

# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.markdown('<div class="footer">© 2025 Potato Disease Classifier • Designed by You 🌱</div>', unsafe_allow_html=True)
