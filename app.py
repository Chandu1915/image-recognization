
import streamlit as st
from PIL import Image
from transformers import pipeline
import torch

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="VisionAI | Image Recognition",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- MODELS ----------------
MODELS = {
    "ViT Base (Google)": "google/vit-base-patch16-224",
    "ResNet-50 (Microsoft)": "microsoft/resnet-50",
}

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

* {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0f172a, #1e1b4b, #312e81);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* HERO */
.hero {
    text-align: center;
    padding: 40px 20px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 25px;
    margin-bottom: 30px;
    backdrop-filter: blur(15px);
}

.hero-icon {
    font-size: 60px;
}

.hero h1 {
    font-size: 43px;
    font-weight: 800;
    color: white;
    margin: 5px 0;
}

.hero h1 span {
    color: #a78bfa;
}

.hero p {
    color: #cbd5e1;
    font-size: 15px;
}

.feature-row {
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 20px;
}

.feature {
    background: rgba(167,139,250,0.15);
    color: #ddd6fe;
    padding: 8px 16px;
    border-radius: 25px;
    border: 1px solid rgba(167,139,250,0.25);
    font-size: 12px;
}

/* SECTION TITLES */
.section-title {
    color: #ddd6fe;
    font-size: 23px;
    font-weight: 700;
    margin: 20px 0;
}

/* CARDS */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 18px;
    padding: 18px;
}

/* TEXT */
label, .stMarkdown p {
    color: #e2e8f0 !important;
}

h1, h2, h3 {
    color: white !important;
}

/* SELECT BOX */
.stSelectbox div[data-baseweb="select"] > div {
    background: #111827;
    color: white;
    border: 1px solid #6366f1;
    border-radius: 10px;
}

/* SLIDER */
.stSlider [data-baseweb="slider"] {
    color: #a78bfa;
}

/* BUTTON */
.stButton button {
    width: 100%;
    height: 48px;
    background: linear-gradient(90deg, #7c3aed, #4f46e5);
    color: white;
    border: none;
    border-radius: 12px;
    font-size: 16px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton button:hover {
    background: linear-gradient(90deg, #6d28d9, #4338ca);
    color: white;
    transform: translateY(-2px);
    border: none;
}

/* IMAGE */
div[data-testid="stImage"] img {
    border-radius: 15px;
}

/* PROGRESS BAR */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #8b5cf6, #6366f1);
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #111827;
}

[data-testid="stSidebar"] * {
    color: white;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: rgba(255,255,255,0.06);
    padding: 10px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    color: #ddd6fe;
    border-radius: 8px;
}

.stTabs [aria-selected="true"] {
    background: #6d28d9;
    color: white;
}

/* RESULTS */
.result-card {
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(167,139,250,0.3);
    border-radius: 16px;
    padding: 20px;
    margin: 12px 0;
}

.result-label {
    font-size: 13px;
    color: #c4b5fd;
}

.result-value {
    font-size: 27px;
    font-weight: 700;
    color: white;
}

.confidence {
    font-size: 16px;
    color: #a5f3fc;
    font-weight: 600;
}

/* FOOTER */
.footer {
    text-align: center;
    padding: 30px 0 5px;
    color: #94a3b8;
    font-size: 12px;
}

hr {
    border-color: rgba(255,255,255,0.15);
}

.stAlert {
    border-radius: 12px;
}

@media(max-width: 600px) {
    .hero h1 {
        font-size: 32px;
    }

    .hero-icon {
        font-size: 45px;
    }

    .block-container {
        padding: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource(show_spinner="Loading AI model... First run downloads the model.")
def load_classifier(model_id):
    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "image-classification",
        model=model_id,
        device=device
    )


# ---------------- SESSION STATE ----------------
if "results" not in st.session_state:
    st.session_state.results = None

if "image" not in st.session_state:
    st.session_state.image = None

if "last_model" not in st.session_state:
    st.session_state.last_model = None


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    model_name = st.selectbox(
        "🧠 Select AI Model",
        list(MODELS.keys())
    )

    top_k = st.slider(
        "📊 Number of predictions",
        min_value=1,
        max_value=10,
        value=5
    )

    st.markdown("---")

    st.markdown("### 🤖 About Models")

    st.info("""
    **Vision Transformer (ViT)**

    Google's pretrained transformer model.

    **ResNet-50**

    Microsoft's pretrained convolutional neural network.
    """)

    st.markdown("---")

    st.caption("Powered by Hugging Face Transformers")
    st.caption("ImageNet: 1,000 object categories")


# ---------------- HERO SECTION ----------------
st.markdown("""
<div class="hero">
    <div class="hero-icon">🖼️</div>
    <h1>Vision<span>AI</span></h1>
    <p>Discover what's inside your images using Artificial Intelligence.</p>

    <div class="feature-row">
        <span class="feature">🧠 AI Powered</span>
        <span class="feature">📸 Camera Support</span>
        <span class="feature">🎯 1000 Categories</span>
        <span class="feature">🔒 Local Inference</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- IMAGE INPUT ----------------
st.markdown(
    '<div class="section-title">📤 Upload or Capture an Image</div>',
    unsafe_allow_html=True
)

tab_upload, tab_camera = st.tabs([
    "📁 Upload Image",
    "📷 Take a Photo"
])

image = None

with tab_upload:

    with st.container(border=True):

        uploaded_file = st.file_uploader(
            "Choose an image from your device",
            type=["jpg", "jpeg", "png", "webp", "bmp"]
        )

        if uploaded_file:
            try:
                image = Image.open(uploaded_file).convert("RGB")
            except Exception:
                st.error("Unable to read this image. Please upload another file.")

with tab_camera:

    with st.container(border=True):

        camera_photo = st.camera_input("Take a picture")

        if camera_photo:
            try:
                image = Image.open(camera_photo).convert("RGB")
            except Exception:
                st.error("Unable to read the captured image.")


# ---------------- IMAGE PREVIEW ----------------
if image is not None:

    st.session_state.image = image

    st.markdown(
        '<div class="section-title">👀 Image Preview</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.image(
                image,
                caption="Your selected image",
                use_container_width=True
            )

        with col2:
            st.markdown("### 📋 Image Information")

            st.write(f"**Width:** {image.width} px")
            st.write(f"**Height:** {image.height} px")
            st.write(f"**Format:** RGB")
            st.write(f"**Selected Model:** {model_name}")

            st.markdown("<br>", unsafe_allow_html=True)

            recognize = st.button(
                "🔍 Recognize Image",
                type="primary"
            )

            if recognize:

                try:
                    with st.spinner("🧠 AI is analyzing your image..."):

                        classifier = load_classifier(
                            MODELS[model_name]
                        )

                        results = classifier(
                            image,
                            top_k=top_k
                        )

                        st.session_state.results = results
                        st.session_state.last_model = model_name

                except Exception as e:
                    st.session_state.results = None
                    st.error(
                        f"Recognition failed: {e}. "
                        "Check your internet connection or model availability."
                    )


# ---------------- RESULTS ----------------
if (
    st.session_state.results is not None
    and st.session_state.last_model == model_name
):

    results = st.session_state.results

    st.markdown(
        '<div class="section-title">🎯 Recognition Results</div>',
        unsafe_allow_html=True
    )

    best = results[0]

    with st.container(border=True):

        st.markdown("### 🏆 Top Prediction")

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">MOST LIKELY OBJECT</div>
                <div class="result-value">{best['label']}</div>
                <div class="confidence">
                    Confidence: {best['score'] * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(float(best["score"]))

    st.markdown("### 📊 Other Predictions")

    for index, result in enumerate(results):

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:
                st.markdown(
                    f"**{index + 1}. {result['label']}**"
                )

            with col2:
                st.markdown(
                    f"**{result['score'] * 100:.2f}%**"
                )

            st.progress(float(result["score"]))

    st.caption(
        "Confidence scores represent model predictions, "
        "not guaranteed probabilities of correctness."
    )


elif image is None:

    st.info(
        "👆 Upload an image or use your camera to start image recognition."
    )


# ---------------- FOOTER ----------------
st.markdown("""
<hr>
<div class="footer">
    <p>🖼️ VisionAI – Image Recognition System</p>
    <p>Built with ❤️ using Python, Streamlit, PyTorch & Hugging Face</p>
    <p>© 2026 VisionAI | All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
