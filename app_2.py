import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
from streamlit_webrtc import webrtc_streamer
import av
import cv2

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="SmartTrash AI",
    page_icon="♻️",
    layout="wide"
)

# =====================================================
# CSS STYLING
# =====================================================
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

/* Header */
.header-title {
    text-align: center;
    font-size: 44px;
    font-weight: 700;
    color: #2E7D32;
}
.header-subtitle {
    text-align: center;
    font-size: 18px;
    color: #555;
    margin-bottom: 30px;
}

/* Card */
.card {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.08);
    margin-bottom: 25px;
}

/* Badge */
.badge {
    display: inline-block;
    padding: 8px 16px;
    border-radius: 20px;
    font-size: 14px;
    font-weight: 600;
    color: white;
}

.recycle { background-color: #2E7D32; }
.organic { background-color: #EF6C00; }
.b3 { background-color: #C62828; }
.general { background-color: #455A64; }

/* Footer */
.footer {
    text-align: center;
    color: #888;
    font-size: 13px;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown("""
<div>
    <div class="header-title">♻️ SmartTrash AI</div>
    <div class="header-subtitle">
        Deteksi Jenis Sampah Otomatis Berbasis YOLO & Computer Vision
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# LOAD MODEL
# =====================================================
@st.cache_resource
def load_model():
    return YOLO("best2.pt")

model = load_model()

class VideoProcessor:
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        results = model.predict(
            source=img,
            conf=0.4,
            imgsz=640
        )

        annotated = results[0].plot()
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

# =====================================================
# MAIN LAYOUT
# =====================================================
left_col, right_col = st.columns([1, 2], gap="large")

# =====================================================
# LEFT PANEL - INPUT
# =====================================================
with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("⚙️ Input Kontrol")

    option = st.radio(
        "Mode Input",
        (
            "📸 Kamera (Foto)",
            "📂 Upload Gambar",
            "🎥 Live Kamera"
        ),
       
    )

    img_file = None

    if option == "📸 Kamera (Foto)":
        img_file = st.camera_input("Ambil gambar sampah")

    elif option == "📂 Upload Gambar":
        img_file = st.file_uploader(
            "Upload gambar sampah",
            type=["jpg", "jpeg", "png"]
        )

    elif option == "🎥 Live Kamera":
        st.info("Mode live menggunakan realtime webcam (WebRTC)")

    st.info("Pastikan pencahayaan cukup dan objek terlihat jelas")
    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# RIGHT PANEL - AI RESULT
# =====================================================

with right_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧠 Hasil Deteksi AI")

    # ===== LIVE CAMERA =====
    if option == "🎥 Live Kamera":
        webrtc_streamer(
            key="smarttrash-live",
            video_processor_factory=VideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True
        )

    # ===== IMAGE MODE =====
    if img_file:
        image = Image.open(img_file).convert("RGB")
        img_array = np.array(image)

        with st.spinner("🔍 Menganalisis gambar..."):
            results = model.predict(
                source=img_array,
                conf=0.4,
                imgsz=640
            )

        res_plotted = results[0].plot()
        st.image(res_plotted, use_container_width=True)
    else:
        st.warning("Silakan pilih input terlebih dahulu")

    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# DETECTION DETAILS
# =====================================================
if img_file and option != "🎥 Live Kamera":
    
    st.subheader("📊 Detail Deteksi")

    if len(results[0].boxes) == 0:
        st.error("❌ Tidak ada sampah terdeteksi")
    else:
        for box in results[0].boxes:
            label = model.names[int(box.cls)].lower()
            conf = float(box.conf)

            color_class = (
                label if label in ["recycle", "organic", "b3"]
                else "general"
            )

            st.markdown(
                f"""
                <div class="card">
                    <span class="badge {color_class}">
                        {label.upper()}
                    </span>
                    <p style="margin-top:10px;">
                        Confidence: <b>{conf:.2%}</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

# =====================================================
# FOOTER
# =====================================================
st.markdown("""
<div class="footer">
    © 2025 SmartTrash AI • Technopreneurship Project
</div>
""", unsafe_allow_html=True)
