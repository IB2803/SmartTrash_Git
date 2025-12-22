import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# Konfigurasi Halaman
st.set_page_config(page_title="AI Deteksi Sampah", layout="wide")

st.title("🗑️ AI Klasifikasi Sampah")
st.write("Upload foto sampahmu, dan AI akan menentukan jenisnya (Organic, Recyclable, dll).")

# 1. Load Model (Pastikan file best.pt ada di folder yang sama)
@st.cache_resource
def load_model():
    # Menggunakan model hasil training 30 epoch lu
    model = YOLO("best.pt") 
    return model

model = load_model()

# 2. Sidebar untuk Setting
st.sidebar.header("Pengaturan Model")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.4)

# 3. Fitur Upload Gambar
uploaded_file = st.file_uploader("Pilih Gambar Sampah...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Buka gambar
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Asli")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Hasil Deteksi AI")
        
        # Konversi PIL ke format OpenCV
        img_array = np.array(image)
        
        # Jalankan Prediksi
        results = model.predict(source=img_array, conf=conf_threshold)
        
        # Plot hasil deteksi ke gambar
        res_plotted = results[0].plot()
        
        # Tampilkan hasil
        st.image(res_plotted, caption="Hasil Scan AI", use_container_width=True)
        
        # Tampilkan Detail Statistik
        with st.expander("Lihat Detail Deteksi"):
            for box in results[0].boxes:
                label = model.names[int(box.cls)]
                confidence = float(box.conf)
                st.write(f"- **{label}**: {confidence:.2%}")

# Footer
st.markdown("---")
st.caption("Model trained with YOLOv8 - Dataset Sampah AI")