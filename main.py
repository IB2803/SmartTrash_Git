import cv2
from ultralytics import YOLO
import time

# ================================
# LOAD MODEL
# ================================
# Pastikan best2.pt Anda adalah model Nano atau Small agar ringan
model = YOLO("best2.pt")

# ================================
# OPEN WEBCAM
# ================================
cap = cv2.VideoCapture(0)

# Set resolusi kamera (opsional, menurunkan resolusi input juga membantu)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Webcam tidak terdeteksi")
    exit()

print("🎥 Webcam aktif, tekan 'Q' untuk keluar")

# Variabel untuk Frame Skipping
frame_count = 0
skip_frames = 3  # Deteksi hanya dilakukan setiap 3 frame sekali
last_annotated_frame = None  # Menyimpan hasil deteksi terakhir

# ================================
# LOOP LIVE CAMERA
# ================================
while True:
    start_time = time.time()  # Untuk hitung FPS (opsional)

    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # LOGIKA FRAME SKIPPING
    # Kita hanya run model.predict jika frame_count kelipatan skip_frames
    if frame_count % skip_frames == 0:
        results = model.predict(
            source=frame,
            conf=0.4,     # Confidence threshold
            imgsz=640,
            device=0,    # DIPERKECIL: Ubah 640 jadi 320 agar jauh lebih cepat
            verbose=False
        )
        # Update gambar hasil deteksi
        last_annotated_frame = results[0].plot()

    # TAMPILKAN GAMBAR
    # Jika belum ada deteksi (awal loop), tampilkan frame asli
    # Jika sudah ada, tampilkan last_annotated_frame agar kotak tidak kedip-kedip
    if last_annotated_frame is not None:
        cv2.imshow("SmartTrash AI", last_annotated_frame)
    else:
        cv2.imshow("SmartTrash AI", frame)

    # EXIT KEY
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================================
# CLEAN UP
# ================================
cap.release()
cv2.destroyAllWindows()
