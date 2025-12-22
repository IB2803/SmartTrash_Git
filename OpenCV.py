import cv2
from ultralytics import YOLO

# ================================
# LOAD MODEL
# ================================
model = YOLO("best2.pt")

# ================================
# OPEN WEBCAM
# ================================
cap = cv2.VideoCapture(0)  # 0 = webcam default

if not cap.isOpened():
    print("❌ Webcam tidak terdeteksi")
    exit()

print("🎥 Webcam aktif, tekan 'Q' untuk keluar")

# ================================
# LOOP LIVE CAMERA
# ================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Gagal membaca frame")
        break

    # YOLO INFERENCE
    results = model.predict(
        source=frame,
        conf=0.4,
        imgsz=640,
        verbose=False
    )

    # DRAW BOX
    annotated_frame = results[0].plot()

    # SHOW
    cv2.imshow("SmartTrash AI - Live Detection", annotated_frame)

    # EXIT KEY
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================================
# CLEAN UP
# ================================
cap.release()
cv2.destroyAllWindows()
