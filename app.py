from flask import Flask, render_template, Response, jsonify, request
import cv2
from ultralytics import YOLO
import threading
import time
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ================================
# 1. CLASS WEBCAM STREAM (DARI OPENCV.PY)
# ================================
class WebcamStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        # Setting resolusi moderate biar ringan
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, args=()).start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

# ================================
# 2. INIT GLOBAL VARIABLES
# ================================
# Load Model sekali saja di awal
print("⏳ Loading YOLO Model...")
model = YOLO("best2.pt") 

# Jalankan Kamera Global (Biar gak crash pas refresh page)
# Kita start stream-nya di sini
webcam_stream = WebcamStream(src=0).start()

# Variable Statistik Global
stats = {
    "total_scanned": 0,
    "recyclable": 0,
    "hazardous": 0,
    "organic": 0,
    "general": 0,
    "sum_confidence": 0.0,
    "confidence_count": 0
}
stats_lock = threading.Lock() # Kunci agar data aman saat diakses barengan

# Config Upload
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ================================
# 3. GENERATOR FRAME (LOGIKA OPENCV.PY)
# ================================
def generate_frames():
    global stats
    
    # Warna bounding box
    colors = {
        'recyclable': (89, 199, 52),
        'hazardous': (48, 59, 255),
        'organic': (0, 149, 255),
        'general': (255, 122, 0),
        'paper': (255, 255, 255),
        'cardboard': (0, 165, 255)
    }

    # -- VARIABEL OPTIMASI --
    frame_count = 0
    skip_frame = 4        # AI cuma jalan tiap 3 frame sekali (biar enteng)
    last_results = None   # Menyimpan hasil deteksi terakhir
    
    while True:
        # 1. Ambil frame dari Thread Kamera (INSTAN, Gak nunggu)
        frame = webcam_stream.read()
        
        if frame is None:
            continue # Skip kalau kamera belum siap

        # 2. Logic Frame Skipping (Prediksi hanya jika kelipatan skip_frame)
        if frame_count % skip_frame == 0:
            results = model.predict(
                source=frame,
                conf=0.45,       # Confidence threshold
                imgsz=320,       # UKURAN KECIL BIAR NGEBUT
                device=0,        # Pastikan pakai GPU
                verbose=False
            )
            
            # Update hasil terakhir
            last_results = results
            
            # Update Statistik (Hanya saat deteksi baru berjalan)
            if len(results) > 0:
                with stats_lock:
                    for box in results[0].boxes:
                        label = results[0].names[int(box.cls[0])].lower()
                        conf = float(box.conf[0])
                        
                        stats["total_scanned"] += 1
                        stats["sum_confidence"] += conf
                        stats["confidence_count"] += 1
                        
                        if label in stats:
                            stats[label] += 1
                        elif label in ['plastic', 'bottle']:
                            stats['recyclable'] += 1

        # 3. Menggambar Kotak (Menggunakan hasil last_results)
        # Trik ini yang bikin gak kelip-kelip! Kita gambar ulang hasil lama
        # di frame baru selagi nunggu AI mikir.
        if last_results:
            for result in last_results:
                for box in result.boxes:
                    coords = box.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = coords
                    label = result.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    
                    # Ambil warna
                    color = colors.get(label.lower(), (142, 142, 147))
                    
                    # Gambar kotak
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Label background
                    cv2.rectangle(frame, (x1, y1-25), (x1+150, y1), color, -1)
                    cv2.putText(frame, f"{label.title()} {conf:.0%}", (x1+5, y1-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 4. Encode ke JPEG untuk Browser
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        frame_count += 1
        
        # Kirim ke browser
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# ================================
# ROUTES
# ================================
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stats')
def get_stats_():
    with stats_lock:
        avg_conf = 0
        if stats["confidence_count"] > 0:
            avg_conf = int((stats["sum_confidence"] / stats["confidence_count"]) * 100)
        
        response_data = stats.copy()
        response_data['avg_confidence'] = avg_conf
        return jsonify(response_data)

# Route untuk Upload Image (Logic tetap sama)
@app.route('/detect_upload', methods=['POST'])
def detect_upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        img = cv2.imread(filepath)
        results = model.predict(source=img, conf=0.5, imgsz=640, device=0, verbose=False)
        
        # ... (Logika gambar sama seperti sebelumnya) ...
        # Saya ringkas bagian drawing upload biar kode gak kepanjangan
        # Pastikan copy logic drawing upload dari kode lamamu ke sini jika perlu detail custom
        
        result_filename = 'result_' + filename
        # Simpan result (plot bawaan yolov8 untuk simplifikasi, atau manual draw kayak diatas)
        res_plotted = results[0].plot()
        cv2.imwrite(os.path.join(app.config['UPLOAD_FOLDER'], result_filename), res_plotted)

        return jsonify({
            'original': filename,
            'result': result_filename,
            'url': f"/static/uploads/{result_filename}"
        })

if __name__ == "__main__":
    try:
        app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
    finally:
        # Matikan kamera kalau server stop
        webcam_stream.stop()