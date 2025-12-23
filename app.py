from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import threading
import time
import random
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ================================
# KONFIGURASI AI (BACKEND)
# ================================
model = YOLO("best2.pt")
frame_to_predict = None
detection_results = []
lock = threading.Lock()

# Simulasi Database Sederhana untuk Analitik
stats = {
    "total_scanned": 0,
    "recyclable": 0,
    "hazardous": 0,
    "organic": 0,
    "general": 0,
    # Tambahan untuk menghitung rata-rata
    "sum_confidence": 0.0,
    "confidence_count": 0
}


def run_ai_inference():
    global frame_to_predict, detection_results, stats
    while True:
        if frame_to_predict is not None:
            current_frame = frame_to_predict.copy()
            results = model.predict(
                source=current_frame, conf=0.40, imgsz=640, device=0, verbose=False)

            temp_results = []
            if len(results) > 0:
                for box in results[0].boxes:
                    coords = box.xyxy[0].cpu().numpy().astype(int)
                    label = results[0].names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    temp_results.append((coords, conf, label))

                    # Update Statistik secara Real-time
                    with lock:
                        stats["total_scanned"] += 1
                        # Tambahkan nilai confidence (0.0 - 1.0)
                        stats["sum_confidence"] += conf
                        stats["confidence_count"] += 1  # Hitung jumlah deteksi
                        key = label.lower()
                        if key in stats:
                            stats[key] += 1
                        elif key in ['plastic', 'bottle']:
                            stats['recyclable'] += 1

            with lock:
                detection_results = temp_results

        time.sleep(0.01)


# Jalankan AI Thread
t = threading.Thread(target=run_ai_inference)
t.daemon = True
t.start()


def generate_frames():
    global frame_to_predict
    cap = cv2.VideoCapture(0)

    # Warna untuk kotak
    colors = {
        'recyclable': (89, 199, 52),    # Green
        'hazardous': (48, 59, 255),     # Red
        'organic': (0, 149, 255),       # Orange
        'general': (255, 122, 0),       # Blue
        'paper': (255, 255, 255),       # Putih
        'cardboard': (0, 165, 255)      # Oranye
    }

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_to_predict = frame

        with lock:
            current_detections = detection_results

        for (coords, conf, label) in current_detections:
            x1, y1, x2, y2 = coords
            color = colors.get(label.lower(), (142, 142, 147))  # Default Grey

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.rectangle(frame, (x1, y1-25), (x1+150, y1), color, -1)
            cv2.putText(frame, f"{label.title()} {conf:.0%}", (x1+5, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ================================
# ROUTES (WEBSITE)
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


# KONFIGURASI UPLOAD
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)  # Buat folder otomatis jika belum ada

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ================================
# LOGIKA DETEKSI GAMBAR UPLOAD
# ================================


@app.route('/detect_upload', methods=['POST'])
def detect_upload():
    from flask import request

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    if file:
        # 1. Simpan File Asli
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # 2. Proses dengan YOLO
        # Menggunakan conf 0.5 agar lebih akurat pada gambar diam
        img = cv2.imread(filepath)
        results = model.predict(source=img, conf=0.5,
                                imgsz=640, device=0, verbose=False)

        # 3. Gambar Kotak (Logic Visualisasi)
        colors = {
            'recyclable': (89, 199, 52),
            'hazardous': (48, 59, 255),
            'organic': (0, 149, 255),
            'general': (255, 122, 0),
            'paper': (255, 255, 255),
            'cardboard': (0, 165, 255)
        }

        for box in results[0].boxes:
            coords = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = coords
            label = results[0].names[int(box.cls[0])]
            conf = float(box.conf[0])

            # Ambil warna
            color = colors.get(label.lower(), (142, 142, 147))

            # Garis lebih tebal untuk foto
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            cv2.rectangle(img, (x1, y1-30), (x1+180, y1), color, -1)
            cv2.putText(img, f"{label.title()} {conf:.0%}", (x1+5, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # 4. Simpan Hasil
        result_filename = 'result_' + filename
        result_path = os.path.join(
            app.config['UPLOAD_FOLDER'], result_filename)
        cv2.imwrite(result_path, img)

        # 5. Kembalikan URL gambar hasil ke Browser
        return jsonify({
            'original': filename,
            'result': result_filename,
            'url': f"/static/uploads/{result_filename}"
        })


@app.route('/api/stats')
def get_stats_():
    with lock:
        # Hitung Rata-rata: Total Nilai / Jumlah Data
        avg_conf = 0
        if stats["confidence_count"] > 0:
            avg_conf = int((stats["sum_confidence"] /
                           stats["confidence_count"]) * 100)

        # Kirim data ke frontend (termasuk avg_confidence baru)
        response_data = stats.copy()
        response_data['avg_confidence'] = avg_conf

        return jsonify(response_data)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
