"""Drowsiness detection web app.

Run:  python app.py      then open http://127.0.0.1:5000
Pick a camera from the dropdown; the live feed shows eye status and a drowsiness alert.
"""
import os
import threading
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, Response, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'drowsiness_cnn.pt')
IMG_SIZE = 64
CLOSED_FRAMES_LIMIT = 15
MAX_CAMERAS_TO_PROBE = 5
BACKEND = cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY


# ---------------- model ----------------
def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout),
                         nn.ReLU(), nn.MaxPool2d(2))


class DrowsinessCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Dropout(0.4), nn.Linear(128, 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


if not os.path.exists(MODEL_PATH):
    raise SystemExit(f'Model not found: {MODEL_PATH}\nTrain it first by running the notebook.')
model = DrowsinessCNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def prob_open(gray_eye):
    img = cv2.resize(gray_eye, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        return torch.sigmoid(model(x)).item()


# ---------------- shared state ----------------
app = Flask(__name__)
lock = threading.Lock()
state = {'source': None, 'status': 'No camera selected', 'drowsy': False}


def probe_cameras():
    """Return indices of cameras that can be opened (skips the one currently streaming)."""
    found = []
    for i in range(MAX_CAMERAS_TO_PROBE):
        if i == state['source']:
            found.append(i)
            continue
        cap = cv2.VideoCapture(i, BACKEND)
        if cap.isOpened() and cap.read()[0]:
            found.append(i)
        cap.release()
    return found


def process_frame(frame, closed_count):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    probs = []
    for (fx, fy, fw, fh) in face_cascade.detectMultiScale(gray, 1.3, 5):
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 200, 0), 2)
        face_top = gray[fy:fy + fh // 2, fx:fx + fw]
        for (ex, ey, ew, eh) in eye_cascade.detectMultiScale(face_top, 1.1, 5):
            p = prob_open(face_top[ey:ey + eh, ex:ex + ew])
            probs.append(p)
            color = (0, 255, 0) if p > 0.5 else (0, 0, 255)
            cv2.rectangle(frame, (fx + ex, fy + ey), (fx + ex + ew, fy + ey + eh), color, 2)

    if probs:
        closed_count = closed_count + 1 if np.mean(probs) < 0.5 else 0
        status = 'Eyes closed' if np.mean(probs) < 0.5 else 'Eyes open'
    else:
        status = 'No eyes detected'

    drowsy = closed_count >= CLOSED_FRAMES_LIMIT
    if drowsy:
        cv2.putText(frame, 'DROWSY! WAKE UP!', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), 8)
    state['status'] = 'DROWSY!' if drowsy else status
    state['drowsy'] = drowsy
    return closed_count


def generate():
    cap, current, closed_count = None, None, 0
    try:
        while True:
            wanted = state['source']
            if wanted != current:  # source changed (or first run): reopen
                if cap is not None:
                    cap.release()
                    cap = None
                current, closed_count = wanted, 0
                if current is not None:
                    cap = cv2.VideoCapture(current, BACKEND)
                    if not cap.isOpened():
                        state['status'] = f'Cannot open camera {current}'
                        cap.release()
                        cap = None

            if cap is None:
                frame = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(frame, state['status'], (30, 240), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (200, 200, 200), 2)
                time.sleep(0.1)
            else:
                ok, frame = cap.read()
                if not ok:
                    state['status'] = 'Camera read failed'
                    time.sleep(0.1)
                    continue
                closed_count = process_frame(frame, closed_count)

            ok, jpg = cv2.imencode('.jpg', frame)
            if ok:
                yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n'
    finally:
        if cap is not None:
            cap.release()


# ---------------- routes ----------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/cameras')
def cameras():
    with lock:
        return jsonify(cameras=probe_cameras(), current=state['source'])


@app.route('/select', methods=['POST'])
def select():
    data = request.get_json(silent=True) or {}
    src = data.get('source')
    with lock:
        if src is None:
            state.update(source=None, status='No camera selected', drowsy=False)
        else:
            state.update(source=int(src), status='Starting...', drowsy=False)
    return jsonify(ok=True)


@app.route('/status')
def status():
    return jsonify(status=state['status'], drowsy=state['drowsy'], source=state['source'])


@app.route('/video_feed')
def video_feed():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, threaded=True)
