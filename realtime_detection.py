"""Real-time drowsiness detection.

Loads the trained model (drowsiness_cnn.pt) and uses the webcam via OpenCV.
Run:  python realtime_detection.py     (press 'q' to quit)
"""
import os
import cv2
import numpy as np
import torch
import torch.nn as nn

try:
    import winsound  # Windows beep for the alarm
except ImportError:
    winsound = None

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'drowsiness_cnn.pt')
IMG_SIZE = 64
CLOSED_FRAMES_LIMIT = 15  # consecutive closed-eye frames before the alarm


# Model definition (must match the notebook)
def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.MaxPool2d(2))


class DrowsinessCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.4), nn.Linear(128, 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


# Load model
if not os.path.exists(MODEL_PATH):
    raise SystemExit(f'Model not found: {MODEL_PATH}\nTrain it first by running the notebook.')
model = DrowsinessCNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
model.eval()

# OpenCV detectors
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def prob_open(gray_eye):
    """Return probability (0-1) that the eye is open."""
    img = cv2.resize(gray_eye, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        return torch.sigmoid(model(x)).item()


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit('Could not open the webcam.')

closed_count = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    probs = []

    for (fx, fy, fw, fh) in face_cascade.detectMultiScale(gray, 1.3, 5):
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 200, 0), 2)
        face_top = gray[fy:fy + fh // 2, fx:fx + fw]  # eyes are in the upper half
        for (ex, ey, ew, eh) in eye_cascade.detectMultiScale(face_top, 1.1, 5):
            p = prob_open(face_top[ey:ey + eh, ex:ex + ew])
            probs.append(p)
            color = (0, 255, 0) if p > 0.5 else (0, 0, 255)
            cv2.rectangle(frame, (fx + ex, fy + ey), (fx + ex + ew, fy + ey + eh), color, 2)

    if probs:  # only update when eyes were found
        closed_count = closed_count + 1 if np.mean(probs) < 0.5 else 0

    if closed_count >= CLOSED_FRAMES_LIMIT:
        cv2.putText(frame, 'DROWSY! WAKE UP!', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if winsound:
            winsound.Beep(1000, 200)
    else:
        cv2.putText(frame, 'Awake', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow('Drowsiness Detection (q to quit)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
