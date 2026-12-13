# Deep Learning-Based Drowsiness Detection System

A real-time eye-state monitoring system that uses a **Convolutional Neural Network (CNN)** built with PyTorch to classify eye images as **Open** or **Closed**. The project combines deep learning with OpenCV-based face and eye detection to identify prolonged eye closure and generate drowsiness warnings.

It includes two ways to run the detector:

- **Standalone webcam application** using OpenCV.
- **Flask web application** with a browser-based live camera feed, camera selection, status display, and audio alarm.

> **Disclaimer:** This is an educational/computer-vision project and should not be treated as a certified driver-monitoring or road-safety system. It can produce false detections and must not replace adequate rest or safety procedures.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Project](#running-the-project)
  - [Option 1: Flask Web Application](#option-1-flask-web-application)
  - [Option 2: Standalone Real-Time Detection](#option-2-standalone-real-time-detection)
  - [Option 3: Train the Model](#option-3-train-the-model)
- [Detection Logic](#detection-logic)
- [Flask API Routes](#flask-api-routes)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Overview

Driver fatigue and drowsiness can reduce attention and reaction time. This project explores a computer-vision approach to monitoring eye state through a webcam.

The system first detects a face and searches for eyes in the upper region of the detected face. Each eye region is converted to grayscale, resized, normalized, and passed to a trained CNN. The network estimates whether the eye is open or closed.

A frame-based counter tracks consecutive frames in which the detected eyes are classified as closed. When the counter reaches the configured threshold, the application displays a warning and activates an alarm.

The repository contains the model-training notebooks, saved model weights, real-time inference scripts, and a Flask-based browser interface.

## Key Features

- **CNN-based eye classification:** Classifies eye images into Open and Closed categories.
- **Real-time webcam monitoring:** Processes frames from a connected camera.
- **Face and eye localization:** Uses OpenCV Haar Cascade classifiers to locate faces and eyes.
- **Consecutive-frame detection:** Uses a configurable frame threshold to reduce alerts from a single closed-eye prediction.
- **Visual feedback:** Draws bounding boxes around detected faces and eyes and displays the current detection state.
- **Drowsiness warning:** Displays `DROWSY! WAKE UP!` when the closed-eye threshold is reached.
- **Audio alert:** The standalone script uses Windows `winsound` when available; the web interface generates an alarm through the browser Web Audio API.
- **Flask dashboard:** Provides a live video feed, camera selection, status updates, and controls to refresh or stop the camera.
- **Training notebooks:** Includes notebooks for a basic detection experiment and the CNN-based model.

## How It Works

The overall pipeline is:

1. **Capture:** Read a frame from the webcam.
2. **Face detection:** Convert the frame to grayscale and detect faces using the Haar Cascade face classifier.
3. **Eye detection:** Search for eyes in the upper half of each detected face.
4. **Preprocessing:** Crop each detected eye, resize it to `64 × 64`, and normalize pixel values to the `[0, 1]` range.
5. **CNN inference:** Pass the processed eye image to the trained PyTorch CNN.
6. **Classification:** Apply a sigmoid function to the model output to obtain an open-eye probability.
7. **State decision:** Treat a probability above `0.5` as Open and a probability below `0.5` as Closed.
8. **Temporal check:** Increase the closed-eye counter when the mean probability of detected eyes is below the threshold; otherwise reset it.
9. **Alert:** When the counter reaches 15 consecutive processed frames, show the drowsiness warning and activate the relevant alarm.

### Workflow Diagram

```text
                 Webcam / Camera
                        |
                        v
                  Capture Frame
                        |
                        v
               Convert to Grayscale
                        |
                        v
                 Detect Face(s)
                        |
                        v
             Detect Eyes in Face Region
                        |
                        v
             Crop and Preprocess Eye(s)
              64 x 64, Grayscale,
                 Normalization
                        |
                        v
                 Trained CNN Model
                        |
                        v
             Open-Eye Probability
                        |
                        v
              Open / Closed Decision
                        |
                        v
          Check Consecutive Closed Frames
                        |
               +--------+--------+
               |                 |
          Below Threshold    Threshold Reached
               |                 |
               v                 v
          Continue Video    Drowsiness Warning
                                  |
                                  v
                             Audio Alert
```

---

## Dataset

The training notebook expects the dataset to be arranged into two class folders inside `data/`:

```text
data/
├── Closed_Eyes/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
└── Open_Eyes/
    ├── image_1.jpg
    ├── image_2.jpg
    └── ...
```

The notebook's recorded output reports:

| Dataset class | Number of images |
|---|---:|
| Closed_Eyes | 2,000 |
| Open_Eyes | 2,000 |
| **Total** | **4,000** |

### Data preprocessing

The notebook performs the following operations:

- Reads images in grayscale.
- Resizes each image to `64 × 64` pixels.
- Converts pixel values to floating-point values and divides by 255.
- Adds a channel dimension for the CNN input.
- Uses data augmentation on the training subset:
  - Random horizontal flipping.
  - Random rotation between approximately `-10°` and `+10°`.
  - Random brightness scaling between `0.8` and `1.2`.

### Dataset splitting

The notebook uses a seeded random split:

| Subset | Percentage | Images |
|---|---:|---:|
| Training | 70% | 2,800 |
| Validation | 15% | 600 |
| Testing | 15% | 600 |
| **Total** | **100%** | **4,000** |

The random seed is set to `42` for reproducibility.

**Note:** The dataset folder must be present locally in the expected structure before training. If the data is not included in your downloaded copy, obtain the dataset separately and place it under `data/`.

---

## Model Architecture

The main model is a custom CNN implemented using PyTorch.

### Convolutional feature extractor

The network contains four convolutional blocks:

| Block | Input channels | Output channels | Main operations |
|---|---:|---:|---|
| 1 | 1 | 16 | Conv2D → BatchNorm → ReLU → MaxPool |
| 2 | 16 | 32 | Conv2D → BatchNorm → ReLU → MaxPool |
| 3 | 32 | 64 | Conv2D → BatchNorm → ReLU → MaxPool |
| 4 | 64 | 128 | Conv2D → BatchNorm → ReLU → MaxPool |

Each convolution uses a `3 × 3` kernel with padding of 1. Each max-pooling layer reduces the spatial dimensions by a factor of two.

### Classification head

After feature extraction, the model uses:

1. Adaptive Average Pooling to reduce the feature map to `1 × 1`.
2. Flatten to convert the feature map into a feature vector.
3. Dropout with probability `0.4`.
4. A fully connected layer that produces one output logit.

A sigmoid function converts the logit into a probability.

### Model output

| Probability | Predicted class |
|---|---|
| Greater than `0.5` | Open |
| Less than or equal to `0.5` | Closed |

The model definition in the inference scripts must remain compatible with the architecture used to create `drowsiness_cnn.pt`.

### Training configuration

The main notebook records these settings:

| Parameter | Value |
|---|---|
| Image size | 64 × 64 |
| Batch size | 64 |
| Epochs | 15 |
| Learning rate | 0.001 |
| Random seed | 42 |
| Device selection | CUDA if available, otherwise CPU |
| Model output file | `drowsiness_cnn.pt` |

The notebook uses PyTorch datasets and data loaders for training, validation, and testing. Consult the notebook for the complete training and evaluation implementation.

---

## Project Structure

```text
DeepLearning-Drowsiness-Detection/
│
├── data/
│   ├── Closed_Eyes/
│   └── Open_Eyes/
│
├── templates/
│   └── index.html
│
├── BasicDetectionModel.ipynb
├── DeepDrowsinessDetection.ipynb
│
├── app.py
├── realtime_detection.py
│
├── drowsiness_cnn.pt
├── yolov5s.pt
│
├── image.png
├── requirements.txt
└── .gitattributes
```

### File and folder explanation

| File / Folder | Purpose |
|---|---|
| `data/` | Contains the Open Eyes and Closed Eyes image classes used by the training notebook. |
| `templates/` | Contains the HTML template used by Flask. |
| `templates/index.html` | Browser interface with camera selection, live feed, status, and alarm controls. |
| `BasicDetectionModel.ipynb` | Notebook for the basic detection-model experiment. |
| `DeepDrowsinessDetection.ipynb` | Main notebook for dataset loading, preprocessing, CNN training, and model development. |
| `app.py` | Flask application that serves the browser interface and streams webcam frames. |
| `realtime_detection.py` | Standalone OpenCV webcam detection script. |
| `drowsiness_cnn.pt` | Saved PyTorch state dictionary for the trained CNN. |
| `yolov5s.pt` | YOLOv5 small pretrained weights file present in the repository; the documented CNN inference pipeline does not use it. |
| `image.png` | Image asset included in the repository. |
| `requirements.txt` | Python dependencies. |
| `.gitattributes` | Git attributes configuration. |

---

## Technologies Used

| Technology | Role |
|---|---|
| Python | Main programming language |
| PyTorch | CNN architecture, training, and inference |
| NumPy | Numerical operations and image-array processing |
| OpenCV | Webcam capture, image preprocessing, and Haar Cascade detection |
| Flask | Backend web framework |
| HTML, CSS, JavaScript | Browser dashboard and frontend interactions |
| Matplotlib | Training visualizations |
| Pillow | Image-processing dependency |
| PyYAML | Configuration-related dependency |
| Torchvision | PyTorch vision utilities and dependency |
| tqdm | Progress bars during processing |

---

## Requirements

- Python 3.x
- A working webcam
- pip
- The project files and trained model weights
- Dataset folders if you want to train the model again

The repository's `requirements.txt` lists:

```text
matplotlib
numpy
opencv-python<5
Pillow
PyYAML
torch
torchvision
tqdm
Flask
```

A compatible PyTorch installation is required. For GPU acceleration, install the PyTorch build compatible with your CUDA environment. The inference scripts currently load the saved model onto the CPU.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Adiraj001/DeepLearning-Drowsiness-Detection.git
```

### 2. Enter the project directory

```bash
cd DeepLearning-Drowsiness-Detection
```

### 3. Create a virtual environment (recommended)

Using `venv`:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Verify the model file

Make sure the following file exists in the project root:

```text
drowsiness_cnn.pt
```

The inference scripts stop with a model-not-found message if this file is missing. You can recreate it by running the main training notebook with the dataset available.

---

## Running the Project

There are two inference options in the repository.

### Option 1: Flask Web Application

Run:

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

#### Web interface features

- **Camera dropdown:** Select an available camera.
- **Refresh list:** Scan for available cameras again.
- **Stop:** Stop the selected camera stream.
- **Live video:** View the processed webcam feed.
- **Status display:** See messages such as `Eyes open`, `Eyes closed`, `No eyes detected`, or `DROWSY!`.
- **Test sound:** Test the browser audio alarm.
- **Automatic alert:** The browser checks the backend status periodically and activates the alarm when drowsiness is detected.

The Flask application probes camera indices from `0` through `4`. It uses the DirectShow backend on Windows and OpenCV's default backend on other operating systems.

### Option 2: Standalone Real-Time Detection

Run:

```bash
python realtime_detection.py
```

The script opens the default webcam and displays a window containing the processed video.

- Green eye bounding box: the eye is classified as open.
- Red eye bounding box: the eye is classified as closed.
- `Awake`: the closed-eye threshold has not been reached.
- `DROWSY! WAKE UP!`: the closed-eye threshold has been reached.

On Windows, the script uses `winsound.Beep()` for an audio warning when the module is available.

Press **Q** to close the detection window.

### Option 3: Train the Model

Open the main notebook:

```text
DeepDrowsinessDetection.ipynb
```

You can use Jupyter Notebook or JupyterLab:

```bash
jupyter lab
```

Then:

1. Open `DeepDrowsinessDetection.ipynb`.
2. Verify that the `data/Closed_Eyes/` and `data/Open_Eyes/` folders exist.
3. Run the notebook cells in order.
4. Review dataset loading and preprocessing.
5. Train the CNN using the configured training settings.
6. Review the training and validation output.
7. Run the evaluation cells.
8. Ensure that `drowsiness_cnn.pt` is generated in the project root.

The saved model can then be used by `app.py` or `realtime_detection.py`.

---

## Detection Logic

### Eye-state classification

For every detected eye, the model produces a logit. The sigmoid function converts it into an open-eye probability:

```python
probability = torch.sigmoid(model(input_tensor)).item()
```

The application interprets the result as:

```python
if probability > 0.5:
    eye_state = "Open"
else:
    eye_state = "Closed"
```

### Consecutive-frame threshold

The inference scripts use:

```python
IMG_SIZE = 64
CLOSED_FRAMES_LIMIT = 15
```

When eyes are detected, the average open-eye probability is checked. If it is below `0.5`, the consecutive closed-frame counter increases. Otherwise, the counter resets to zero.

When the counter reaches 15, the system marks the current state as drowsy.

**Important:** The threshold is based on processed video frames, not a fixed number of seconds. Its time duration depends on the actual camera and processing frame rate.

---

## Flask API Routes

The Flask application exposes the following routes:

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Renders the main HTML dashboard. |
| `/cameras` | GET | Returns available camera indices and the currently selected camera. |
| `/select` | POST | Selects a camera or stops camera selection. |
| `/status` | GET | Returns the current status, drowsiness flag, and camera source. |
| `/video_feed` | GET | Streams processed frames as an MJPEG response. |

### Example: Select a camera

```http
POST /select
Content-Type: application/json
```

Request body:

```json
{
  "source": 0
}
```

To stop the selected camera:

```json
{
  "source": null
}
```

### Example: Status response

```json
{
  "status": "Eyes open",
  "drowsy": false,
  "source": 0
}
```

The returned status depends on the current camera and detection state.

---

## Configuration

The following settings are defined in the inference code and can be adjusted:

| Setting | Current value | Description |
|---|---:|---|
| `IMG_SIZE` | 64 | Width and height of the preprocessed eye image. |
| `CLOSED_FRAMES_LIMIT` | 15 | Number of consecutive closed-eye frames required for an alert. |
| `MAX_CAMERAS_TO_PROBE` | 5 | Number of camera indices checked by the Flask application. |
| Probability threshold | 0.5 | Separates Open and Closed predictions. |

If you change the CNN architecture or input preprocessing, make sure the trained weights and both inference scripts remain compatible.

---

## Troubleshooting

### 1. Model not found

**Error:**

```text
Model not found: drowsiness_cnn.pt
Train it first by running the notebook.
```

**Solution:**

- Verify that `drowsiness_cnn.pt` is in the project root.
- Run the main notebook to train and save the model if necessary.
- Make sure the model filename and path match the inference script.

### 2. Could not open the webcam

**Possible causes:**

- Another application is using the camera.
- The camera is disconnected or disabled.
- The operating system has denied camera permission.
- The selected camera index is incorrect.

**Solution:**

- Close other applications using the webcam.
- Check camera permissions.
- Try another camera index in the Flask application.
- Verify that the webcam works in another application.

### 3. No cameras found in the web application

Click **Refresh list** in the dashboard. The application checks a limited set of camera indices, so a camera using a higher index may not appear automatically.

### 4. OpenCV window does not appear

Make sure that the installed OpenCV package supports GUI functions. Avoid using a headless OpenCV build when running the standalone display script.

### 5. Audio alert does not work

- In the standalone script, `winsound` is available only on Windows.
- In the web application, browser audio may require a user interaction first.
- Use the **Test sound** button to check browser audio.
- Check browser tab and system volume settings.

### 6. PyTorch or model-loading error

Make sure that PyTorch is installed correctly and that the model file was generated using the same CNN architecture expected by the inference scripts.

---

## Limitations

- Haar Cascade detection can fail under poor lighting, unusual face angles, or partial occlusion.
- The system depends on a visible face and detectable eyes.
- Glasses, reflections, camera quality, and movement can affect detection.
- The model classifies eye state; it does not directly measure a driver's fatigue level.
- A 15-frame threshold does not represent a fixed duration across different frame rates.
- The current implementation uses a simple threshold-based temporal rule rather than a more advanced temporal model.
- The repository does not establish a certified real-world accuracy or safety guarantee.
- The saved model is loaded on the CPU in the current inference scripts, which may limit processing speed on some systems.

---

## Future Improvements

Potential improvements include:

- Add a more robust face and landmark detection method.
- Improve performance in low-light conditions.
- Add head-pose estimation and yawning detection.
- Use temporal models to analyze eye closure over time.
- Add configurable alert thresholds and sensitivity settings.
- Evaluate the model on a separate, diverse real-world dataset.
- Report precision, recall, F1-score, confusion matrix, and test accuracy.
- Add support for GPU inference where appropriate.
- Improve the dashboard with detection history and configurable settings.
- Add more robust handling for multiple faces and camera failures.

---

## Author

**Aditya Raj Pandey**

- GitHub: [@Adiraj001](https://github.com/Adiraj001)
- LinkedIn: [Aditya Raj Pandey](https://www.linkedin.com/in/adityarajpandey-adiraj/)

---

## Acknowledgements

This project was developed as a practical exploration of deep learning, computer vision, CNN-based image classification, and real-time webcam processing.

If you find this project useful, consider giving the repository a ⭐ on GitHub.

---

**Made with Python, PyTorch, OpenCV, and Flask.**
