# deepfake_detection
Deepfake Detection — README

Project: Deepfake Detection
Purpose: Detect manipulated/synthetic face videos and flag potential deepfakes.
Author: Your Name
Last updated: 2025-11-09

Table of Contents

Project Overview

Key Features

Repository Structure

Data

Preprocessing

Model(s) & Approach

Training

Evaluation

Inference / API

Deployment

Usage Examples

Performance Tips & Tricks

Ethics, Limitations & Responsible Use

Citations & References

License

Project Overview

This repository implements a deepfake-video detection pipeline. It includes code for:

extracting frames and faces,

training and evaluating a classifier on frame-level or video-level features,

running inference (single-video or directory) via a simple REST API,

optional deployment via a WSGI server (e.g., Gunicorn / Render).

The goal is to provide a reproducible baseline that you can extend (better data, stronger models, temporal modules, ensembling).

Key Features

Face extraction & alignment from video frames

Configurable model architectures (Xception / EfficientNet / custom CNN)

Frame-level classification + simple video-level aggregation (mean/max)

Training loop with checkpoints, tensorboard logging

Inference API (Flask) for single-video or batch processing

Evaluation scripts producing precision, recall, F1, ROC AUC, confusion matrix

Guidance on deployment and ethical considerations

Repository Structure
deepfake-detection/
├── data/
│   ├── raw/                     # raw videos (should be kept out of repo)
│   └── processed/               # frames, faces, train/val splits
├── notebooks/                   # EDA and experiments
├── src/
│   ├── preprocessing.py         # frame extraction, face detection, alignment
│   ├── dataset.py               # PyTorch Dataset and Dataloader
│   ├── models.py                # model definitions
│   ├── train.py                 # training loop
│   ├── evaluate.py              # evaluation scripts
│   └── api.py                   # Flask app for inference
├── checkpoints/                 # saved model weights
├── requirements.txt
├── README.md
└── LICENSE

Data
Recommended datasets (public)

FaceForensics++ (manipulated videos, multiple types)

DFDC (Deepfake Detection Challenge dataset)

Celeb-DF

Notes: These datasets are large and typically require registration. Always follow dataset licenses and usage rules. Store the raw videos under data/raw/ and never commit raw video files to a public repo.

Suggested local layout
data/raw/real/             # real videos
data/raw/fake/             # generated/manipulated videos
data/processed/faces/      # cropped face images per video
data/splits/train.txt      # list of (video_path,label)
data/splits/val.txt

Preprocessing

Extract frames from each video.

Detect faces per frame (MTCNN / dlib / RetinaFace).

Align and crop faces, normalize size (e.g., 224×224 or 299×299).

Save crops with folder structure:

processed/
└── <video_id>/
    ├── frame_00001.jpg
    └── frame_00002.jpg

Example (frame extraction + face crop in Python)
# pseudo / simplified
from preprocessing import extract_frames, detect_and_crop_faces

extract_frames('data/raw/real/video1.mp4', 'data/processed/video1/frames')
detect_and_crop_faces('data/processed/video1/frames', 'data/processed/video1/faces')

Model(s) & Approach
Architectures

Xception (common baseline for deepfake detection)

EfficientNet-B0/B3 (for speed/accuracy tradeoffs)

Custom CNN or ResNet variants for experimentation

Prediction Strategies

Frame-level classifier: classify each face frame independently (fast).

Video-level aggregation: compute mean or max of frame scores; optionally use an LSTM/Temporal module to aggregate temporal information.

Ensembling: average predictions across multiple models for robustness.

Training
requirements.txt
flask
torch
torchvision
pillow
opencv-python
numpy
pandas
tqdm
scikit-learn
matplotlib
tensorboard
facenet-pytorch    # or MTCNN / retinaface bindings
gunicorn

Example training command
# from repository root
python src/train.py --config configs/xception_train.yaml

Key training hyperparameters

epochs: 20–50 (start small)

batch_size: 8–32 (depends on GPU)

lr: 1e-4 (Adam) with ReduceLROnPlateau or Cosine schedule

input_size: 224 or 299

data augmentation: random crop, horizontal flip, color jitter, gaussian blur (use cautiously)

Checkpointing & Logging

Save best model by validation AUC or F1.

Use TensorBoard for loss/metric tracking:

tensorboard --logdir runs/

Evaluation
Metrics

Accuracy

Precision / Recall / F1

ROC AUC (important for class-imbalance)

Confusion matrix per-video and per-frame

Per-video evaluation

Aggregate frame-level predictions (mean score) → threshold (0.5 default) → video label.

Example evaluation command
python src/evaluate.py --weights checkpoints/best.pth --split data/splits/val.txt

Inference / API

A simple Flask API src/api.py allows you to upload a video and receive a deepfake score.

Example endpoints

POST /predict/video — accepts multipart/form-data with a video file, returns JSON:

{
  "video": "uploaded_filename.mp4",
  "score": 0.87,             // model confidence fake probability
  "label": "fake",
  "frame_scores": [0.12, 0.99,...] // optional
}

Run API locally
# dev server (not for production)
python src/api.py

# production (recommended)
gunicorn api:app --bind 0.0.0.0:5000 --workers 2

Deployment
Small demo (Flask + Gunicorn)

Package the model weights (or download them at startup from object storage).

Use Gunicorn and a process manager (systemd) or containerize with Docker.

Dockerfile (example)
FROM python:3.9-slim
WORKDIR /app
COPY . /app
RUN pip install -r requirements.txt
ENV PORT=5000
CMD ["gunicorn", "src.api:app", "--bind", "0.0.0.0:5000", "--workers", "2"]

Render / Heroku / AWS

For Render: create a Web Service, Start Command: gunicorn src.api:app

For Heroku: use Procfile: web: gunicorn src.api:app

For AWS: consider Elastic Beanstalk, ECS, or EKS depending on scale

Important: Keep model weights and private data secure (S3 or other object store), never store large model files in the git repo.

Usage Examples
Local prediction (script)
python src/infer.py --weights checkpoints/best.pth --video samples/test1.mp4
# Output: video: test1.mp4, score: 0.73, label: fake

CURL to API
curl -X POST "http://localhost:5000/predict/video" \
  -F "file=@/path/to/video.mp4"

Performance Tips & Tricks

Face detection quality is critical: use robust detectors (RetinaFace) and skip low-confidence detections.

Balance classes during training or use class weighting / focal loss.

Try temporal smoothing or models that model motion artifacts (CNN + LSTM).

Use higher-res inputs for subtle artifacts but balance with GPU limits.

Use ensemble of frame-level and temporal models for better generalization.

Ethics, Limitations & Responsible Use

This tool is for research, detection, and educational purposes only.

Deepfake detection models may:

Fail on unseen manipulation methods (cat-and-mouse with forgery creators),

Be biased if trained on limited identities/datasets,

Generate false positives (risk of wrongfully accusing a real video).

Do not use this project to violate privacy, harass individuals, or make unverified public accusations.

When deploying, disclose limitations and provide human-in-the-loop verification before any critical decision.

Citations & References

(Recommend citing major datasets / papers — fill these properly when you prepare your final report)

FaceForensics++ — Rössler et al.

DFDC — Deepfake Detection Challenge

Xception baseline for deepfake detection — Sabir et al.

Papers on temporal detection and attention mechanisms

Troubleshooting

Model not loading: ensure correct path to checkpoint and same model architecture used in training & inference.

Slow inference: batch frame preprocessing, run on GPU, or use TensorRT/ONNX optimizations.

High false positives: inspect false-positive examples, check preprocessing alignment, and expand training data diversity.

Next Steps / Improvements

Use video-level temporal models (I3D, TSN, 3D CNNs) or transformer-based spatio-temporal models.

Implement continual learning or online updating with human-reviewed samples.

Convert model to ONNX/TensorRT for faster server-side inference.

Contact & Contribution

If you want to contribute, open an issue or PR. For questions or collaboration, contact: your-email@example.com.

License

Specify a license (MIT, Apache-2.0, etc.) — example:

MIT License

Quick-start checklist

Put raw videos in data/raw/ (do not commit to git).

Run preprocessing to generate processed/ face images.

Configure requirements.txt, create virtualenv, pip install -r requirements.txt.

Train: python src/train.py --config configs/xception.yaml.

Evaluate: python src/evaluate.py --weights checkpoints/best.pth.

Start API: gunicorn src.api:app --bind 0.0.0.0:5000.
