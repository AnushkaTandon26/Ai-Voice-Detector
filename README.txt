#  AI Voice Deepfake Detection System

A machine learning-based system to detect real vs fake (deepfake) audio using audio feature extraction and classification models.

---

##  Overview

This project focuses on identifying whether an audio sample is **real or AI-generated (deepfake)** using:

* Audio preprocessing
* Feature extraction (Mel Spectrograms)
* Deep learning models

---

## Features

* Audio classification (Real vs Fake)
* Mel Spectrogram feature extraction
* Hybrid deep learning models
* Support for ASVspoof & FakeAVCeleb datasets

---

## Tech Stack

* Python
* Librosa
* NumPy
* Scikit-learn
* PyTorch / TensorFlow

---

## Project Structure

```bash
ai_voice_detector/
│
├── dataset/
├── audio_dataset/
├── models/
├── train.py
├── evaluate.py
├── extract_audio.py
├── prepare_asvspoof.py
└── requirements.txt
```

---

## Setup

### 1️Clone repo

```bash
git clone https://github.com/your-username/ai-voice-detector.git
cd ai-voice-detector
```

---

### 2️Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3️Run training

```bash
python train.py
```

---

### 4️Evaluate model

```bash
python evaluate.py
```

---

## Datasets Used

* ASVspoof Dataset
* FakeAVCeleb Dataset

⚠️ Datasets are not included due to size limitations.
