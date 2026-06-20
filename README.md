# 🎤 Speech Emotion Recognition using wav2vec2

## Overview

A Speech Emotion Recognition (SER) system that predicts emotions from speech audio using:

- wav2vec2 Transformer
- Random Forest Classifier
- Streamlit Dashboard

## Emotions Detected

- Angry 😠
- Calm 😌
- Disgust 🤢
- Fearful 😨
- Happy 😊
- Neutral 😐
- Sad 😢
- Surprised 😲

## Results

| Model | Accuracy |
|---------|----------|
| CNN + MFCC | 58.85% |
| wav2vec2 + Random Forest | **91.32%** |

## Tech Stack

- Python
- PyTorch
- Transformers
- Scikit-Learn
- Librosa
- Streamlit
- Plotly

## Project Structure

```text
S_E_R_S_V3/
│
├── app_v3.py
├── predict_wav2vec2.py
├── train_wav2vec2.py
├── train_classifier.py
├── emotion_classifier.pkl
├── label_map.pkl
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/saimhaske36/Speech-Emotion-Recognition-Wav2Vec2.git

cd Speech-Emotion-Recognition-Wav2Vec2

pip install -r requirements.txt
```

## Run Application

```bash
streamlit run app_v3.py
```

Open:

```text
http://localhost:8501
```

## Features

- Audio Upload
- Live Microphone Recording
- Emotion Prediction
- Confidence Score
- Probability Chart
- Waveform Visualization
- Mel Spectrogram
- Dark AI Dashboard

## Dataset

RAVDESS Dataset

## Future Improvements

- Multilingual Emotion Recognition
- Hindi & Marathi Support
- Mobile App
- Cloud Deployment

## Author

Sai Mhaske
