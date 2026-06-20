import pickle
import librosa
import torch
import numpy as np

from transformers import AutoProcessor, AutoModel

# --------------------------------------------------
# Load wav2vec2
# --------------------------------------------------

print("Loading wav2vec2...")

processor = AutoProcessor.from_pretrained(
    "facebook/wav2vec2-base"
)

wav2vec_model = AutoModel.from_pretrained(
    "facebook/wav2vec2-base"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

wav2vec_model.to(device)
wav2vec_model.eval()

# --------------------------------------------------
# Load Classifier
# --------------------------------------------------

with open(
    "emotion_classifier.pkl",
    "rb"
) as f:

    classifier = pickle.load(f)

# --------------------------------------------------
# Load Label Map
# --------------------------------------------------

with open(
    "label_map.pkl",
    "rb"
) as f:

    label_map = pickle.load(f)

# --------------------------------------------------
# Audio File
# --------------------------------------------------

audio_file = input(
    "Enter WAV file path: "
)

# --------------------------------------------------
# Load Audio
# --------------------------------------------------

audio, sr = librosa.load(
    audio_file,
    sr=16000
)

# --------------------------------------------------
# Extract wav2vec2 Features
# --------------------------------------------------

inputs = processor(
    audio,
    sampling_rate=16000,
    return_tensors="pt",
    padding=True
)

input_values = inputs.input_values.to(device)

with torch.no_grad():

    outputs = wav2vec_model(
        input_values
    )

embedding = (
    outputs.last_hidden_state
    .mean(dim=1)
    .squeeze()
    .cpu()
    .numpy()
)

embedding = embedding.reshape(
    1,
    -1
)

# --------------------------------------------------
# Predict
# --------------------------------------------------

prediction = classifier.predict(
    embedding
)[0]

emotion = label_map[prediction]

# Probability

probabilities = classifier.predict_proba(
    embedding
)[0]

confidence = np.max(
    probabilities
)

# --------------------------------------------------
# Result
# --------------------------------------------------

print()
print("=" * 40)
print("Predicted Emotion :", emotion.upper())
print(
    "Confidence        :",
    round(confidence * 100, 2),
    "%"
)
print("=" * 40)