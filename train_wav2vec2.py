
import pandas as pd
import numpy as np
import librosa
import pickle
import torch

from tqdm import tqdm
from transformers import AutoProcessor, AutoModel

print("Loading wav2vec2...")

processor = AutoProcessor.from_pretrained(
    "facebook/wav2vec2-base"
)

model = AutoModel.from_pretrained(
    "facebook/wav2vec2-base"
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

print("Using Device:", device)

# -----------------------------------------
# Load Dataset
# -----------------------------------------

df = pd.read_csv(
    "ravdess_labels.csv"
)

features = []
labels = []

# -----------------------------------------
# Feature Extraction
# -----------------------------------------

for _, row in tqdm(
    df.iterrows(),
    total=len(df)
):

    try:

        audio, sr = librosa.load(
            row["path"],
            sr=16000
        )

        inputs = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )

        input_values = inputs.input_values.to(device)

        with torch.no_grad():

            outputs = model(
                input_values
            )

        embedding = (
            outputs.last_hidden_state
            .mean(dim=1)
            .squeeze()
            .cpu()
            .numpy()
        )

        features.append(
            embedding
        )

        labels.append(
            row["label"]
        )

    except Exception as e:

        print(
            "Error:",
            row["path"]
        )

        print(e)

X = np.array(features)
y = np.array(labels)

print("Feature Shape:", X.shape)
print("Label Shape:", y.shape)

with open(
    "wav2vec_features.pkl",
    "wb"
) as f:

    pickle.dump(
        (X, y),
        f
    )

print(
    "Saved wav2vec_features.pkl"
)

