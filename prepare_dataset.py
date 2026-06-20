import os
import glob
import pandas as pd

emotion_map = {
    "01":"neutral",
    "02":"calm",
    "03":"happy",
    "04":"sad",
    "05":"angry",
    "06":"fearful",
    "07":"disgust",
    "08":"surprised"
}

rows = []

files = glob.glob(
    "data/RAVDESS/**/*.wav",
    recursive=True
)

for file in files:

    filename = os.path.basename(file)

    emotion_code = filename.split("-")[2]

    emotion = emotion_map[emotion_code]

    rows.append(
        {
            "path": file,
            "emotion": emotion
        }
    )

df = pd.DataFrame(rows)

print(df.head())

df.to_csv(
    "ravdess.csv",
    index=False
)

print("Saved ravdess.csv")