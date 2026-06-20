import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("ravdess.csv")

le = LabelEncoder()

df["label"] = le.fit_transform(df["emotion"])

print(le.classes_)

df.to_csv(
    "ravdess_labels.csv",
    index=False
)

print("Saved ravdess_labels.csv")