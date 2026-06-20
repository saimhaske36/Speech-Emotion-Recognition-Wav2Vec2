import pandas as pd

df = pd.read_csv("ravdess.csv")

print("Total Samples:", len(df))

print(df["emotion"].value_counts())