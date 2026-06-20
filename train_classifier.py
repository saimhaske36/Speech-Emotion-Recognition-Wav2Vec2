
import pickle
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score

# Load Features

with open(
    "wav2vec_features.pkl",
    "rb"
) as f:

    X, y = pickle.load(f)

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)

# Random Forest

clf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

clf.fit(
    X_train,
    y_train
)

pred = clf.predict(
    X_test
)

acc = accuracy_score(
    y_test,
    pred
)

print()

print(
    "Accuracy:",
    acc
)

print()

print(
    classification_report(
        y_test,
        pred
    )
)

with open(
    "emotion_classifier.pkl",
    "wb"
) as f:

    pickle.dump(
        clf,
        f
    )

print(
    "Saved emotion_classifier.pkl"
)

