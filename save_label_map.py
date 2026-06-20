import pickle

emotion_map = {
    0: "angry",
    1: "calm",
    2: "disgust",
    3: "fearful",
    4: "happy",
    5: "neutral",
    6: "sad",
    7: "surprised"
}

with open("label_map.pkl", "wb") as f:
    pickle.dump(emotion_map, f)

print("label_map.pkl saved successfully!")