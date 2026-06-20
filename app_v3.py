
import streamlit as st
import pickle
import librosa
import librosa.display
import numpy as np
import torch
import tempfile
import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
import sounddevice as sd
import soundfile as sf
import os

from transformers import AutoProcessor, AutoModel

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Speech Emotion Recognition V3",
    page_icon="🎤",
    layout="wide"
)
if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<h1 style='text-align:center;color:#00D4FF'>
🎤 Speech Emotion Recognition V3
</h1>

<h3 style='text-align:center'>
wav2vec2 Transformer + Random Forest
</h3>

<h4 style='text-align:center;color:green'>
Accuracy: 91.32%
</h4>

<hr>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    processor = AutoProcessor.from_pretrained(
        "facebook/wav2vec2-base"
    )

    wav2vec_model = AutoModel.from_pretrained(
        "facebook/wav2vec2-base"
    )

    with open(
        "emotion_classifier.pkl",
        "rb"
    ) as f:

        classifier = pickle.load(f)

    with open(
        "label_map.pkl",
        "rb"
    ) as f:

        label_map = pickle.load(f)

    return (
        processor,
        wav2vec_model,
        classifier,
        label_map
    )

processor, wav2vec_model, classifier, label_map = load_models()

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

wav2vec_model.to(device)
wav2vec_model.eval()

def record_audio():

    duration = 5
    sample_rate = 16000

    st.info("🎙️ Recording... Speak now")

    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    temp_file = "recorded_audio.wav"

    sf.write(
        temp_file,
        recording,
        sample_rate
    )

    st.success("✅ Recording Complete")

    return temp_file
    sd.wait()

    temp_file = "recorded_audio.wav"

    sf.write(
        temp_file,
        recording,
        sample_rate)
# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Project Information")

st.sidebar.success(
    "Transformer-Based Emotion Recognition"
)

st.markdown("""
<style>

.stApp{
background: linear-gradient(
135deg,
#0F172A,
#111827,
#1E293B
);
color:white;
}

section[data-testid="stSidebar"]{
background:#111827;
}

div[data-testid="metric-container"]{
background:#1E293B;
padding:20px;
border-radius:15px;
border:1px solid #334155;
box-shadow:0px 0px 15px rgba(0,212,255,0.15);
}

h1,h2,h3,h4{
color:#00D4FF;
}

.stButton>button{
background:#00D4FF;
color:black;
border-radius:10px;
font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# UPLOAD
# --------------------------------------------------

st.markdown("---")

st.subheader("🎤 Audio Input")

record_btn = st.button(
    "🎙️ Record Live Audio (5 sec)"
)

recorded_path = None

if record_btn:
    recorded_path = record_audio()

uploaded_file = st.file_uploader(
    "Upload WAV File",
    type=["wav"]
)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if uploaded_file is not None or recorded_path:

    emotion_icons = {
        "happy":"😊",
        "sad":"😢",
        "angry":"😠",
        "fearful":"😨",
        "calm":"😌",
        "neutral":"😐",
        "disgust":"🤢",
        "surprised":"😲"
    }

    if recorded_path:

        temp_path = recorded_path

    else:

        with tempfile.NamedTemporaryFile(
            delete=False,
             suffix=".wav"
        ) as tmp:

            tmp.write(
                 uploaded_file.read()
            )

        temp_path = tmp.name

        temp_path = tmp.name

    # AUDIO

    audio, sr = librosa.load(
        temp_path,
        sr=16000
    )

    # WAV2VEC2 FEATURES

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

    # PREDICTION

    prediction = classifier.predict(
        embedding
    )[0]

    probabilities = classifier.predict_proba(
        embedding
    )[0]

    confidence = np.max(
        probabilities
    )

    emotion = label_map[
        prediction
    ]
    st.session_state.history.append({
    "Emotion": emotion,
    "Confidence": round(confidence * 100, 2)
})

    # --------------------------------------------------
    # KPIs
    # --------------------------------------------------

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Emotion",
        f"{emotion_icons.get(emotion,'🎤')} {emotion.upper()}"
    )

    c2.metric(
        "Confidence",
        f"{confidence*100:.2f}%"
    )

    c3.metric(
        "Model Accuracy",
        "91.32%"
    )

    st.progress(
        float(confidence)
    )

    # --------------------------------------------------
    # AUDIO PLAYER
    # --------------------------------------------------

    st.subheader(
        "Uploaded Audio"
    )

    st.audio(
        uploaded_file
    )

    # --------------------------------------------------
    # TOP 3 EMOTIONS
    # --------------------------------------------------

    st.subheader(
        "Top Predictions"
    )

    prob_df = pd.DataFrame({
        "Emotion":[
            label_map[i]
            for i in range(
                len(probabilities)
            )
        ],
        "Probability":probabilities
    })

    top3 = prob_df.sort_values(
        "Probability",
        ascending=False
    ).head(3)

    st.dataframe(
        top3,
        use_container_width=True
    )

    # --------------------------------------------------
    # CHART
    # --------------------------------------------------

    fig = px.bar(
        prob_df,
        x="Emotion",
        y="Probability",
        title="Emotion Probability Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # WAVEFORM
    # --------------------------------------------------

    st.subheader(
        "Audio Waveform"
    )

    fig, ax = plt.subplots(
        figsize=(10,3)
    )

    ax.plot(audio)

    ax.set_xlabel(
        "Samples"
    )

    ax.set_ylabel(
        "Amplitude"
    )

    st.pyplot(fig)

    # --------------------------------------------------
    # MEL SPECTROGRAM
    # --------------------------------------------------

    st.subheader(
        "Mel Spectrogram"
    )

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr
    )

    fig, ax = plt.subplots(
        figsize=(10,4)
    )

    img = librosa.display.specshow(
        librosa.power_to_db(
            mel
        ),
        sr=sr,
        x_axis="time",
        y_axis="mel",
        ax=ax
    )

    plt.colorbar(img)

    st.pyplot(fig)

st.subheader("📊 Prediction History")

history_df = pd.DataFrame(
    st.session_state.history
)

st.dataframe(
    history_df,
    use_container_width=True
)