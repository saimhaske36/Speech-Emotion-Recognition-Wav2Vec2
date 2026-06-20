from transformers import AutoProcessor, AutoModel

print("Loading processor...")

processor = AutoProcessor.from_pretrained(
    "facebook/wav2vec2-base"
)

print("Loading model...")

model = AutoModel.from_pretrained(
    "facebook/wav2vec2-base"
)

print("Success!")