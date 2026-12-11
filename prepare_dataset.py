
import numpy as np

from src.dataset_loader import load_dataset
from src.feature_extraction import extract_mfcc_features


dataset = load_dataset("dataset")

features = []
transcripts = []
audio_files = []

for item in dataset:

    mfcc = extract_mfcc_features(
        item["audio"],
        item["sample_rate"]
    )

    features.append(mfcc)
    transcripts.append(item["transcript"])
    audio_files.append(item["audio_file"])


np.savez(
    "outputs/speech_dataset.npz",
    features=np.array(features, dtype=object),
    transcripts=np.array(transcripts),
    audio_files=np.array(audio_files)
)

print("Dataset prepared successfully!")
print("Total recordings:", len(features))
print("Saved to: outputs/speech_dataset.npz")
