
from src.dataset_loader import load_dataset
from src.feature_extraction import extract_mfcc_features

dataset = load_dataset("dataset")

features_dataset = []

for item in dataset:

    mfcc = extract_mfcc_features(
        item["audio"],
        item["sample_rate"]
    )

    features_dataset.append({
        "audio_file": item["audio_file"],
        "mfcc": mfcc,
        "transcript": item["transcript"]
    })

    print("\n--------------------")
    print("Audio:", item["audio_file"])
    print("MFCC Shape:", mfcc.shape)
    print("Transcript:", item["transcript"])

print("\nTotal processed recordings:", len(features_dataset))
