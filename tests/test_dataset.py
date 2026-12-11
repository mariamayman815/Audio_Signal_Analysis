
from src.dataset_loader import load_dataset

dataset = load_dataset("dataset")

print("Total recordings:", len(dataset))

for item in dataset:

    print("\n--------------------")

    print("Audio:", item["audio_file"])
    print("Sample Rate:", item["sample_rate"])
    print("Audio Shape:", item["audio"].shape)
    print("Transcript:", item["transcript"])
