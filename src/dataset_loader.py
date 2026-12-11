
import csv
from pathlib import Path
from src.audio_loader import loadAudio


def load_dataset(dataset_path):

    dataset_path = Path(dataset_path)

    metadata_path = dataset_path / "metadata.csv"
    audio_folder = dataset_path / "audio"

    if not metadata_path.exists():
        raise FileNotFoundError("metadata.csv not found")

    dataset = []

    with open(metadata_path, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            audio_file = row["audio_file"]
            transcript = row["transcript"].strip()

            audio_path = audio_folder / audio_file

            if not audio_path.exists():
                raise FileNotFoundError(
                    f"Audio file not found: {audio_path}"
                )

            if not transcript:
                raise ValueError(
                    f"Transcript is empty for {audio_file}"
                )

            audio, sample_rate = loadAudio(str(audio_path))

            dataset.append({
                "audio_file": audio_file,
                "audio": audio,
                "sample_rate": sample_rate,
                "transcript": transcript
            })

    return dataset
