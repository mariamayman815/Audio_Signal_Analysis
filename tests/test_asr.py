
from pathlib import Path
import re
import whisper

from src.dataset_loader import load_dataset


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()


def calculate_wer(actual, predicted):
    actual_words = normalize_text(actual)
    predicted_words = normalize_text(predicted)

    n = len(actual_words)

    dp = [[0] * (len(predicted_words) + 1)
          for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i

    for j in range(len(predicted_words) + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, len(predicted_words) + 1):

            if actual_words[i - 1] == predicted_words[j - 1]:
                cost = 0
            else:
                cost = 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    errors = dp[n][len(predicted_words)]

    return errors / n if n > 0 else 0


dataset = load_dataset("dataset")

print("Loading Whisper model...")
model = whisper.load_model("tiny.en", device="cpu")
print("Model loaded successfully!")

total_wer = 0

for item in dataset:

    audio_path = Path("dataset") / "audio" / item["audio_file"]

    result = model.transcribe(
        str(audio_path),
        language="en",
        fp16=False,
        verbose=False
    )

    actual = item["transcript"]
    predicted = result["text"].strip()

    wer = calculate_wer(actual, predicted)
    total_wer += wer

    print("\n--------------------")
    print("Audio:", item["audio_file"])
    print("Actual Text:", actual)
    print("Predicted Text:", predicted)
    print(f"WER: {wer * 100:.2f}%")


average_wer = total_wer / len(dataset)

print("\n====================")
print(f"Average WER: {average_wer * 100:.2f}%")
print(f"Word Accuracy (1 - WER): {(1 - average_wer) * 100:.2f}%")
