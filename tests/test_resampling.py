
from src.audio_loader import loadAudio
from src.resampling import resample_audio

# Load original audio
audio, original_rate = loadAudio("audio/original/sample.wav")

# Resample to 16 kHz
target_rate = 16000

resampled_audio = resample_audio(
    audio,
    original_rate,
    target_rate
)

print("Original Sample Rate:", original_rate)
print("Target Sample Rate:", target_rate)

print("Original Samples:", len(audio))
print("Resampled Samples:", len(resampled_audio))

print("Original Duration:", len(audio) / original_rate)
print("Resampled Duration:", len(resampled_audio) / target_rate)
