
import numpy as np

from src.audio_loader import loadAudio
from src.resampling import resample_audio

from src.spectrogram import (
    frame_signal,
    apply_window,
    compute_stft
)

from src.mel_spectrogram import (
    create_mel_filter_bank,
    compute_mel_spectrogram,
    apply_log,
    compute_mfcc
)

from src.visualization import plot_mfcc


def extract_mfcc_features(audio, sample_rate):

    # 1. Framing
    frames = frame_signal(audio, sample_rate)

    # 2. Windowing
    windowed_frames = apply_window(frames)

    # 3. STFT
    hop_length = int(sample_rate * 0.010)

    frequencies, times, magnitude = compute_stft(
        windowed_frames,
        sample_rate,
        hop_length
    )

    # 4. Mel Filter Bank
    filter_bank = create_mel_filter_bank(
        sample_rate,
        n_fft=frames.shape[1],
        n_mels=26
    )

    # 5. Mel Spectrogram
    mel_spec = compute_mel_spectrogram(
        magnitude,
        filter_bank
    )

    # 6. Log Mel
    log_mel = apply_log(mel_spec)

    # 7. MFCC
    mfcc = compute_mfcc(
        log_mel,
        num_mfcc=13
    )

    return times, mfcc


# Load original audio
audio, original_rate = loadAudio("audio/original/sample.wav")

audio = np.asarray(audio)

if audio.ndim == 2:
    audio = np.mean(audio, axis=1)

# Keep original audio
original_audio = audio.copy()

print("--- Original Audio ---")
print("Sample Rate:", original_rate)
print("Samples:", len(original_audio))
print("Duration:", len(original_audio) / original_rate)

# Extract original MFCC
original_times, original_mfcc = extract_mfcc_features(
    original_audio,
    original_rate
)

# Resampling
target_rate = 16000

resampled_audio = resample_audio(
    original_audio,
    original_rate,
    target_rate
)

print("\n--- Resampled Audio ---")
print("Sample Rate:", target_rate)
print("Samples:", len(resampled_audio))
print("Duration:", len(resampled_audio) / target_rate)

# Extract MFCC after resampling
resampled_times, resampled_mfcc = extract_mfcc_features(
    resampled_audio,
    target_rate
)

# Compare results
print("\n--- MFCC Comparison ---")

print("Original MFCC Shape:", original_mfcc.shape)
print("Resampled MFCC Shape:", resampled_mfcc.shape)

difference = np.abs(original_mfcc - resampled_mfcc)

print("Mean Absolute Difference:", np.mean(difference))
print("Maximum Absolute Difference:", np.max(difference))

# Visualize both
plot_mfcc(original_times, original_mfcc)
plot_mfcc(resampled_times, resampled_mfcc)
