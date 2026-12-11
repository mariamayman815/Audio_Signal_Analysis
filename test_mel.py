
import numpy as np
from src.visualization import plot_mel_spectrogram
from src.mel_spectrogram import apply_log
from src.mel_spectrogram import compute_mfcc
from src.visualization import plot_mfcc

from src.spectrogram import (
    frame_signal,
    apply_window,
    compute_stft
)

from src.mel_spectrogram import (
    create_mel_filter_bank,
    compute_mel_spectrogram
)

# Generate a test signal
sample_rate = 16000
duration = 1

t = np.arange(sample_rate * duration) / sample_rate

signal = (
    np.sin(2 * np.pi * 500 * t)
    + np.sin(2 * np.pi * 1500 * t)
)

# STFT
frames = frame_signal(signal, sample_rate)
windowed_frames = apply_window(frames)

frequencies, times, magnitude = compute_stft(
    windowed_frames,
    sample_rate,
    hop_length=160
)

# Mel Filter Bank
filter_bank = create_mel_filter_bank(
    sample_rate,
    n_fft=400,
    n_mels=26
)

# Mel Spectrogram
mel_spec = compute_mel_spectrogram(
    magnitude,
    filter_bank
)

print("STFT Shape:", magnitude.shape)
print("Filter Bank Shape:", filter_bank.shape)
print("Mel Spectrogram Shape:", mel_spec.shape)

# plot_mel_spectrogram(times, mel_spec)

log_mel = apply_log(mel_spec)

print("Mel Spectrogram Shape:", mel_spec.shape)
print("Log Mel Shape:", log_mel.shape)

print("Original Mel Values:")
print(mel_spec[0, :5])

print("\nLog Mel Values:")
print(log_mel[0, :5])

mfcc = compute_mfcc(log_mel, num_mfcc=13)

print("Log Mel Shape:", log_mel.shape)
print("MFCC Shape:", mfcc.shape)

print("\nFirst Frame MFCC:")
print(mfcc[0])

plot_mfcc(times, mfcc)