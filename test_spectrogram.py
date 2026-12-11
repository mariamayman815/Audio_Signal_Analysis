
import numpy as np

from src.spectrogram import (
    frame_signal,
    apply_window,
    compute_stft
)

from src.visualization import plot_spectrogram

sample_rate = 16000

time = np.arange(sample_rate) / sample_rate

signal = (
    np.sin(2 * np.pi * 500 * time)
    + np.sin(2 * np.pi * 1500 * time)
)

# 1. Framing
frames = frame_signal(signal, sample_rate)

# 2. Windowing
windowed_frames = apply_window(frames)

# 3. STFT
hop_length = 160

frequencies, times, magnitude = compute_stft(
    windowed_frames,
    sample_rate,
    hop_length
)

# 4. Spectrogram
plot_spectrogram(
    times,
    frequencies,
    magnitude
)
