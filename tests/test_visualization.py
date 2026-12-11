
import numpy as np

from src.visualization import (
    plot_waveform,
    plot_frequency_spectrum
)

from src.frequency_analysis import analyze_frequency


sample_rate = 1000

time = np.arange(1000) / sample_rate

signal = (
    np.sin(2 * np.pi * 50 * time)
    + np.sin(2 * np.pi * 120 * time)
)

# Plot waveform
plot_waveform(signal, sample_rate)

# Analyze frequency
frequencies, magnitude = analyze_frequency(
    signal,
    sample_rate
)

# Plot frequency spectrum
plot_frequency_spectrum(
    frequencies,
    magnitude
)
