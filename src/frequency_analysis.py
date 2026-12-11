
import numpy as np


def analyze_frequency(signal, sample_rate):
    
    """
    Analyze a signal in the frequency domain using FFT.
    Returns-->
        frequencies: Frequency bins in Hz.
        magnitude: Magnitude of each frequency component.
    """

    signal = np.asarray(signal)

    if signal.ndim != 1:
        raise ValueError("Signal must be a 1D array")

    if len(signal) == 0:
        raise ValueError("Signal cannot be empty")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    num_samples = len(signal)

    # Apply Real FFT
    fft_result = np.fft.rfft(signal)

    # Calculate frequency bins
    frequencies = np.fft.rfftfreq(
        num_samples,
        d=1 / sample_rate
    )

    # Calculate magnitude
    magnitude = np.abs(fft_result) / num_samples

    # Normalize the one-sided spectrum
    if num_samples % 2 == 0:
        magnitude[1:-1] *= 2
    else:
        magnitude[1:] *= 2

    return frequencies, magnitude
