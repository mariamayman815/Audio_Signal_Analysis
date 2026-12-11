
import numpy as np


def delay_signal(signal, delay_samples):
    
    # Delay a signal by adding zeros at the beginning.
    

    if delay_samples < 0:
        raise ValueError("Delay must be non-negative")

    if delay_samples == 0:
        return signal.copy()

    zeros = np.zeros(delay_samples)

    delayed_signal = np.concatenate((zeros, signal))

    return delayed_signal


def advance_signal(signal, advance_samples):
    
    # Advance a signal by removing samples from the beginning.
    

    if advance_samples < 0:
        raise ValueError("Advance must be non-negative")

    if advance_samples == 0:
        return signal.copy()

    advanced_signal = signal[advance_samples:]

    return advanced_signal


def convolve_signals(signal, impulse_response):
    
    # Apply linear convolution between a signal and an impulse response.
    

    result = np.convolve(
        signal,
        impulse_response,
        mode="full"
    )

    return result
