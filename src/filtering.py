
import numpy as np


def fir_filter(signal, coefficients):
    
    """
    Apply a causal FIR filter using convolution.
    The output has the same length as the input signal.
    """

    signal = np.asarray(signal)
    coefficients = np.asarray(coefficients)

    if signal.ndim != 1 or coefficients.ndim != 1:
        raise ValueError("Signal and coefficients must be 1D arrays")

    if len(coefficients) == 0:
        raise ValueError("Filter coefficients cannot be empty")

    filtered_signal = np.convolve(
        signal,
        coefficients,
        mode="full"
    )

    # Keep the output length equal to the input length
    filtered_signal = filtered_signal[:len(signal)]

    return filtered_signal
