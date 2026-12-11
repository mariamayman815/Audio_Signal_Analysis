import numpy as np

def fir_filter(signal, coefficients):
    filtered_signal = np.convolve(
        signal,
        coefficients,
        mode="full"
    )

    return filtered_signal