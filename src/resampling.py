
import numpy as np
from scipy.signal import resample_poly
from math import gcd


def resample_audio(signal, original_rate, target_rate):

    signal = np.asarray(signal)

    if signal.ndim != 1:
        raise ValueError("Signal must be mono")

    if len(signal) == 0:
        raise ValueError("Signal cannot be empty")

    if original_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")

    if original_rate == target_rate:
        return signal.copy()

    common = gcd(original_rate, target_rate)

    up = target_rate // common
    down = original_rate // common

    resampled_signal = resample_poly(
        signal,
        up,
        down
    )

    return resampled_signal
