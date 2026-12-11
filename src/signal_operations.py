import numpy as np

def delay_signal(signal,delay_samples):

    if delay_samples< 0:
        raise ValueError("Delay must be non-negative")
    
    if delay_samples==0:
        return signal.copy()

    zeros=np.zeros(delay_samples)
    delay_signal=np.concatenate((zeros,signal))

    return delay_signal


def advance_signal(signal, advance_samples):

    if advance_samples < 0:
        raise ValueError("Advance must be non-negative")

    if advance_samples == 0:
        return signal.copy()

    advanced_signal = signal[advance_samples:]

    return advanced_signal


def convolve_signals(signal, impulse_response):

    result = np.convolve(signal, impulse_response, mode="full")
    
    return result

signal = np.array([10, 20, 30, 40])
delayed = delay_signal(signal, 2)
advanced = advance_signal(signal, 2)

print("Original:", signal)
print("Delayed:", delayed)
print("Advanced:", advanced)