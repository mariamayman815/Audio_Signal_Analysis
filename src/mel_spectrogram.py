
import numpy as np


def hz_to_mel(frequency):
    return 2595 * np.log10(1 + frequency / 700)



def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)



def create_mel_filter_bank(sample_rate, n_fft, n_mels=26,
                           fmin=0, fmax=None):

    if fmax is None:
        fmax = sample_rate / 2

    if sample_rate <= 0 or n_fft <= 0 or n_mels <= 0:
        raise ValueError("Invalid input values")

    if fmin < 0 or fmax <= fmin or fmax > sample_rate / 2:
        raise ValueError("Invalid frequency range")

    # Step 1 Convert frequency limits from Hz to Mel
    min_mel = hz_to_mel(fmin)
    max_mel = hz_to_mel(fmax)

    # Step 2 Generate equally spaced Mel points
    mel_points = np.linspace(min_mel, max_mel, n_mels + 2)

    # Step 3 Convert Mel points back to Hz
    hz_points = mel_to_hz(mel_points)

    # Step 4 Convert Hz points to FFT bin indices
    bin_points = np.floor(
        (n_fft + 1) * hz_points / sample_rate
    ).astype(int)

    # Step 5 Create an empty filter bank
    num_bins = n_fft // 2 + 1
    filter_bank = np.zeros((n_mels, num_bins))

    # Step 6 Build triangular filters
    for i in range(n_mels):

        left = bin_points[i]
        center = bin_points[i + 1]
        right = bin_points[i + 2]

        # Rising part of the triangle
        for j in range(left, center):
            filter_bank[i, j] = (
                (j - left) / (center - left)
            )

        # Falling part of the triangle
        for j in range(center, right):
            filter_bank[i, j] = (
                (right - j) / (right - center)
            )

    return filter_bank




def compute_mel_spectrogram(magnitude, filter_bank):

    magnitude = np.asarray(magnitude)
    filter_bank = np.asarray(filter_bank)

    if magnitude.ndim != 2 or filter_bank.ndim != 2:
        raise ValueError("Inputs must be 2D arrays")

    if magnitude.shape[1] != filter_bank.shape[1]:
        raise ValueError("Magnitude and filter bank dimensions do not match")

    # Apply Mel filters to the STFT magnitude
    mel_spectrogram = magnitude @ filter_bank.T

    return mel_spectrogram



def apply_log(mel_spectrogram):

    mel_spectrogram = np.asarray(mel_spectrogram)

    if mel_spectrogram.ndim != 2:
        raise ValueError("Input must be a 2D array")

    if np.any(mel_spectrogram < 0):
        raise ValueError("Magnitude values cannot be negative")

    epsilon = 1e-10

    log_mel = np.log(mel_spectrogram + epsilon)

    return log_mel



def compute_mfcc(log_mel, num_mfcc=13):

    log_mel = np.asarray(log_mel)

    if log_mel.ndim != 2:
        raise ValueError("Input must be a 2D array")

    if num_mfcc <= 0 or num_mfcc > log_mel.shape[1]:
        raise ValueError("Invalid number of MFCC coefficients")

    num_frames, num_mels = log_mel.shape

    # Generate DCT basis
    n = np.arange(num_mels)
    k = np.arange(num_mfcc)[:, np.newaxis]

    dct_basis = np.cos(
        (np.pi / num_mels) * (n + 0.5) * k
    )

    # Normalize DCT coefficients
    dct_basis[0] *= np.sqrt(1 / num_mels)
    dct_basis[1:] *= np.sqrt(2 / num_mels)

    # Apply DCT to each frame
    mfcc = log_mel @ dct_basis.T

    return mfcc


