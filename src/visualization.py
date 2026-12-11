
import numpy as np
import matplotlib.pyplot as plt


def plot_waveform(signal, sample_rate):
    """
    Plot an audio signal in the time domain.
    """

    signal = np.asarray(signal)

    time = np.arange(len(signal)) / sample_rate

    plt.figure(figsize=(12, 4))

    plt.plot(time, signal)

    plt.title("Audio Waveform")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")

    plt.grid()
    plt.tight_layout()
    plt.show()


def plot_frequency_spectrum(frequencies, magnitude):
    """
    Plot the frequency spectrum of a signal.
    """

    plt.figure(figsize=(12, 4))

    plt.plot(frequencies, magnitude)

    plt.title("Frequency Spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")

    plt.grid()
    plt.tight_layout()
    plt.show()




def plot_spectrogram(times, frequencies, magnitude):
    
    # Plot the time-frequency representation of a signal.
    
    magnitude_db = 20 * np.log10(magnitude + 1e-10)

    plt.figure(figsize=(12, 5))

    plt.pcolormesh(
        times,
        frequencies,
        magnitude_db.T,
        shading="auto",
        cmap="magma"
    )

    plt.title("Audio Spectrogram")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")

    plt.colorbar(label="Magnitude (dB)")

    plt.tight_layout()
    plt.show()




def plot_mel_spectrogram(times, mel_spectrogram):

    mel_db = 20 * np.log10(mel_spectrogram + 1e-10)

    plt.figure(figsize=(12, 5))

    plt.pcolormesh(
        times,
        np.arange(mel_spectrogram.shape[1]),
        mel_db.T,
        shading="auto",
        cmap="magma"
    )

    plt.title("Mel Spectrogram")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Mel Filter Index")
    plt.colorbar(label="Magnitude (dB)")

    plt.tight_layout()
    plt.show()





def plot_mfcc(times, mfcc):

    plt.figure(figsize=(12, 5))

    plt.pcolormesh(
        times,
        np.arange(mfcc.shape[1]),
        mfcc.T,
        shading="auto",
        cmap="magma"
    )

    plt.title("MFCC")
    plt.xlabel("Time (seconds)")
    plt.ylabel("MFCC Coefficient")
    plt.colorbar(label="Coefficient Value")

    plt.tight_layout()
    plt.show()



