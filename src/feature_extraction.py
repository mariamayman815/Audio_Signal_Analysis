
import numpy as np
from src.resampling import resample_audio
from src.spectrogram import frame_signal, apply_window, compute_stft
from src.mel_spectrogram import (
    create_mel_filter_bank,
    compute_mel_spectrogram,
    apply_log,
    compute_mfcc
)


def extract_mfcc_features(audio, sample_rate, target_rate=16000):

    audio = np.asarray(audio)

    # Convert stereo to mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    # Resample to 16 kHz
    if sample_rate != target_rate:
        audio = resample_audio(audio, sample_rate, target_rate)
        sample_rate = target_rate

    # Framing
    frames = frame_signal(audio, sample_rate)

    # Windowing
    windowed_frames = apply_window(frames)

    # STFT
    hop_length = int(sample_rate * 0.010)

    frequencies, times, magnitude = compute_stft(
        windowed_frames,
        sample_rate,
        hop_length
    )

    # Mel Filter Bank
    filter_bank = create_mel_filter_bank(
        sample_rate,
        n_fft=frames.shape[1],
        n_mels=26
    )

    # Mel Spectrogram
    mel_spec = compute_mel_spectrogram(magnitude, filter_bank)

    # Log Mel
    log_mel = apply_log(mel_spec)

    # MFCC
    mfcc = compute_mfcc(log_mel, num_mfcc=13)

    return mfcc
