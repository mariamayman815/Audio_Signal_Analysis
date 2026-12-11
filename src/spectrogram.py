
import numpy as np


def frame_signal(
    signal,
    sample_rate,
    frame_duration_ms=25,
    hop_duration_ms=10
):
    
    # Divide an audio signal into overlapping frames.
    

    signal = np.asarray(signal)

    if signal.ndim != 1:
        raise ValueError("Signal must be mono (1D)")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")

    if frame_duration_ms <= 0 or hop_duration_ms <= 0:
        raise ValueError("Frame and hop durations must be positive")

    # Convert milliseconds into samples
    frame_length = int(
        round(sample_rate * frame_duration_ms / 1000)
    )

    hop_length = int(
        round(sample_rate * hop_duration_ms / 1000)
    )

    if frame_length == 0 or hop_length == 0:
        raise ValueError("Frame and hop lengths must be at least one sample")

    if hop_length > frame_length:
        raise ValueError("Hop length cannot exceed frame length")

    if len(signal) < frame_length:
        raise ValueError("Signal is shorter than one frame")

    # Calculate number of complete frames
    num_frames = 1 + (
        (len(signal) - frame_length) // hop_length
    )

    # Create overlapping frames
    frames = np.array([
        signal[i * hop_length : i * hop_length + frame_length]
        for i in range(num_frames)
    ])

    return frames




def apply_window(frames):
    
    # Apply Hann window to each frame.
    
    frames = np.asarray(frames)

    if frames.ndim != 2:
        raise ValueError("Frames must be a 2D array")

    if frames.shape[1] < 2:
        raise ValueError("Each frame must contain at least 2 samples")

    # Create Hann window
    window = np.hanning(frames.shape[1])

    # Apply window to all frames
    windowed_frames = frames * window

    return windowed_frames



def compute_stft(windowed_frames, sample_rate, hop_length):

    """
    Compute Short-Time Fourier Transform for all frames.

    Returns-->
        frequencies: Frequency bins in Hz.
        times: Time position of each frame in seconds.
        magnitude: Magnitude spectrum for each frame.
    """

    windowed_frames = np.asarray(windowed_frames)

    if windowed_frames.ndim != 2:
        raise ValueError("Windowed frames must be a 2D array")

    if windowed_frames.shape[0] == 0 or windowed_frames.shape[1] == 0:
        raise ValueError("Windowed frames cannot be empty")

    if sample_rate <= 0 or hop_length <= 0:
        raise ValueError("Sample rate and hop length must be positive")

    num_frames, frame_length = windowed_frames.shape

    # Apply FFT to each frame
    stft_result = np.fft.rfft(
        windowed_frames,
        axis=1
    )

    # Calculate magnitude
    magnitude = np.abs(stft_result)

    # Calculate frequency bins
    frequencies = np.fft.rfftfreq(
        frame_length,
        d=1 / sample_rate
    )

    # Calculate time position of each frame (center)
    times = (
        np.arange(num_frames) * hop_length
        + frame_length / 2
    ) / sample_rate

    return frequencies, times, magnitude


