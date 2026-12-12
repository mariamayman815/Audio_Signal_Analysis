
import soundfile as sf

from src.audio_loader import loadAudio
from src.filtering import fir_filter


def main():
    # 1. Load original audio
    audio, sample_rate = loadAudio(
        "audio/original/sample.wav"
    )
    print("Original samples:", len(audio))
    print("Sample Rate:", sample_rate)
    # 2. Apply Moving Average Filter
    coefficients = [1/5] * 5
    filtered_audio = fir_filter(
        audio,
        coefficients
    )
    # 3. Keep the original signal length
    filtered_audio = filtered_audio[:len(audio)]
    # 4. Save processed audio
    sf.write(
        "audio/processed/filtered_sample.wav",
        filtered_audio,
        sample_rate
    )
    print("Filtered samples:", len(filtered_audio))
    print("Audio saved successfully!")

if __name__ == "__main__":
    main()


#here we used very simple filter and of we dont use it in (ASR)
