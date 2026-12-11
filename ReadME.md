# Audio Signal Analysis & Speech Recognition

A Python-based project that explores **Digital Signal Processing (DSP)** techniques and their applications in audio analysis and Automatic Speech Recognition (ASR).

The project provides tools for loading, analyzing, processing, and extracting meaningful features from audio signals, as well as experimenting with speech recognition using OpenAI Whisper.

> **Project Status:** Under Development

---

## Overview

This project aims to build a practical audio processing pipeline that connects fundamental DSP concepts with real-world speech recognition applications.

It covers the main stages of audio processing, starting from reading raw audio signals and analyzing their properties, through signal transformations and feature extraction, and finally applying speech recognition models.

## Features

### 1. Audio Fundamentals
- Load and read WAV audio files.
- Retrieve audio properties such as sample rate and duration.
- Analyze the number of samples.
- Visualize audio waveforms.

### 2. Frequency Analysis
- Fourier Transform (FFT).
- Frequency spectrum analysis.
- Short-Time Fourier Transform (STFT).
- Spectrogram visualization.

### 3. Audio Signal Processing
- Signal delay and advance.
- Linear convolution.
- FIR filtering.
- Noise reduction experiments.
- Audio normalization and resampling.

### 4. Time-Frequency Analysis
- Spectrogram generation.
- Mel Spectrogram.
- Visualization of audio signals in the time-frequency domain.

### 5. Feature Extraction
- Audio framing and windowing.
- Mel filter bank.
- Log-Mel Spectrogram.
- Mel-Frequency Cepstral Coefficients (MFCC).

### 6. Automatic Speech Recognition
- Speech recognition using OpenAI Whisper.
- Audio transcription experiments.
- Evaluation using Word Error Rate (WER).

### 7. Dataset Handling
- Organizing audio samples.
- Loading audio datasets.
- Preparing audio data for feature extraction and recognition experiments.

---

## Technologies Used

- **Python** — Main programming language.
- **NumPy** — Numerical and signal operations.
- **SciPy** — Scientific computing and signal processing.
- **Matplotlib** — Audio signal visualization.
- **Librosa** — Audio analysis and feature extraction utilities.
- **SoundFile** — Audio file reading and writing.
- **OpenAI Whisper** — Automatic Speech Recognition.
- **Tkinter** — Graphical User Interface.

---

## Project Structure

```text
Audio_Signal_Analysis/
│
├── audio/
│   ├── original/
│   └── processed/
│
├── dataset/
│   ├── audio/
│   └── metadata.csv
│
├── outputs/
│
├── src/
│   ├── audio_loader.py
│   ├── dataset_loader.py
│   ├── feature_extraction.py
│   ├── features.py
│   ├── filtering.py
│   ├── frequency_analysis.py
│   ├── mel_spectrogram.py
│   ├── resampling.py
│   ├── signal_operations.py
│   ├── spectrogram.py
│   └── visualization.py
│
├── gui.py
├── main.py
├── prepare_dataset.py
├── test_asr.py
├── test_dataset.py
├── test_feature_extraction.py
├── test_mel.py
├── test_real_mfcc.py
├── test_resampling.py
├── test_spectrogram.py
├── test_visualization.py
│
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Audio_Signal_Analysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

---

## Running the Project

To launch the graphical interface:

```bash
python gui.py
```

The GUI is currently a preliminary interface and is being improved as the project develops.

---

## Dataset

The project uses audio samples stored in the `dataset/audio/` directory.

Audio files are used for testing signal processing operations, extracting audio features, and experimenting with speech recognition.

---

## Project Goals

- Understand the fundamentals of digital audio signals.
- Implement and experiment with DSP algorithms.
- Explore time-domain and frequency-domain audio analysis.
- Understand how MFCC features represent speech signals.
- Connect signal processing techniques to real-world ASR systems.
- Build an integrated graphical interface for audio analysis and speech recognition.

---

## Future Improvements

- Improve the graphical user interface.
- Integrate all processing modules into one workflow.
- Expand dataset preparation and evaluation tools.
- Improve speech recognition experiments.
- Add more visualization and analysis capabilities.
- Extend the project with additional audio processing techniques.

---

## License

This project is developed for educational and academic purposes.
