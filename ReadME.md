<div align="center">

# Audio Signal Analysis

**A hands-on toolkit for digital signal processing and speech features, with a desktop app to explore every step.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![GUI](https://img.shields.io/badge/GUI-PySide6%20(Qt)-41CD52?logo=qt&logoColor=white)
![ASR](https://img.shields.io/badge/ASR-OpenAI%20Whisper-412991)
![Status](https://img.shields.io/badge/roadmap-complete-8B7CFF)

![Spectrogram page](docs/screenshots/04-spectrogram.png)

</div>
> **Part of my speech recognition track.** This project builds the front end of an ASR system step by step: from raw audio to the Mel spectrograms and MFCC features that speech recognisers work with, then tests how well Whisper transcribes my own recordings.
## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Screenshots](#screenshots)
- [Getting started](#getting-started)
- [Using the app](#using-the-app)
- [Processing pipeline](#processing-pipeline)
- [Project structure](#project-structure)
- [Command-line scripts](#command-line-scripts)
- [Dataset format](#dataset-format)
- [Roadmap](#roadmap)
- [Tech stack](#tech-stack)
- [Notes](#notes)
---

## Overview

This project builds the core of an audio and speech-processing pipeline **from first principles**: loading a recording, moving it into the frequency domain, filtering it, cutting it into frames, and turning it into the Mel-frequency features that speech recognisers use. The DSP is written with NumPy/SciPy in `src/` rather than hidden behind a library, so each stage can be read, tested and inspected.

A dark-themed desktop app (`gui.py`) sits on top of those modules. Every parameter is a slider or a field, and every plot updates live, so you can *see* what a Hann window, a 5-tap versus 101-tap filter, or 10 dB of noise does to the signal.

## Features

| Area | What you can do |
|---|---|
| **Audio fundamentals** | Read audio, inspect sample rate, sample count, duration, peak and RMS, plot the waveform, play it back |
| **Frequency analysis** | FFT magnitude spectrum (linear or dB), dominant frequency, spectral centroid, strongest peaks |
| **Audio processing** | Moving-average, low-pass and high-pass FIR filters, custom coefficients, convolution, delay / advance, noise-reduction test |
| **Time-frequency** | Framing, Hann windowing, STFT, spectrogram, per-frame inspector |
| **Speech features** | Mel scale, triangular filter bank, log-mel spectrogram, MFCC |
| **Feature comparison** | Two recordings, clean vs noisy, original vs resampled sample rate |
| **Speech recognition** | Whisper transcription, word error rate with a colour-coded word alignment |
| **Dataset tools** | Browse `metadata.csv`, evaluate the whole set, export MFCC features to `.npz` |

## Preview

<table>
  <tr>
    <td width="50%"><b>Waveform</b><br><img src="docs/screenshots/01-waveform.png"></td>
    <td width="50%"><b>Spectrum</b><br><img src="docs/screenshots/02-spectrum.png"></td>
  </tr>
  <tr>
    <td><b>Filter lab</b> (low-pass filter on a noisy input)<br><img src="docs/screenshots/03-filter-lab.png"></td>
    <td><b>Mel &amp; MFCC</b><br><img src="docs/screenshots/05-mel-mfcc.png"></td>
  </tr>
  <tr>
    <td><b>Compare</b> (clean vs noisy MFCCs)<br><img src="docs/screenshots/06-compare.png"></td>
    <td><b>Recognition</b><br><img src="docs/screenshots/07-recognition.png"></td>
  </tr>
</table>

## Getting started

### Requirements

- Python 3.10 or newer
- A working audio output device (optional, only needed for playback)

### Install

```bash
git clone <your-repository-url>
cd Audio_Signal_Analysis

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

> **Speech recognition** needs `openai-whisper` (and PyTorch). The first time you pick a model, Whisper downloads it, so an internet connection is required once. Without Whisper installed, every other page still works.

### Run the app

```bash
python gui.py
```

The app opens `audio/original/sample.wav` automatically. Drag any WAV, FLAC, OGG or MP3 file onto the window to analyse it, or press `Ctrl+O`.

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Open an audio file |
| `Space` | Play / stop |

## Using the app

| Page | Use it to |
|---|---|
| **Waveform** | Check the basics: `duration = samples / sample rate`. Zoom into a few milliseconds with the toolbar. |
| **Spectrum** | Find where the energy is. Toggle the Hann window to see spectral leakage shrink. |
| **Filter lab** | Pick a filter, change taps or cutoff, and compare input and output in time, spectrum and frequency response. Save the result as WAV. |
| **Spectrogram** | Change frame and hop length, then scrub the frame inspector to see a frame before and after windowing. |
| **Mel & MFCC** | Change the number of mel filters and MFCC coefficients. Analysis runs at 16 kHz, like the feature extractor. |
| **Compare** | Measure how much MFCCs move between recordings, under noise, or after resampling. |
| **Recognition** | Transcribe with Whisper. Enter the reference text (filled in automatically for dataset files) to get WER and a word-by-word alignment. |
| **Dataset** | Score every recording at once and build `outputs/speech_dataset.npz`. |

## Processing pipeline

```
 audio file
     │
     ├─► resample to 16 kHz ─► framing (25 ms / 10 ms) ─► Hann window ─► STFT
     │                                                                     │
     │                                       mel filter bank ◄─────────────┘
     │                                             │
     │                                          log energies ─► DCT ─► MFCC (13 coefficients)
     │
     └─► FIR filter / shift / convolution ─► processed audio
```

## Project structure

```
Audio_Signal_Analysis/
├── gui.py                    Desktop app entry point
├── ui/                       App code: theme, widgets, state, one module per page
│   └── pages/
├── src/                      The DSP library
│   ├── audio_loader.py         Read audio files
│   ├── resampling.py           Sample-rate conversion
│   ├── frequency_analysis.py   FFT spectrum
│   ├── signal_operations.py    Delay, advance, convolution
│   ├── filtering.py            FIR filtering
│   ├── spectrogram.py          Framing, windowing, STFT
│   ├── mel_spectrogram.py      Mel filter bank, log, MFCC
│   ├── feature_extraction.py   End-to-end MFCC extraction
│   ├── dataset_loader.py       Dataset reader
│   └── visualization.py        matplotlib plots for scripts
├── dataset/
│   ├── metadata.csv            audio_file,transcript
│   └── audio/                  Recordings
├── audio/                    Original and processed samples
├── outputs/                  Generated features (speech_dataset.npz)
├── tests/                    Test scripts
├── main.py                   Command-line filter demo
├── prepare_dataset.py        Build the MFCC feature file
└── requirements.txt
```

## Command-line scripts

The library works without the GUI:

```bash
python main.py              # filter sample.wav and write audio/processed/filtered_sample.wav
python prepare_dataset.py   # extract MFCCs for the dataset into outputs/speech_dataset.npz
python -m tests.test_mel    # run a test script (see tests/ for the others)
```

## Dataset format

`dataset/metadata.csv` pairs each recording with what was said:

```csv
audio_file,transcript
audio_002.wav,Critical system failure.
audio_003.wav,Welcome to my world.
```

Put the audio in `dataset/audio/` and add one row per file. The Dataset page picks it up after **Reload**.

The exported `outputs/speech_dataset.npz` contains three arrays: `features` (one `frames × 13` MFCC matrix per recording), `transcripts` and `audio_files`.

## Roadmap

- [x] **1. Audio fundamentals**: read WAV, sampling rate, sample count, duration, waveform
- [x] **2. Frequency analysis**: Fourier transform, FFT, frequency spectrum
- [x] **3. Audio processing**: signal shifting, convolution, FIR filtering, noise reduction
- [x] **4. Time-frequency analysis**: framing, windowing, STFT, spectrogram
- [x] **5. Speech features**: Mel scale, Mel spectrogram, MFCC
- [x] **6. Feature comparison**: different recordings and speakers, effect of noise

**Status:** all six stages implemented, plus Whisper-based recognition with WER evaluation.

## Tech stack

Speech Recognition(OpenAI Whisper) . NumPy · SciPy · matplotlib · SoundFile · PySide6 (Qt) 

## Notes

- All analysis pages work on a mono mix. Stereo files are averaged to one channel.
- MFCCs are computed at 16 kHz. The mel filters always span 0 Hz to Nyquist, so extracting features at a different sample rate shifts every filter. This is why the pipeline resamples first, and the *Resampling* mode on the Compare page shows the effect.
