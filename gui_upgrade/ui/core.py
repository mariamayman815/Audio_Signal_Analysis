"""Application state, background jobs, playback, Whisper and the DSP pipelines.

All DSP is done by the project's own modules in `src/`; this file only wires them together.
"""
from __future__ import annotations

import atexit
import csv
import importlib.util
import re
import shutil
import tempfile
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, QThread, QUrl, Signal

from src.dataset_loader import load_dataset
from src.feature_extraction import extract_mfcc_features
from src.mel_spectrogram import (apply_log, compute_mel_spectrogram, compute_mfcc,
                                 create_mel_filter_bank)
from src.resampling import resample_audio
from src.spectrogram import apply_window, compute_stft, frame_signal

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
FEATURES_NPZ = ROOT / "outputs" / "speech_dataset.npz"
PROCESSED_DIR = ROOT / "audio" / "processed"
TARGET_SR = 16000
WHISPER_MODELS = ["tiny.en", "base.en", "small.en"]
AUDIO_FILTER = "Audio files (*.wav *.flac *.ogg *.mp3 *.m4a);;All files (*.*)"


# ---------------------------------------------------------------- audio I/O ---------

def to_mono(x) -> np.ndarray:
    x = np.asarray(x)
    return x.mean(axis=1) if x.ndim == 2 else x


def read_audio(path) -> tuple[np.ndarray, int, int]:
    """Return (mono float32 samples, sample rate, original channel count)."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as err:  # e.g. m4a: fall back to whisper's ffmpeg loader if present
        try:
            import whisper  # noqa: PLC0415
            data, sr = whisper.load_audio(str(path)), TARGET_SR
        except Exception:
            raise RuntimeError(f"Cannot read {Path(path).name}: {err}") from err
    channels = 1 if data.ndim == 1 else data.shape[1]
    return to_mono(data).astype(np.float32), int(sr), channels


def to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    return x.astype(np.float64) if sr == TARGET_SR else resample_audio(x, sr, TARGET_SR)


def read_metadata() -> list[dict]:
    path = DATASET_DIR / "metadata.csv"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return [{"audio_file": r["audio_file"].strip(), "transcript": r["transcript"].strip()}
                for r in csv.DictReader(fh)]


def dataset_audio_path(name: str) -> Path:
    return DATASET_DIR / "audio" / name


# ---------------------------------------------------------------- model -------------

class AudioModel(QObject):
    """The recording currently open in the workspace."""
    loaded = Signal()
    whisperChanged = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.path: Path | None = None
        self.audio: np.ndarray | None = None
        self.sr = 0
        self.channels = 0
        self._a16: np.ndarray | None = None
        self._whisper_name = WHISPER_MODELS[0]

    @property
    def has_audio(self) -> bool:
        return self.audio is not None

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr if self.has_audio else 0.0

    @property
    def name(self) -> str:
        return self.path.name if self.path else ""

    @property
    def whisper_name(self) -> str:
        return self._whisper_name

    def set_whisper(self, name: str) -> None:
        if name != self._whisper_name:
            self._whisper_name = name
            self.whisperChanged.emit(name)

    def load(self, path) -> None:
        audio, sr, ch = read_audio(path)
        if len(audio) == 0:
            raise RuntimeError("The file contains no audio samples.")
        self.path, self.audio, self.sr, self.channels, self._a16 = Path(path), audio, sr, ch, None
        self.loaded.emit()

    def audio16(self) -> np.ndarray:
        """Mono signal at 16 kHz: what the MFCC pipeline and Whisper work on."""
        if self._a16 is None:
            self._a16 = to_16k(self.audio, self.sr)
        return self._a16

    def reference_text(self) -> str:
        """Transcript from dataset/metadata.csv when the open file is (a copy of) a dataset file."""
        if not self.path:
            return ""
        for row in read_metadata():
            cand = dataset_audio_path(row["audio_file"])
            if cand.name == self.path.name and cand.exists():
                try:
                    if cand.resolve() == self.path.resolve() or \
                            cand.stat().st_size == self.path.stat().st_size:
                        return row["transcript"]
                except OSError:
                    pass
        return ""


# ---------------------------------------------------------------- DSP pipelines -----

def stft_pipeline(x, sr: int, frame_ms: float = 25, hop_ms: float = 10) -> dict:
    frames = frame_signal(x, sr, frame_ms, hop_ms)           # 1. framing
    windowed = apply_window(frames)                          # 2. Hann window
    hop = int(round(sr * hop_ms / 1000))
    freqs, times, mag = compute_stft(windowed, sr, hop)      # 3. STFT
    return dict(frames=frames, windowed=windowed, freqs=freqs, times=times, mag=mag,
                hop=hop, frame_len=frames.shape[1], sr=sr)


def mel_pipeline(x, sr: int, n_mels: int = 26, n_mfcc: int = 13,
                 frame_ms: float = 25, hop_ms: float = 10) -> dict:
    s = stft_pipeline(x, sr, frame_ms, hop_ms)
    bank = create_mel_filter_bank(sr, n_fft=s["frame_len"], n_mels=n_mels)
    mel = compute_mel_spectrogram(s["mag"], bank)
    log_mel = apply_log(mel)
    mfcc = compute_mfcc(log_mel, num_mfcc=min(n_mfcc, n_mels))
    return dict(stft=s, bank=bank, mel=mel, log_mel=log_mel, mfcc=mfcc)


def add_noise(x: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(x))
    p_sig = float(np.mean(np.square(x))) or 1e-12
    scale = np.sqrt(p_sig / (10 ** (snr_db / 10) * np.mean(noise ** 2)))
    return x + noise * scale


# ---------------------------------------------------------------- word errors -------

def normalize_text(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text.lower()).split()


def align_words(reference: str, hypothesis: str) -> dict:
    """Word-level edit distance with a back-trace (same WER as the project's calculate_wer)."""
    r, h = normalize_text(reference), normalize_text(hypothesis)
    n, m = len(r), len(h)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and r[i - 1] == h[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("ok", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("ins", "", h[j - 1]))
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", r[i - 1], ""))
            i -= 1
        else:
            ops.append(("sub", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
    ops.reverse()
    count = lambda k: sum(1 for o in ops if o[0] == k)  # noqa: E731
    wer = dp[n][m] / n if n else (0.0 if not h else 1.0)
    return dict(ops=ops, wer=wer, subs=count("sub"), dels=count("del"), ins=count("ins"),
                ref_words=n)


# ---------------------------------------------------------------- Whisper -----------

class WhisperService:
    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    @staticmethod
    def installed() -> bool:
        return importlib.util.find_spec("whisper") is not None

    def transcribe(self, name: str, audio16: np.ndarray) -> str:
        import whisper  # noqa: PLC0415  (slow import: keep it off the UI thread)
        model = self._models.get(name)
        if model is None:
            model = self._models[name] = whisper.load_model(name, device="cpu")
        kw = dict(fp16=False, verbose=False)
        if name.endswith(".en"):
            kw["language"] = "en"
        result = model.transcribe(np.asarray(audio16, dtype=np.float32), **kw)
        return result["text"].strip()


# ---------------------------------------------------------------- dataset jobs ------

def evaluate_dataset(job, whisper: WhisperService, model_name: str) -> list[dict]:
    """Transcribe every recording in the dataset and score it (tests/test_asr.py)."""
    rows = read_metadata()
    results = []
    for i, row in enumerate(rows):
        job.progress.emit(i, len(rows), f"Transcribing {row['audio_file']}")
        audio, sr, _ = read_audio(dataset_audio_path(row["audio_file"]))
        predicted = whisper.transcribe(model_name, to_16k(audio, sr))
        res = align_words(row["transcript"], predicted)
        results.append(dict(audio_file=row["audio_file"], predicted=predicted, wer=res["wer"]))
        job.partial.emit(results[-1])
    job.progress.emit(len(rows), len(rows), "Done")
    return results


def build_feature_file(job) -> dict:
    """Extract MFCCs for the whole dataset and save outputs/speech_dataset.npz (prepare_dataset.py)."""
    job.progress.emit(0, 1, "Loading dataset")
    dataset = load_dataset(str(DATASET_DIR))
    features, transcripts, files = [], [], []
    for i, item in enumerate(dataset):
        job.progress.emit(i, len(dataset), f"MFCC {item['audio_file']}")
        features.append(extract_mfcc_features(item["audio"], item["sample_rate"]))
        transcripts.append(item["transcript"])
        files.append(item["audio_file"])
    FEATURES_NPZ.parent.mkdir(exist_ok=True)
    np.savez(FEATURES_NPZ, features=np.array(features, dtype=object),
             transcripts=np.array(transcripts), audio_files=np.array(files))
    job.progress.emit(len(dataset), len(dataset), "Saved")
    return describe_features()


def describe_features() -> dict | None:
    if not FEATURES_NPZ.exists():
        return None
    with np.load(FEATURES_NPZ, allow_pickle=True) as data:
        files = [str(f) for f in data["audio_files"]]
        shapes = [tuple(np.asarray(f).shape) for f in data["features"]]
    return dict(files=files, shapes=shapes, count=len(files),
                saved=datetime.fromtimestamp(FEATURES_NPZ.stat().st_mtime))


# ---------------------------------------------------------------- threads -----------

class Job(QThread):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int, str)
    partial = Signal(object)

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self.done.emit(self._fn(self))
        except Exception as err:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(f"{type(err).__name__}: {err}")


# ---------------------------------------------------------------- playback ----------

class Player(QObject):
    """Plays numpy arrays through Qt Multimedia (no PortAudio needed)."""
    position = Signal(float)
    playingChanged = Signal(bool)
    failed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.available = True
        self._n = 0
        self._dir = Path(tempfile.mkdtemp(prefix="audio_signal_lab_"))
        atexit.register(shutil.rmtree, self._dir, True)
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer  # noqa: PLC0415
            self._player = QMediaPlayer()
            self._output = QAudioOutput()
            self._player.setAudioOutput(self._output)
            self._player.positionChanged.connect(lambda ms: self.position.emit(ms / 1000))
            self._player.playbackStateChanged.connect(self._state)
            self._player.errorOccurred.connect(lambda _e, msg: self.failed.emit(msg))
            self._playing_state = QMediaPlayer.PlaybackState.PlayingState
        except Exception as err:  # noqa: BLE001
            self.available = False
            self._why = str(err)

    def _state(self, state) -> None:
        self.playingChanged.emit(state == self._playing_state)

    @property
    def playing(self) -> bool:
        return self.available and self._player.playbackState() == self._playing_state

    def play(self, x: np.ndarray, sr: int) -> None:
        if not self.available:
            self.failed.emit(f"Audio output is not available: {self._why}")
            return
        x = np.asarray(x, dtype=np.float64)
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 1.0:
            x = x / peak
        self._player.stop()
        self._n += 1
        path = self._dir / f"clip_{self._n}.wav"
        sf.write(str(path), x, int(sr), subtype="PCM_16")
        self._player.setSource(QUrl.fromLocalFile(str(path)))
        self._player.play()

    def stop(self) -> None:
        if self.available:
            self._player.stop()
            self.position.emit(0.0)


# ---------------------------------------------------------------- context -----------

@dataclass
class Context:
    """Handed to every page so they can share the model, player and helpers."""
    model: AudioModel
    player: Player
    whisper: WhisperService
    say: callable = field(default=lambda msg, tone="": None)
    open_audio: callable = field(default=lambda path: None)
    run_job: callable = field(default=None)
    fail: callable = field(default=lambda title, msg: None)
