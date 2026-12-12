from __future__ import annotations

from fractions import Fraction

import numpy as np
import soundfile as sf
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLineEdit,
                               QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from src.filtering import fir_filter
from src.frequency_analysis import analyze_frequency
from src.signal_operations import advance_signal, convolve_signals, delay_signal

from ..core import PROCESSED_DIR, add_noise
from ..theme import P
from ..widgets import (Card, Chip, PlotCanvas, SliderRow, StatTile, button, draw_wave, label,
                       tiles_row)
from .base import Page

KINDS = ["Moving average", "Low-pass (windowed sinc)", "High-pass (windowed sinc)",
         "Custom coefficients"]


def design(kind: int, taps: int, cutoff: float, sr: int) -> np.ndarray:
    if kind == 0:
        return np.full(taps, 1.0 / taps)
    taps |= 1                                   # odd length keeps the filter symmetric
    n = np.arange(taps) - (taps - 1) / 2
    fc = cutoff / sr
    h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(taps)
    h /= h.sum()
    if kind == 2:
        h = -h
        h[(taps - 1) // 2] += 1.0
    return h


def parse_coefficients(text: str) -> np.ndarray:
    parts = [p for p in text.replace(";", ",").replace("\n", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("Enter at least one coefficient")
    try:
        return np.array([float(Fraction(p.strip())) for p in parts])
    except (ValueError, ZeroDivisionError):
        raise ValueError("Use numbers or fractions separated by commas, e.g. 0.25, 0.5, 0.25") from None


class FilterLabPage(Page):
    title = "Filter lab"
    blurb = ("Shape the signal with an FIR filter, shift it in time, or convolve it with your own "
             "impulse response. Everything updates as you change a control.")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.processed: np.ndarray | None = None
        self.input: np.ndarray | None = None
        self.h = np.array([1.0])
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.compute)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.content.addLayout(body, 1)

        # ---- controls
        side = Card("Controls")
        side.setFixedWidth(300)
        side.add(label("Filter", "Muted"))
        self.kind = QComboBox()
        self.kind.addItems(KINDS)
        side.add(self.kind)
        self.taps = SliderRow("Taps (filter length)", 1, 101, 5, fmt="{:.0f}")
        side.add(self.taps)
        self.cutoff = SliderRow("Cutoff frequency", 100, 8000, 3000, step=50, fmt="{:,.0f} Hz")
        side.add(self.cutoff)
        self.custom = QLineEdit("1/5, 1/5, 1/5, 1/5, 1/5")
        self.custom.setPlaceholderText("0.25, 0.5, 0.25   (fractions are fine)")
        side.add(self.custom)
        self.keep = QCheckBox("Keep original length")
        self.keep.setChecked(True)
        self.keep.setToolTip("On: fir_filter (output as long as the input).\n"
                             "Off: full convolution (input length + filter length − 1).")
        side.add(self.keep)

        side.add(label("Time shift", "Muted"))
        shift = QHBoxLayout()
        self.shift_mode = QComboBox()
        self.shift_mode.addItems(["None", "Delay", "Advance"])
        self.shift_n = QSpinBox()
        self.shift_n.setRange(0, 200000)
        self.shift_n.setSingleStep(100)
        self.shift_n.setSuffix(" samples")
        shift.addWidget(self.shift_mode, 1)
        shift.addWidget(self.shift_n, 1)
        side.body.addLayout(shift)
        self.shift_ms = label("", "Small")
        side.add(self.shift_ms)

        side.add(label("Noise reduction test", "Muted"))
        self.noise = QCheckBox("Add white noise to the input")
        side.add(self.noise)
        self.snr = SliderRow("Signal-to-noise ratio", 0, 40, 12, fmt="{:.0f} dB")
        side.add(self.snr)
        self.error = Chip("", "err")
        self.error.hide()
        side.add(self.error)
        side.body.addStretch()

        btns = QHBoxLayout()
        self.b_orig = button("Play input")
        self.b_proc = button("Play output", "primary")
        btns.addWidget(self.b_orig)
        btns.addWidget(self.b_proc)
        side.body.addLayout(btns)
        self.b_save = button("Save as WAV…")
        side.add(self.b_save)
        body.addWidget(side)

        # ---- results
        right = QVBoxLayout()
        right.setSpacing(12)
        self.t_in = StatTile("Input samples")
        self.t_out = StatTile("Output samples")
        self.t_len = StatTile("Output duration", "s")
        self.t_rms = StatTile("Level change", "dB")
        right.addLayout(tiles_row(self.t_in, self.t_out, self.t_len, self.t_rms))
        card = Card(margins=(12, 8, 12, 12))
        self.tabs = QTabWidget()
        self.p_wave, self.p_spec, self.p_resp = PlotCanvas(), PlotCanvas(), PlotCanvas()
        self.tabs.addTab(self.p_wave, "Waveform")
        self.tabs.addTab(self.p_spec, "Spectrum")
        self.tabs.addTab(self.p_resp, "Filter response")
        card.add(self.tabs, 1)
        right.addWidget(card, 1)
        body.addLayout(right, 1)

        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.shift_mode.currentIndexChanged.connect(self._controls_changed)
        for w in (self.taps, self.cutoff, self.snr):
            w.valueChanged.connect(lambda _: self._timer.start())
        self.shift_n.valueChanged.connect(self._controls_changed)
        self.custom.textChanged.connect(lambda _: self._timer.start())
        self.keep.toggled.connect(lambda _: self._timer.start())
        self.noise.toggled.connect(self._controls_changed)
        self.b_orig.clicked.connect(self._play_input)
        self.b_proc.clicked.connect(self._play_output)
        self.b_save.clicked.connect(self._save)

    # ---- control logic
    def refresh(self) -> None:
        nyq = self.model.sr / 2
        self.cutoff.set_range(100, nyq - 100, min(3000, nyq / 2))
        self._kind_changed()

    def _kind_changed(self, *_) -> None:
        k = self.kind.currentIndex()
        if k == 0:
            self.taps.set_range(1, 101, 5)
        elif k in (1, 2):
            self.taps.set_range(11, 301, 101)
        self._controls_changed()

    def _controls_changed(self, *_) -> None:
        k = self.kind.currentIndex()
        self.taps.setVisible(k < 3)
        self.cutoff.setVisible(k in (1, 2))
        self.custom.setVisible(k == 3)
        self.shift_n.setEnabled(self.shift_mode.currentIndex() > 0)
        sr = self.model.sr or 1
        self.shift_ms.setText(f"= {self.shift_n.value() / sr * 1000:,.1f} ms at {sr:,} Hz")
        self.snr.setVisible(self.noise.isChecked())
        self._timer.start()

    def compute(self) -> None:
        if not self.model.has_audio:
            return
        m = self.model
        try:
            x = np.asarray(m.audio, dtype=np.float64)
            if self.noise.isChecked():
                x = add_noise(x, self.snr.value())
            k = self.kind.currentIndex()
            h = parse_coefficients(self.custom.text()) if k == 3 else \
                design(k, int(self.taps.value()), self.cutoff.value(), m.sr)
            y = x
            n = self.shift_n.value()
            if self.shift_mode.currentIndex() == 1:
                y = delay_signal(y, n)
            elif self.shift_mode.currentIndex() == 2:
                if n >= len(y):
                    raise ValueError("Cannot advance by more than the signal length")
                y = advance_signal(y, n)
            y = fir_filter(y, h) if self.keep.isChecked() else convolve_signals(y, h)
        except Exception as err:  # noqa: BLE001
            self.error.setText(str(err))
            self.error.show()
            return
        self.error.hide()
        self.input, self.processed, self.h = x, y, h

        self.t_in.set(f"{len(x):,}")
        self.t_out.set(f"{len(y):,}")
        self.t_len.set(f"{len(y) / m.sr:.3f}")
        rms = lambda s: np.sqrt(np.mean(np.square(s))) + 1e-12  # noqa: E731
        self.t_rms.set(f"{20 * np.log10(rms(y) / rms(x)):+.1f}")
        self.draw()

    # ---- plots
    def draw(self) -> None:
        m, x, y, h = self.model, self.input, self.processed, self.h
        ax = self.p_wave.axes()
        draw_wave(ax, x, m.sr, P["cyan"], "Input")
        draw_wave(ax, y, m.sr, P["amber"], "Output", alpha=0.95)
        ax.axhline(0, color=P["line2"], lw=0.8)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right", ncols=2)
        self.p_wave.draw()

        ax = self.p_spec.axes()
        for sig, color, name in ((x, P["cyan"], "Input"), (y, P["amber"], "Output")):
            f, mag = analyze_frequency(sig, m.sr)
            db = 20 * np.log10(mag + 1e-10)
            ax.plot(f, db, color=color, lw=0.8, label=name, alpha=0.9)
        top = ax.get_ylim()[1]
        ax.set_ylim(top - 100, top)
        ax.set_xlim(0, m.sr / 2)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.legend(loc="upper right", ncols=2)
        self.p_spec.draw()

        ax_h, ax_f = self.p_resp.axes(1, 2)
        markers, stems, base = ax_h.stem(np.arange(len(h)), h, basefmt=" ")
        markers.set_color(P["accent_hi"])
        markers.set_markersize(3)
        stems.set_color(P["accent"])
        stems.set_linewidth(0.9)
        ax_h.axhline(0, color=P["line2"], lw=0.8)
        ax_h.set_title("Impulse response")
        ax_h.set_xlabel("Tap index")
        ax_h.set_ylabel("Coefficient")
        resp = np.abs(np.fft.rfft(h, 8192))
        freq = np.fft.rfftfreq(8192, 1 / m.sr)
        ax_f.plot(freq, 20 * np.log10(resp + 1e-6), color=P["amber"], lw=1.2)
        ax_f.set_ylim(-80, 6)
        ax_f.set_xlim(0, m.sr / 2)
        ax_f.set_title("Frequency response")
        ax_f.set_xlabel("Frequency (Hz)")
        ax_f.set_ylabel("Gain (dB)")
        self.p_resp.draw()

    # ---- actions
    def _play_input(self) -> None:
        if self.input is not None:
            self.ctx.player.play(self.input, self.model.sr)

    def _play_output(self) -> None:
        if self.processed is not None:
            self.ctx.player.play(self.processed, self.model.sr)

    def _save(self) -> None:
        if self.processed is None:
            return
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save processed audio", str(PROCESSED_DIR / "filtered_sample.wav"),
            "WAV (*.wav)")
        if not path:
            return
        y = self.processed
        peak = float(np.max(np.abs(y)))
        sf.write(path, y / peak if peak > 1 else y, self.model.sr, subtype="PCM_16")
        self.ctx.say(f"Saved {path}", "ok")
