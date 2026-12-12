from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QCheckBox, QHBoxLayout
from scipy.signal import find_peaks

from src.frequency_analysis import analyze_frequency

from ..theme import P
from ..widgets import Card, PlotCanvas, Segmented, SliderRow, StatTile, label, tiles_row
from .base import Page


class SpectrumPage(Page):
    title = "Frequency spectrum"
    blurb = ("The Fourier transform moves the signal from time to frequency, "
             "showing which pitches carry the energy.")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.t_peak = StatTile("Dominant frequency", "Hz")
        self.t_cent = StatTile("Spectral centroid", "Hz")
        self.t_res = StatTile("Frequency resolution", "Hz")
        self.t_nyq = StatTile("Nyquist limit", "Hz")
        self.content.addLayout(tiles_row(self.t_peak, self.t_cent, self.t_res, self.t_nyq))

        body = QHBoxLayout()
        body.setSpacing(12)
        self.content.addLayout(body, 1)

        side = Card("Display")
        side.setFixedWidth(260)
        side.add(label("Scale", "Muted"))
        self.scale = Segmented(["Linear", "Decibels"], 1)
        side.add(self.scale)
        self.fmax = SliderRow("Maximum frequency", 500, 8000, 8000, step=100, fmt="{:,.0f} Hz")
        side.add(self.fmax)
        self.hann = QCheckBox("Apply Hann window")
        self.hann.setToolTip("Tapers the signal edges to reduce spectral leakage.")
        side.add(self.hann)
        side.add(label("Strongest peaks", "H2"))
        self.peaks = label("", "Mono", wrap=True)
        side.add(self.peaks)
        side.body.addStretch()
        body.addWidget(side)

        card = Card("Magnitude spectrum")
        self.plot = PlotCanvas()
        card.add(self.plot, 1)
        body.addWidget(card, 1)

        self.scale.changed.connect(lambda _: self.draw())
        self.fmax.valueChanged.connect(lambda _: self.draw())
        self.hann.toggled.connect(lambda _: self.draw())
        self._freqs = self._mag = None

    def refresh(self) -> None:
        nyq = self.model.sr / 2
        self.fmax.set_range(500, nyq, min(8000, nyq))
        self.draw()

    def draw(self) -> None:
        m = self.model
        x = np.asarray(m.audio, dtype=np.float64)
        if self.hann.isChecked():
            x = x * np.hanning(len(x))
        freqs, mag = analyze_frequency(x, m.sr)
        mag = np.asarray(mag)
        df = freqs[1] - freqs[0]

        k = int(np.argmax(mag[1:])) + 1
        self.t_peak.set(f"{freqs[k]:,.1f}")
        self.t_cent.set(f"{np.sum(freqs * mag) / max(np.sum(mag), 1e-12):,.0f}")
        self.t_res.set(f"{df:.2f}")
        self.t_nyq.set(f"{m.sr / 2:,.0f}")

        idx, _ = find_peaks(mag, height=mag.max() * 0.08, distance=max(1, int(40 / df)))
        top = idx[np.argsort(mag[idx])[::-1][:6]]
        self.peaks.setText("\n".join(f"{freqs[i]:>8,.1f} Hz   {mag[i]:.4f}" for i in top)
                           or "No clear peaks")

        db = self.scale.index() == 1
        y = 20 * np.log10(mag + 1e-10) if db else mag
        ax = self.plot.axes()
        ax.fill_between(freqs, y.min() if not db else y.max() - 90, y,
                        color=P["cyan"], alpha=0.18, linewidth=0)
        ax.plot(freqs, y, color=P["cyan"], lw=0.8)
        ax.set_xlim(0, self.fmax.value())
        if db:
            ax.set_ylim(y.max() - 90, y.max() + 5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)" if db else "Magnitude")
        for i in top[:3]:
            if freqs[i] <= self.fmax.value():
                ax.plot(freqs[i], y[i], "o", color=P["amber"], ms=4)
        self.plot.draw()
