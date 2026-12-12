from __future__ import annotations

import matplotlib as mpl
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QSpinBox, QTabWidget

from src.mel_spectrogram import hz_to_mel, mel_to_hz

from ..core import TARGET_SR, mel_pipeline
from ..theme import P
from ..widgets import Card, PlotCanvas, StatTile, label, style_cbar, tiles_row
from .base import Page


class MelMfccPage(Page):
    title = "Mel & MFCC"
    blurb = ("Speech features. Triangular mel filters group the spectrum the way hearing does, "
             "and a DCT of the log energies gives the MFCCs that feed recognisers. "
             "Computed at 16 kHz, like the project's feature extraction.")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.t_rate = StatTile("Analysis rate", "Hz")
        self.t_frames = StatTile("Frames")
        self.t_mel = StatTile("Mel matrix", "frames × filters")
        self.t_mfcc = StatTile("MFCC matrix", "frames × coeffs")
        self.content.addLayout(tiles_row(self.t_rate, self.t_frames, self.t_mel, self.t_mfcc))

        ctrl = Card(margins=(16, 12, 16, 12))
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(label("Mel filters", "Muted"))
        self.n_mels = QSpinBox()
        self.n_mels.setRange(8, 48)
        self.n_mels.setValue(26)
        self.n_mels.setToolTip("Above ~40 filters the lowest ones fall between FFT bins "
                               "at this frame length.")
        row.addWidget(self.n_mels)
        row.addSpacing(18)
        row.addWidget(label("MFCC coefficients", "Muted"))
        self.n_mfcc = QSpinBox()
        self.n_mfcc.setRange(2, 48)
        self.n_mfcc.setValue(13)
        row.addWidget(self.n_mfcc)
        row.addStretch()
        ctrl.body.addLayout(row)
        self.content.addWidget(ctrl)

        card = Card(margins=(12, 8, 12, 12))
        self.tabs = QTabWidget()
        self.p_bank, self.p_mel, self.p_mfcc = PlotCanvas(), PlotCanvas(), PlotCanvas()
        self.tabs.addTab(self.p_bank, "Mel scale and filter bank")
        self.tabs.addTab(self.p_mel, "Log-mel spectrogram")
        self.tabs.addTab(self.p_mfcc, "MFCC")
        card.add(self.tabs, 1)
        self.content.addWidget(card, 1)

        self._timer = QTimer(self, singleShot=True, interval=150)
        self._timer.timeout.connect(self.compute)
        self.n_mels.valueChanged.connect(self._changed)
        self.n_mfcc.valueChanged.connect(self._changed)

    def refresh(self) -> None:
        self.compute()

    def _changed(self, *_) -> None:
        self.n_mfcc.setMaximum(self.n_mels.value())
        self._timer.start()

    def compute(self) -> None:
        if not self.model.has_audio:
            return
        try:
            r = mel_pipeline(self.model.audio16(), TARGET_SR, self.n_mels.value(),
                             self.n_mfcc.value())
        except ValueError as err:
            for p in (self.p_bank, self.p_mel, self.p_mfcc):
                p.clear(str(err))
            return
        s = r["stft"]
        dur = len(self.model.audio16()) / TARGET_SR
        self.t_rate.set(f"{TARGET_SR:,}")
        self.t_frames.set(f"{len(s['times']):,}")
        self.t_mel.set(f"{r['log_mel'].shape[0]} × {r['log_mel'].shape[1]}")
        self.t_mfcc.set(f"{r['mfcc'].shape[0]} × {r['mfcc'].shape[1]}")

        # ---- mel scale + filters
        n_mels = self.n_mels.value()
        ax_s, ax_b = self.p_bank.axes(1, 2, gridspec_kw={"width_ratios": [1, 2]})
        hz = np.linspace(0, TARGET_SR / 2, 400)
        ax_s.plot(hz, hz_to_mel(hz), color=P["cyan"], lw=1.4)
        centres = mel_to_hz(np.linspace(0, hz_to_mel(TARGET_SR / 2), n_mels + 2))[1:-1]
        ax_s.plot(centres, hz_to_mel(centres), "o", color=P["amber"], ms=3.5)
        ax_s.set_title("Hz to mel")
        ax_s.set_xlabel("Frequency (Hz)")
        ax_s.set_ylabel("Mel")
        freqs = np.fft.rfftfreq(s["frame_len"], 1 / TARGET_SR)
        colors = mpl.colormaps["cool"](np.linspace(0, 1, n_mels))
        for row, c in zip(r["bank"], colors):
            ax_b.fill_between(freqs, row, color=c, alpha=0.18, linewidth=0)
            ax_b.plot(freqs, row, color=c, lw=0.9)
        ax_b.set_title(f"{n_mels} triangular filters")
        ax_b.set_xlabel("Frequency (Hz)")
        ax_b.set_ylabel("Weight")
        ax_b.set_xlim(0, TARGET_SR / 2)
        self.p_bank.draw()

        # ---- log mel
        ax = self.p_mel.axes()
        ax.grid(False)
        im = ax.imshow(r["log_mel"].T, origin="lower", aspect="auto", cmap="magma",
                       extent=[0, dur, 0, n_mels], interpolation="nearest")
        style_cbar(self.p_mel.fig.colorbar(im, ax=ax, pad=0.01), "Log energy")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Mel filter")
        self.p_mel.draw()

        # ---- MFCC
        ax = self.p_mfcc.axes()
        ax.grid(False)
        nc = r["mfcc"].shape[1]
        im = ax.imshow(r["mfcc"].T, origin="lower", aspect="auto", cmap="magma",
                       extent=[0, dur, -0.5, nc - 0.5], interpolation="nearest")
        style_cbar(self.p_mfcc.fig.colorbar(im, ax=ax, pad=0.01), "Coefficient value")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("MFCC index")
        ax.set_yticks(range(0, nc, 2))
        self.p_mfcc.draw()
