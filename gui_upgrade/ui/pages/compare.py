from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QStackedWidget, QWidget)

from ..core import (AUDIO_FILTER, TARGET_SR, add_noise, dataset_audio_path, mel_pipeline,
                    read_audio, read_metadata, to_16k)
from src.resampling import resample_audio

from ..theme import P
from ..widgets import (Card, PlotCanvas, Segmented, SliderRow, StatTile, button, label,
                       style_cbar, tiles_row)
from .base import Page

MODES = ["Two recordings", "Effect of noise", "Resampling"]
RATES = [8000, 11025, 16000, 22050, 32000]


class ComparePage(Page):
    title = "Compare features"
    blurb = ("Put two MFCC sets side by side: different recordings or speakers, a clean signal "
             "against a noisy one, or the original sample rate against a resampled copy.")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.b_audio = self.b_sr = None
        self.noisy = None
        self._timer = QTimer(self, singleShot=True, interval=150)
        self._timer.timeout.connect(self.compute)

        ctrl = Card(margins=(16, 12, 16, 14))
        self.mode = Segmented(MODES)
        ctrl.add(self.mode)
        self.opts = QStackedWidget()

        # mode 0: second recording
        w0 = QWidget()
        r0 = QHBoxLayout(w0)
        r0.setContentsMargins(0, 4, 0, 0)
        r0.addWidget(label("Compare the open file with", "Muted"))
        self.other = QComboBox()
        self.other.setMinimumWidth(260)
        self.browse = button("Browse…")
        r0.addWidget(self.other)
        r0.addWidget(self.browse)
        r0.addStretch()
        self.opts.addWidget(w0)

        # mode 1: noise
        w1 = QWidget()
        r1 = QHBoxLayout(w1)
        r1.setContentsMargins(0, 4, 0, 0)
        self.snr = SliderRow("Signal-to-noise ratio", -5, 40, 10, fmt="{:.0f} dB")
        self.snr.setFixedWidth(320)
        self.play_noisy = button("Play noisy version")
        r1.addWidget(self.snr)
        r1.addSpacing(16)
        r1.addWidget(self.play_noisy, 0)
        r1.addStretch()
        self.opts.addWidget(w1)

        # mode 2: resampling
        w2 = QWidget()
        r2 = QHBoxLayout(w2)
        r2.setContentsMargins(0, 4, 0, 0)
        r2.addWidget(label("Resample to", "Muted"))
        self.rate = QComboBox()
        for r in RATES:
            self.rate.addItem(f"{r:,} Hz", r)
        self.rate.setCurrentIndex(RATES.index(16000))
        r2.addWidget(self.rate)
        self.rate_info = label("", "Small")
        r2.addWidget(self.rate_info)
        r2.addStretch()
        self.opts.addWidget(w2)
        ctrl.add(self.opts)
        self.content.addWidget(ctrl)

        self.t_mean = StatTile("Mean |Δ MFCC|")
        self.t_max = StatTile("Max |Δ MFCC|")
        self.t_cos = StatTile("Similarity", "cosine")
        self.t_frames = StatTile("Frames", "A / B")
        self.content.addLayout(tiles_row(self.t_mean, self.t_max, self.t_cos, self.t_frames))

        card = Card(margins=(12, 8, 12, 12))
        self.plot = PlotCanvas()
        card.add(self.plot, 1)
        self.content.addWidget(card, 1)
        self.note = label("", "Small", wrap=True)
        self.content.addWidget(self.note)

        self.mode.changed.connect(self._mode_changed)
        self.other.currentIndexChanged.connect(lambda _: self._timer.start())
        self.browse.clicked.connect(self._browse)
        self.snr.valueChanged.connect(lambda _: self._timer.start())
        self.rate.currentIndexChanged.connect(lambda _: self._timer.start())
        self.play_noisy.clicked.connect(self._play_noisy)

    # ---- plumbing
    def refresh(self) -> None:
        self.other.blockSignals(True)
        self.other.clear()
        for row in read_metadata():
            p = dataset_audio_path(row["audio_file"])
            if p.exists():
                self.other.addItem(f"{row['audio_file']} · {row['transcript']}", str(p))
        for i in range(self.other.count()):          # pick the first one that isn't the open file
            if Path(self.other.itemData(i)).name != self.model.name:
                self.other.setCurrentIndex(i)
                break
        self.other.blockSignals(False)
        self.compute()

    def _mode_changed(self, i: int) -> None:
        self.opts.setCurrentIndex(i)
        self.compute()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose a recording to compare", "", AUDIO_FILTER)
        if path:
            self.other.insertItem(0, Path(path).name, path)
            self.other.setCurrentIndex(0)

    def _play_noisy(self) -> None:
        if self.noisy is not None:
            self.ctx.player.play(self.noisy, self.model.sr)

    # ---- computation
    def compute(self) -> None:
        m = self.model
        if not m.has_audio:
            return
        mode = self.mode.index()
        try:
            if mode == 0:
                path = self.other.currentData()
                if not path:
                    self.plot.clear("Add recordings to dataset/audio or use Browse…")
                    return
                audio, sr, _ = read_audio(path)
                a = mel_pipeline(m.audio16(), TARGET_SR)["mfcc"]
                b = mel_pipeline(to_16k(audio, sr), TARGET_SR)["mfcc"]
                names = (m.name, Path(path).name)
                note = ("Different recordings have different lengths, so frame-wise differences "
                        "use the first frames both share.")
            elif mode == 1:
                self.noisy = add_noise(np.asarray(m.audio, dtype=np.float64), self.snr.value())
                a = mel_pipeline(m.audio16(), TARGET_SR)["mfcc"]
                b = mel_pipeline(to_16k(self.noisy, m.sr), TARGET_SR)["mfcc"]
                names = ("Clean", f"Noisy ({self.snr.value():.0f} dB SNR)")
                note = ("Noise lifts the low-energy coefficients most; compare the heatmaps and "
                        "the per-coefficient bars.")
            else:
                target = int(self.rate.currentData())
                a = mel_pipeline(np.asarray(m.audio, dtype=np.float64), m.sr)["mfcc"]
                res = resample_audio(np.asarray(m.audio, dtype=np.float64), m.sr, target)
                b = mel_pipeline(res, target)["mfcc"]
                names = (f"Original {m.sr:,} Hz", f"Resampled {target:,} Hz")
                self.rate_info.setText(f"{len(m.audio):,} → {len(res):,} samples")
                note = ("The mel filters always span 0 Hz to Nyquist, so a different sample rate "
                        "moves every filter. That is why the project resamples everything to "
                        "16 kHz before extracting features.")
        except Exception as err:  # noqa: BLE001
            self.plot.clear(str(err))
            self.ctx.say(str(err), "err")
            return
        self.note.setText(note)
        self.draw(a, b, names)

    def draw(self, a: np.ndarray, b: np.ndarray, names: tuple[str, str]) -> None:
        n = min(len(a), len(b))
        diff = np.abs(a[:n] - b[:n])
        ma, mb = a.mean(axis=0), b.mean(axis=0)
        cos = float(ma @ mb / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-12))
        self.t_mean.set(f"{diff.mean():.3f}")
        self.t_max.set(f"{diff.max():.3f}")
        self.t_cos.set(f"{cos:.4f}")
        self.t_frames.set(f"{len(a)} / {len(b)}")

        gs = self.plot.gridspec(2, 2, width_ratios=[1.5, 1])
        fig = self.plot.fig
        ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
        ax_m = fig.add_subplot(gs[:, 1])
        lo, hi = float(min(a.min(), b.min())), float(max(a.max(), b.max()))
        im = None
        for ax, feat, name in ((ax_a, a, names[0]), (ax_b, b, names[1])):
            ax.grid(False)
            im = ax.imshow(feat.T, origin="lower", aspect="auto", cmap="magma", vmin=lo, vmax=hi,
                           interpolation="nearest")
            ax.set_title(name)
            ax.set_ylabel("MFCC index")
        ax_a.set_xticklabels([])
        ax_b.set_xlabel("Frame")
        style_cbar(fig.colorbar(im, ax=[ax_a, ax_b], pad=0.01), "Value")

        k = np.arange(len(ma))
        ax_m.bar(k - 0.2, ma, 0.4, color=P["cyan"], label=names[0])
        ax_m.bar(k + 0.2, mb, 0.4, color=P["amber"], label=names[1])
        ax_m.axhline(0, color=P["line2"], lw=0.8)
        ax_m.set_title("Mean value per coefficient")
        ax_m.set_xlabel("MFCC index")
        ax_m.set_xticks(k)
        ax_m.legend(fontsize=8, loc="lower right")
        self.plot.draw()
