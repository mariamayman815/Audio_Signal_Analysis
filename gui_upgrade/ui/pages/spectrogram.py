from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QSlider, QSplitter, QVBoxLayout, QWidget

from ..core import stft_pipeline
from ..theme import P
from ..widgets import (Card, PlotCanvas, SliderRow, StatTile, label, style_cbar, tiles_row)
from .base import Page


class SpectrogramPage(Page):
    title = "Spectrogram"
    blurb = ("Cut the signal into short overlapping frames, taper each with a Hann window and "
             "take its FFT. Stacking the frames shows how the spectrum changes over time.")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.s: dict | None = None
        self.t_len = StatTile("Frame length", "samples")
        self.t_hop = StatTile("Hop", "samples")
        self.t_n = StatTile("Frames")
        self.t_ov = StatTile("Overlap", "%")
        self.t_df = StatTile("Bin spacing", "Hz")
        self.content.addLayout(tiles_row(self.t_len, self.t_hop, self.t_n, self.t_ov, self.t_df))

        ctrl = Card(margins=(16, 12, 16, 14))
        row = QHBoxLayout()
        row.setSpacing(24)
        self.frame_ms = SliderRow("Frame length", 5, 100, 25, fmt="{:.0f} ms")
        self.hop_ms = SliderRow("Hop", 1, 50, 10, fmt="{:.0f} ms")
        self.range_db = SliderRow("Dynamic range", 30, 120, 80, fmt="{:.0f} dB")
        self.fmax = SliderRow("Maximum frequency", 1000, 22050, 8000, step=500, fmt="{:,.0f} Hz")
        for w in (self.frame_ms, self.hop_ms, self.range_db, self.fmax):
            row.addWidget(w, 1)
        ctrl.body.addLayout(row)
        self.content.addWidget(ctrl)

        split = QSplitter(Qt.Orientation.Vertical)
        spec_card = Card("Spectrogram")
        self.plot = PlotCanvas()
        spec_card.add(self.plot, 1)
        split.addWidget(spec_card)

        insp = Card("Frame inspector")
        sl = QHBoxLayout()
        self.pos_label = label("", "Mono")
        self.pos_label.setMinimumWidth(190)
        self.pick = QSlider(Qt.Orientation.Horizontal)
        sl.addWidget(self.pick, 1)
        sl.addWidget(self.pos_label)
        insp.body.addLayout(sl)
        self.insp_plot = PlotCanvas(toolbar=False, min_height=190)
        insp.add(self.insp_plot, 1)
        split.addWidget(insp)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 4)
        split.setChildrenCollapsible(False)
        self.content.addWidget(split, 1)

        self.marker = None
        for w in (self.frame_ms, self.hop_ms, self.range_db, self.fmax):
            w.valueChanged.connect(self._params_changed)
        self.pick.valueChanged.connect(self._frame_changed)

    def refresh(self) -> None:
        nyq = self.model.sr / 2
        self.fmax.set_range(1000, max(1000, nyq), min(8000, nyq))
        self._params_changed()

    def _params_changed(self, *_) -> None:
        m = self.model
        frame_ms, hop_ms = self.frame_ms.value(), self.hop_ms.value()
        if hop_ms > frame_ms:
            self.ctx.say("Hop can't be longer than the frame; showing hop = frame.", "warn")
            hop_ms = frame_ms
        try:
            self.s = s = stft_pipeline(m.audio, m.sr, frame_ms, hop_ms)
        except ValueError as err:
            self.s = None
            self.plot.clear(str(err))
            self.insp_plot.clear()
            return
        self.t_len.set(f"{s['frame_len']:,}")
        self.t_hop.set(f"{s['hop']:,}")
        self.t_n.set(f"{len(s['times']):,}")
        self.t_ov.set(f"{100 * (1 - s['hop'] / s['frame_len']):.0f}")
        self.t_df.set(f"{m.sr / s['frame_len']:.1f}")

        db = 20 * np.log10(s["mag"] + 1e-10)
        top = db.max()
        ax = self.plot.axes()
        ax.grid(False)
        im = ax.imshow(db.T, origin="lower", aspect="auto", cmap="magma",
                       vmin=top - self.range_db.value(), vmax=top,
                       extent=[0, m.duration, 0, m.sr / 2], interpolation="nearest")
        style_cbar(self.plot.fig.colorbar(im, ax=ax, pad=0.01), "Magnitude (dB)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_ylim(0, min(self.fmax.value(), m.sr / 2))
        self.marker = ax.axvline(0, color=P["cyan"], lw=1.2, alpha=0.9)
        self.plot.draw()

        self.pick.blockSignals(True)
        self.pick.setRange(0, len(s["times"]) - 1)
        self.pick.setValue(min(self.pick.value(), len(s["times"]) - 1) or len(s["times"]) // 3)
        self.pick.blockSignals(False)
        self._frame_changed()

    def _frame_changed(self, *_) -> None:
        s = self.s
        if s is None:
            return
        i = self.pick.value()
        t = s["times"][i]
        self.pos_label.setText(f"frame {i + 1}/{len(s['times'])}  ·  t = {t:.3f} s")
        if self.marker is not None:
            self.marker.set_xdata([t, t])
            self.plot.draw()

        raw, win = s["frames"][i], np.hanning(s["frame_len"])
        wf = s["windowed"][i]
        n = np.arange(s["frame_len"])
        ax_t, ax_f = self.insp_plot.axes(1, 2, gridspec_kw={"width_ratios": [1.25, 1]})
        ax_t.plot(n, raw, color=P["muted"], lw=0.9, label="Frame")
        ax_t.plot(n, win * np.max(np.abs(raw)), color=P["amber"], lw=0.9, ls="--",
                  label="Hann window (scaled)")
        ax_t.plot(n, wf, color=P["cyan"], lw=1.1, label="Windowed frame")
        ax_t.set_xlabel("Sample in frame")
        ax_t.set_ylabel("Amplitude")
        handles, labels = ax_t.get_legend_handles_labels()
        self.insp_plot.fig.legend(handles, labels, loc="outside upper left", ncols=3, fontsize=8)
        db = 20 * np.log10(s["mag"][i] + 1e-10)
        ax_f.plot(s["freqs"], db, color=P["cyan"], lw=0.9)
        ax_f.fill_between(s["freqs"], db.min(), db, color=P["cyan"], alpha=0.15, linewidth=0)
        ax_f.set_xlim(0, min(self.fmax.value(), self.model.sr / 2))
        ax_f.set_xlabel("Frequency (Hz)")
        ax_f.set_ylabel("dB")
        self.insp_plot.draw()
