from __future__ import annotations

import numpy as np

from ..theme import P
from ..widgets import Card, PlotCanvas, StatTile, draw_wave, label, tiles_row
from .base import Page


class WaveformPage(Page):
    title = "Waveform"
    blurb = ("The raw signal: how often it was sampled, how many samples it holds, "
             "and how long it lasts.")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.t_sr = StatTile("Sample rate", "Hz")
        self.t_n = StatTile("Samples")
        self.t_dur = StatTile("Duration", "s")
        self.t_ch = StatTile("Channels")
        self.t_peak = StatTile("Peak amplitude")
        self.t_rms = StatTile("RMS level")
        self.content.addLayout(tiles_row(self.t_sr, self.t_n, self.t_dur,
                                         self.t_ch, self.t_peak, self.t_rms))
        self.formula = label("", "Mono")
        self.content.addWidget(self.formula)

        card = Card("Audio waveform",
                    "Amplitude against time. Use the zoom and pan tools to look at a few "
                    "milliseconds, or press play to follow the cursor.")
        self.plot = PlotCanvas()
        card.add(self.plot, 1)
        self.content.addWidget(card, 1)

        self.cursor = None
        ctx.player.position.connect(self._on_position)
        ctx.player.playingChanged.connect(self._on_playing)

    def refresh(self) -> None:
        m, x = self.model, self.model.audio
        self.t_sr.set(f"{m.sr:,}")
        self.t_n.set(f"{len(x):,}")
        self.t_dur.set(f"{m.duration:.3f}")
        self.t_ch.set("1 (mono)" if m.channels == 1 else f"{m.channels} → mono mix")
        self.t_peak.set(f"{np.max(np.abs(x)):.3f}")
        self.t_rms.set(f"{np.sqrt(np.mean(np.square(x))):.4f}")
        self.formula.setText(
            f"duration = samples ÷ sample rate = {len(x):,} ÷ {m.sr:,} Hz = {m.duration:.3f} s")

        ax = self.plot.axes()
        draw_wave(ax, x, m.sr, P["cyan"])
        ax.axhline(0, color=P["line2"], lw=0.8)
        ax.set_xlim(0, m.duration)
        lim = max(0.05, float(np.max(np.abs(x))) * 1.1)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        self.cursor = ax.axvline(0, color=P["amber"], lw=1.4, visible=False)
        self.plot.draw()

    def _on_position(self, seconds: float) -> None:
        if self.cursor is not None and self.isVisible():
            self.cursor.set_xdata([seconds, seconds])
            self.cursor.set_visible(seconds > 0)
            self.plot.draw()

    def _on_playing(self, playing: bool) -> None:
        if not playing and self.cursor is not None:
            self.cursor.set_visible(False)
            self.plot.draw()
