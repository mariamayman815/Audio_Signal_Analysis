"""Reusable widgets: cards, stat tiles, segmented control, sliders, matplotlib canvas."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QSlider, QVBoxLayout, QWidget)

from .theme import P


def repolish(w: QWidget) -> None:
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def button(text: str, kind: str | None = None, tip: str = "") -> QPushButton:
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


def label(text: str = "", name: str | None = None, wrap: bool = False) -> QLabel:
    lb = QLabel(text)
    if name:
        lb.setObjectName(name)
    lb.setWordWrap(wrap)
    return lb


class Chip(QLabel):
    def __init__(self, text: str = "", tone: str = "") -> None:
        super().__init__(text)
        self.setObjectName("Chip")
        self.set_tone(tone)

    def set_tone(self, tone: str) -> None:
        self.setProperty("tone", tone)
        repolish(self)


class Card(QFrame):
    """Rounded surface with an optional title/subtitle. Put content in `.body`."""

    def __init__(self, title: str = "", subtitle: str = "", margins=(16, 14, 16, 16)) -> None:
        super().__init__()
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(10)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        if title:
            row = QHBoxLayout()
            row.addWidget(label(title, "H2"))
            row.addStretch()
            row.addLayout(self.actions)
            self.body.addLayout(row)
            if subtitle:
                self.body.addWidget(label(subtitle, "Muted", wrap=True))

    def add(self, w, stretch: int = 0):
        self.body.addWidget(w, stretch)
        return w


class StatTile(QFrame):
    def __init__(self, name: str, unit: str = "") -> None:
        super().__init__()
        self.setObjectName("Tile")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 11)
        lay.setSpacing(2)
        lay.addWidget(label(name, "TileLabel"))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.value = label("–", "TileValue")
        self.unit = label(unit, "TileUnit")
        row.addWidget(self.value)
        row.addWidget(self.unit, 0, Qt.AlignmentFlag.AlignBottom)
        row.addStretch()
        lay.addLayout(row)

    def set(self, value: str, unit: str | None = None) -> None:
        self.value.setText(value)
        if unit is not None:
            self.unit.setText(unit)


def tiles_row(*tiles: StatTile) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(10)
    for t in tiles:
        row.addWidget(t, 1)
    return row


class Segmented(QWidget):
    changed = Signal(int)

    def __init__(self, labels: list[str], current: int = 0) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        for i, text in enumerate(labels):
            b = button(text, "seg")
            b.setCheckable(True)
            self.group.addButton(b, i)
            lay.addWidget(b)
        lay.addStretch()
        self.group.button(current).setChecked(True)
        self.group.idClicked.connect(self.changed)

    def index(self) -> int:
        return self.group.checkedId()

    def set_index(self, i: int) -> None:
        self.group.button(i).setChecked(True)


class SliderRow(QWidget):
    """Label + live value on the first line, slider on the second."""
    valueChanged = Signal(float)

    def __init__(self, text: str, lo: float, hi: float, value: float, step: float = 1,
                 fmt: str = "{:g}") -> None:
        super().__init__()
        self._step, self._fmt = step, fmt
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        self.caption = label(text, "Muted")
        self.readout = label("", "Mono")
        top.addWidget(self.caption)
        top.addStretch()
        top.addWidget(self.readout)
        lay.addLayout(top)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        lay.addWidget(self.slider)
        self.set_range(lo, hi, value)
        self.slider.valueChanged.connect(self._moved)

    def set_range(self, lo: float, hi: float, value: float | None = None) -> None:
        self.slider.blockSignals(True)
        self.slider.setRange(int(round(lo / self._step)), int(round(hi / self._step)))
        if value is not None:
            self.slider.setValue(int(round(value / self._step)))
        self.slider.blockSignals(False)
        self._update_readout()

    def value(self) -> float:
        return self.slider.value() * self._step

    def set_value(self, v: float) -> None:
        self.slider.setValue(int(round(v / self._step)))

    def _update_readout(self) -> None:
        self.readout.setText(self._fmt.format(self.value()))

    def _moved(self) -> None:
        self._update_readout()
        self.valueChanged.emit(self.value())


class PageHeader(QWidget):
    def __init__(self, title: str, blurb: str) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(label(title, "H1"))
        if blurb:
            lay.addWidget(label(blurb, "Muted", wrap=True))


class _Toolbar(NavigationToolbar2QT):
    toolitems = [t for t in NavigationToolbar2QT.toolitems
                 if t[0] in ("Home", "Back", "Forward", "Pan", "Zoom", "Save")]


class PlotCanvas(QWidget):
    """Matplotlib figure in a Qt widget with a slim pan/zoom/save toolbar."""

    def __init__(self, toolbar: bool = True, min_height: int = 140) -> None:
        super().__init__()
        self.fig = Figure(dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(min_height)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.toolbar = None
        if toolbar:
            self.toolbar = _Toolbar(self.canvas, self)
            self.toolbar.setIconSize(QSize(17, 17))
            lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)

    def axes(self, nrows: int = 1, ncols: int = 1, **kw):
        self.fig.clear()
        return self.fig.subplots(nrows, ncols, **kw)

    def gridspec(self, nrows: int, ncols: int, **kw):
        self.fig.clear()
        return self.fig.add_gridspec(nrows, ncols, **kw)

    def draw(self) -> None:
        self.canvas.draw_idle()

    def clear(self, message: str = "") -> None:
        self.fig.clear()
        if message:
            self.fig.text(0.5, 0.5, message, ha="center", va="center", color=P["faint"])
        self.canvas.draw_idle()


# ---- plotting helpers ------------------------------------------------------------

def envelope(x: np.ndarray, bins: int = 6000):
    """Min/max envelope so long signals stay fast to draw."""
    n = len(x)
    if n <= bins * 2:
        return np.arange(n), x, x
    edges = np.linspace(0, n, bins + 1, dtype=int)
    lo = np.array([x[a:b].min() for a, b in zip(edges[:-1], edges[1:])])
    hi = np.array([x[a:b].max() for a, b in zip(edges[:-1], edges[1:])])
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, lo, hi


def draw_wave(ax, x: np.ndarray, sr: int, color: str, name: str | None = None,
              alpha: float = 0.9) -> None:
    idx, lo, hi = envelope(np.asarray(x))
    t = idx / sr
    ax.fill_between(t, lo, hi, color=color, alpha=0.22, linewidth=0)
    ax.plot(t, hi, color=color, lw=0.7, alpha=alpha, label=name)
    ax.plot(t, lo, color=color, lw=0.7, alpha=alpha)


def style_cbar(cb, text: str) -> None:
    cb.set_label(text, color=P["muted"], fontsize=8.5)
    cb.outline.set_edgecolor(P["line2"])
    cb.ax.tick_params(colors=P["muted"], labelsize=8)
