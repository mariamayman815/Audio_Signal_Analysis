"""Dark theme: palette, Qt stylesheet and matplotlib style."""
from __future__ import annotations

import tempfile
from pathlib import Path
from string import Template

import matplotlib as mpl
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFontDatabase, QIcon, QPainter,
                           QPalette, QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import QApplication

P = dict(
    bg="#10131A", side="#0B0E14", surface="#171B24", raised="#1E2330",
    hover="#272D3D", line="#262C3B", line2="#343C51", plot="#12161E",
    text="#E6E9F2", muted="#8E97AB", faint="#5B647A",
    accent="#8B7CFF", accent_hi="#A296FF", accent_dim="#2B2756", on_accent="#0F0B26",
    cyan="#58D3E8", amber="#FFB45E", green="#5FD39B", red="#FF6B7B",
)

UI_FONTS = ["Segoe UI Variable Text", "Segoe UI", "Inter", "SF Pro Text",
            "Helvetica Neue", "Noto Sans", "DejaVu Sans", "Arial"]
MONO_FONTS = ["Cascadia Mono", "Consolas", "SF Mono", "Menlo",
              "DejaVu Sans Mono", "Courier New"]


def _first_available(candidates):
    have = set(QFontDatabase.families())
    for name in candidates:
        if name in have:
            return name
    return candidates[-1]


def _icons() -> dict[str, str]:
    """Small arrow / check glyphs for the stylesheet (drawn once, cached on disk)."""
    folder = Path(tempfile.gettempdir()) / "audio_signal_lab_icons"
    folder.mkdir(exist_ok=True)
    out = {}

    def make(name, painter_fn):
        path = folder / f"{name}.png"
        pm = QPixmap(24, 24)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter_fn(p)
        p.end()
        pm.save(str(path))
        out[name] = path.as_posix()

    muted = QColor(P["muted"])

    def tri(up):
        def draw(p):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(muted))
            pts = [QPointF(6, 15), QPointF(18, 15), QPointF(12, 8)] if up else \
                  [QPointF(6, 9), QPointF(18, 9), QPointF(12, 16)]
            p.drawPolygon(QPolygonF(pts))
        return draw

    def check(p):
        pen = QPen(QColor(P["on_accent"]), 3, Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.drawPolyline(QPolygonF([QPointF(5, 12.5), QPointF(10, 17), QPointF(19, 7)]))

    make("down", tri(False))
    make("up", tri(True))
    make("check", check)
    return out


QSS = Template("""
* { font-family: $ui; font-size: 13px; color: $text; }
QMainWindow, QDialog, QMessageBox { background: $bg; }
QWidget#Root, QWidget#Page { background: $bg; }
QToolTip { background: $raised; color: $text; border: 1px solid $line2; padding: 4px 8px; }

QLabel#H1 { font-size: 22px; font-weight: 600; }
QLabel#H2 { font-size: 13px; font-weight: 600; }
QLabel#Brand { font-size: 14px; font-weight: 600; }
QLabel#Muted { color: $muted; }
QLabel#Small { color: $muted; font-size: 12px; }
QLabel#Group { color: $faint; font-size: 12px; padding: 14px 18px 4px 18px; }
QLabel#Mono { font-family: $mono; color: $muted; }
QLabel#TileLabel { color: $muted; font-size: 12px; }
QLabel#TileValue { font-family: $mono; font-size: 20px; font-weight: 600; }
QLabel#TileUnit { color: $faint; font-family: $mono; font-size: 12px; }
QLabel#Chip { background: $raised; border: 1px solid $line2; border-radius: 11px;
              padding: 2px 10px; color: $muted; font-size: 12px; }
QLabel#Chip[tone="ok"]   { color: $green; border-color: #2E5A48; background: #17261F; }
QLabel#Chip[tone="warn"] { color: $amber; border-color: #6A5230; background: #2A2218; }
QLabel#Chip[tone="err"]  { color: $red;   border-color: #6A3039; background: #2A181C; }
QLabel#Chip[tone="info"] { color: $cyan;  border-color: #2A5560; background: #152429; }
QLabel#Banner { background: #2A2218; border: 1px solid #6A5230; border-radius: 8px;
                padding: 10px 14px; color: $amber; }

QFrame#Card { background: $surface; border: 1px solid $line; border-radius: 10px; }
QFrame#Tile { background: $surface; border: 1px solid $line; border-radius: 8px; }
QFrame#Side { background: $side; border-right: 1px solid $line; }
QFrame#TopBar { background: $bg; border-bottom: 1px solid $line; }
QFrame#Rule { background: $line; max-height: 1px; min-height: 1px; border: none; }

QPushButton { background: $raised; border: 1px solid $line2; border-radius: 6px;
              padding: 7px 14px; }
QPushButton:hover { background: $hover; }
QPushButton:pressed { background: $line2; }
QPushButton:disabled { color: $faint; background: $surface; border-color: $line; }
QPushButton:focus { border-color: $accent; }
QPushButton[kind="primary"] { background: $accent; border-color: $accent; color: $on_accent;
                              font-weight: 600; }
QPushButton[kind="primary"]:hover { background: $accent_hi; border-color: $accent_hi; }
QPushButton[kind="primary"]:disabled { background: $accent_dim; border-color: $accent_dim;
                                       color: $faint; }
QPushButton[kind="ghost"] { background: transparent; border-color: transparent; color: $muted; }
QPushButton[kind="ghost"]:hover { background: $raised; color: $text; }
QPushButton[kind="seg"] { padding: 5px 12px; color: $muted; }
QPushButton[kind="seg"]:checked { background: $accent_dim; border-color: $accent; color: $text; }
QPushButton#Nav { text-align: left; padding: 8px 14px 8px 16px; border: none;
                  border-left: 3px solid transparent; border-radius: 0px;
                  background: transparent; color: $muted; }
QPushButton#Nav:hover { background: $raised; color: $text; }
QPushButton#Nav:checked { background: $accent_dim; border-left: 3px solid $accent; color: $text; }

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: $raised; border: 1px solid $line2; border-radius: 6px; padding: 6px 8px;
    selection-background-color: $accent; selection-color: $on_accent; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: $accent; }
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled { color: $faint; background: $surface; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox::down-arrow { image: url($down); width: 12px; height: 12px; }
QComboBox QAbstractItemView { background: $raised; border: 1px solid $line2; outline: none;
    selection-background-color: $accent_dim; selection-color: $text; padding: 4px; }
QSpinBox::up-button, QDoubleSpinBox::up-button { border: none; width: 18px; background: transparent; }
QSpinBox::down-button, QDoubleSpinBox::down-button { border: none; width: 18px; background: transparent; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url($up); width: 10px; height: 10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url($down); width: 10px; height: 10px; }

QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px;
                       border: 1px solid $line2; background: $raised; }
QCheckBox::indicator:checked { background: $accent; border-color: $accent; image: url($check); }

QSlider::groove:horizontal { height: 4px; background: $line2; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 2px; }
QSlider::handle:horizontal { background: $text; width: 14px; height: 14px;
                             margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:hover { background: $accent_hi; }
QSlider::handle:horizontal:disabled { background: $faint; }

QTabWidget::pane { border: none; border-top: 1px solid $line; top: -1px; }
QTabBar { background: transparent; }
QTabBar::tab { background: transparent; color: $muted; padding: 8px 16px;
               border-bottom: 2px solid transparent; margin-right: 4px; }
QTabBar::tab:hover { color: $text; }
QTabBar::tab:selected { color: $text; border-bottom: 2px solid $accent; }

QTableWidget { background: $surface; alternate-background-color: #1A1F29; border: none;
               gridline-color: $line; selection-background-color: $accent_dim;
               selection-color: $text; outline: none; }
QTableWidget::item { padding: 6px 10px; border: none; }
QHeaderView::section { background: $raised; color: $muted; padding: 8px 10px; border: none;
                       border-bottom: 1px solid $line; font-weight: 500; }
QTableCornerButton::section { background: $raised; border: none; }

QTextEdit, QPlainTextEdit, QTextBrowser { background: $raised; border: 1px solid $line2;
    border-radius: 6px; padding: 8px; selection-background-color: $accent;
    selection-color: $on_accent; }

QProgressBar { background: $raised; border: none; border-radius: 3px; max-height: 6px;
               min-height: 6px; text-align: center; color: transparent; }
QProgressBar::chunk { background: $accent; border-radius: 3px; }

QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: $line2; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: $faint; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle:horizontal { background: $line2; border-radius: 5px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

QSplitter::handle { background: transparent; }
QSplitter::handle:vertical { height: 8px; }
QSplitter::handle:horizontal { width: 8px; }

QStatusBar { background: $side; border-top: 1px solid $line; color: $muted; }
QStatusBar::item { border: none; }
QStatusBar QLabel { color: $muted; }

QToolBar { background: transparent; border: none; spacing: 2px; padding: 0; }
QToolButton { background: transparent; border: none; border-radius: 5px; padding: 4px; }
QToolButton:hover { background: $raised; }
QToolButton:checked { background: $accent_dim; }
""")


def apply_theme(app: QApplication) -> dict:
    app.setStyle("Fusion")

    ui = _first_available(UI_FONTS)
    mono = _first_available(MONO_FONTS)

    pal = QPalette()
    c = QColor
    roles = {
        QPalette.ColorRole.Window: P["bg"], QPalette.ColorRole.WindowText: P["text"],
        QPalette.ColorRole.Base: P["raised"], QPalette.ColorRole.AlternateBase: P["surface"],
        QPalette.ColorRole.Text: P["text"], QPalette.ColorRole.Button: P["raised"],
        QPalette.ColorRole.ButtonText: P["text"], QPalette.ColorRole.Highlight: P["accent"],
        QPalette.ColorRole.HighlightedText: P["on_accent"],
        QPalette.ColorRole.ToolTipBase: P["raised"], QPalette.ColorRole.ToolTipText: P["text"],
        QPalette.ColorRole.PlaceholderText: P["faint"], QPalette.ColorRole.Link: P["cyan"],
        QPalette.ColorRole.BrightText: P["text"],
    }
    for role, color in roles.items():
        pal.setColor(role, c(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText,
                 QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, c(P["faint"]))
    app.setPalette(pal)

    icons = _icons()
    app.setStyleSheet(QSS.substitute(
        **P, ui=f'"{ui}"', mono=f'"{mono}"',
        down=icons["down"], up=icons["up"], check=icons["check"]))

    mpl.rcParams.update({
        "figure.facecolor": P["surface"], "savefig.facecolor": P["surface"],
        "axes.facecolor": P["plot"], "axes.edgecolor": P["line2"],
        "axes.labelcolor": P["muted"], "axes.titlecolor": P["text"],
        "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "axes.grid": True, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": P["line"], "grid.linewidth": 0.6,
        "text.color": P["text"], "xtick.color": P["muted"], "ytick.color": P["muted"],
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "font.family": "sans-serif", "font.sans-serif": [ui] + UI_FONTS, "font.size": 9,
        "legend.frameon": False, "legend.labelcolor": P["muted"], "legend.fontsize": 8.5,
        "lines.linewidth": 1.2, "image.cmap": "magma",
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.08, "figure.constrained_layout.w_pad": 0.08,
    })
    return {"ui": ui, "mono": mono}


def app_icon(size: int = 64) -> QPixmap:
    """Five rounded bars, like a tiny waveform."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QBrush(QColor(P["accent_dim"])))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.24, size * 0.24)
    heights = [0.28, 0.55, 0.78, 0.46, 0.22]
    w = size * 0.1
    gap = size * 0.065
    total = 5 * w + 4 * gap
    x = (size - total) / 2
    for i, h in enumerate(heights):
        bh = size * h
        p.setBrush(QBrush(QColor(P["cyan"] if i == 2 else P["accent_hi"])))
        p.drawRoundedRect(QRectF(x, (size - bh) / 2, w, bh), w / 2, w / 2)
        x += w + gap
    p.end()
    return pm


def icon() -> QIcon:
    return QIcon(app_icon(128))
