from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from .core import (AUDIO_FILTER, DATASET_DIR, ROOT, AudioModel, Context, Job, Player,
                   WhisperService)
from .pages import (ComparePage, DatasetPage, FilterLabPage, MelMfccPage, RecognitionPage,
                    SpectrogramPage, SpectrumPage, WaveformPage)
from .theme import P, app_icon, icon
from .widgets import Chip, button, label

NAV = [
    ("Signal", [("Waveform", WaveformPage), ("Spectrum", SpectrumPage),
                ("Filter lab", FilterLabPage), ("Spectrogram", SpectrogramPage)]),
    ("Speech", [("Mel & MFCC", MelMfccPage), ("Compare", ComparePage),
                ("Recognition", RecognitionPage)]),
    ("Data", [("Dataset", DatasetPage)]),
]
TONES = {"ok": P["green"], "warn": P["amber"], "err": P["red"], "info": P["cyan"], "": P["muted"]}


class EmptyState(QWidget):
    def __init__(self, on_open) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(10)
        pic = QLabel()
        pic.setPixmap(app_icon(72))
        pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = label("Open a recording to begin", "H1")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint = label("Drop a WAV, FLAC, OGG or MP3 file anywhere in this window, "
                     "or pick one from the Dataset page.", "Muted", wrap=True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setMaximumWidth(420)
        btn = button("Open audio…", "primary")
        btn.clicked.connect(on_open)
        for w in (pic, title, hint):
            lay.addWidget(w, 0, Qt.AlignmentFlag.AlignCenter)
        lay.addSpacing(6)
        lay.addWidget(btn, 0, Qt.AlignmentFlag.AlignCenter)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Audio Signal Analysis")
        self.setWindowIcon(icon())
        self.resize(1380, 880)
        self.setMinimumSize(1120, 720)
        self.setAcceptDrops(True)

        self.model = AudioModel()
        self.player = Player()
        self.jobs: set[Job] = set()
        self.ctx = Context(model=self.model, player=self.player, whisper=WhisperService(),
                           say=self.say, open_audio=self.open_audio, run_job=self.run_job,
                           fail=self.fail)

        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_sidebar())

        right = QVBoxLayout()
        right.setSpacing(0)
        right.addWidget(self._build_topbar())
        self.stack = QStackedWidget()
        self.pages: list = []
        for _group, items in NAV:
            for _title, cls in items:
                page = cls(self.ctx)
                self.pages.append(page)
                self.stack.addWidget(page)
        self.empty = EmptyState(self.choose_file)
        self.stack.addWidget(self.empty)
        right.addWidget(self.stack, 1)
        outer.addLayout(right, 1)

        self.status_msg = QLabel("Ready")
        self.statusBar().addWidget(self.status_msg, 1)
        self.whisper_chip = Chip("Whisper ready" if WhisperService.installed() else "Whisper not installed",
                                 "ok" if WhisperService.installed() else "warn")
        self.statusBar().addPermanentWidget(self.whisper_chip)
        self.statusBar().setSizeGripEnabled(False)

        self.model.loaded.connect(self._on_loaded)
        self.player.playingChanged.connect(self._on_playing)
        self.player.position.connect(self._on_position)
        self.player.failed.connect(lambda msg: self.say(msg, "err"))
        QShortcut(QKeySequence("Ctrl+O"), self, self.choose_file)
        QShortcut(QKeySequence("Space"), self, self.toggle_play)

        self.nav_buttons[0].setChecked(True)
        self._show_page(0)
        self._autoload()

    # ---------------------------------------------------------------- layout --------
    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("Side")
        side.setFixedWidth(212)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 18, 0, 12)
        lay.setSpacing(0)
        brand = QHBoxLayout()
        brand.setContentsMargins(18, 0, 14, 10)
        pic = QLabel()
        pic.setPixmap(app_icon(30).scaled(30, 30, Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation))
        col = QVBoxLayout()
        col.setSpacing(0)
        col.addWidget(label("Audio Signal", "Brand"))
        col.addWidget(label("Analysis lab", "Small"))
        brand.addWidget(pic)
        brand.addSpacing(8)
        brand.addLayout(col)
        brand.addStretch()
        lay.addLayout(brand)

        self.nav_group = QButtonGroup(self)
        self.nav_buttons: list[QPushButton] = []
        index = 0
        for group, items in NAV:
            lay.addWidget(label(group, "Group"))
            for title, _cls in items:
                b = QPushButton(title.replace("&", "&&"))
                b.setObjectName("Nav")
                b.setCheckable(True)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                self.nav_group.addButton(b, index)
                self.nav_buttons.append(b)
                lay.addWidget(b)
                index += 1
        self.nav_group.idClicked.connect(self._show_page)
        lay.addStretch()
        hint = label("Ctrl+O open · Space play", "Small")
        hint.setContentsMargins(18, 0, 0, 0)
        lay.addWidget(hint)
        return side

    def _build_topbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("TopBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(28, 10, 28, 10)
        lay.setSpacing(8)
        self.file_name = label("No file open", "H2")
        self.chips = [Chip("", "info"), Chip(""), Chip("")]
        lay.addWidget(self.file_name)
        lay.addSpacing(6)
        for c in self.chips:
            c.hide()
            lay.addWidget(c)
        lay.addStretch()
        self.time_label = label("", "Mono")
        lay.addWidget(self.time_label)
        self.play_btn = button("Play", "primary")
        self.play_btn.setMinimumWidth(78)
        self.play_btn.setEnabled(False)
        self.open_btn = button("Open…")
        lay.addWidget(self.open_btn)
        lay.addWidget(self.play_btn)
        self.open_btn.clicked.connect(self.choose_file)
        self.play_btn.clicked.connect(self.toggle_play)
        return bar

    # ---------------------------------------------------------------- behaviour -----
    def _show_page(self, i: int) -> None:
        self._current = i
        self._update_view()

    def _update_view(self) -> None:
        page = self.pages[self._current]
        if page.needs_audio and not self.model.has_audio:
            self.stack.setCurrentWidget(self.empty)
        else:
            self.stack.setCurrentWidget(page)

    def _autoload(self) -> None:
        for cand in (ROOT / "audio" / "original" / "sample.wav",
                     *sorted((DATASET_DIR / "audio").glob("*.wav"))):
            if cand.exists():
                self.open_audio(cand, quiet=True)
                return

    def choose_file(self) -> None:
        start = str(ROOT / "audio" / "original")
        path, _ = QFileDialog.getOpenFileName(self, "Open audio", start, AUDIO_FILTER)
        if path:
            self.open_audio(path)

    def open_audio(self, path, quiet: bool = False) -> None:
        try:
            self.player.stop()
            self.model.load(path)
        except Exception as err:  # noqa: BLE001
            self.fail("Could not open the file", str(err))
            return
        if not quiet:
            self.say(f"Opened {Path(path).name}", "ok")

    def _on_loaded(self) -> None:
        m = self.model
        self.file_name.setText(m.name)
        kinds = [f"{m.sr / 1000:g} kHz", "mono" if m.channels == 1 else f"{m.channels} ch → mono",
                 f"{m.duration:.2f} s"]
        for chip, text in zip(self.chips, kinds):
            chip.setText(text)
            chip.show()
        self.play_btn.setEnabled(True)
        self.time_label.setText(f"0.00 / {m.duration:.2f} s")
        self._update_view()

    def toggle_play(self) -> None:
        if not self.model.has_audio:
            return
        if self.player.playing:
            self.player.stop()
        else:
            self.player.play(self.model.audio, self.model.sr)

    def _on_playing(self, playing: bool) -> None:
        self.play_btn.setText("Stop" if playing else "Play")
        if not playing and self.model.has_audio:
            self.time_label.setText(f"0.00 / {self.model.duration:.2f} s")

    def _on_position(self, seconds: float) -> None:
        if self.model.has_audio and seconds > 0:
            self.time_label.setText(f"{seconds:.2f} / {self.model.duration:.2f} s")

    # ---------------------------------------------------------------- services ------
    def say(self, message: str, tone: str = "") -> None:
        self.status_msg.setText(message)
        self.status_msg.setStyleSheet(f"color: {TONES.get(tone, P['muted'])};")

    def fail(self, title: str, message: str) -> None:
        self.say(f"{title}: {message}", "err")
        QMessageBox.warning(self, title, message)

    def run_job(self, fn, on_done, on_fail, on_progress=None, on_partial=None) -> Job:
        job = Job(fn)
        job.done.connect(on_done)
        job.failed.connect(on_fail)
        if on_progress:
            job.progress.connect(on_progress)
        if on_partial:
            job.partial.connect(on_partial)
        job.finished.connect(lambda: self.jobs.discard(job))
        self.jobs.add(job)
        job.start()
        return job

    # ---------------------------------------------------------------- drag & drop ---
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.open_audio(url.toLocalFile())
                break

    def closeEvent(self, event) -> None:  # noqa: N802
        self.player.stop()
        for job in list(self.jobs):
            job.wait(2000)
        super().closeEvent(event)
