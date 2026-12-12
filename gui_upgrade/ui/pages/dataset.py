from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView,
                               QProgressBar, QTableWidget, QTableWidgetItem)

import soundfile as sf

from ..core import (DATASET_DIR, FEATURES_NPZ, WHISPER_MODELS, WhisperService, build_feature_file,
                    dataset_audio_path, describe_features, evaluate_dataset, read_audio,
                    read_metadata)
from ..widgets import Card, StatTile, button, label, tiles_row
from .base import Page

COLS = ["Recording", "Reference", "Length", "Rate", "Whisper output", "WER"]


class DatasetPage(Page):
    title = "Dataset"
    blurb = ("Everything in dataset/metadata.csv: browse the recordings, score the whole set with "
             "Whisper, and build the MFCC feature file used for training.")
    needs_audio = False

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.rows: list[dict] = []
        self.job = None

        self.t_n = StatTile("Recordings")
        self.t_len = StatTile("Total length", "s")
        self.t_wer = StatTile("Average WER", "%")
        self.t_acc = StatTile("Word accuracy", "%")
        self.content.addLayout(tiles_row(self.t_n, self.t_len, self.t_wer, self.t_acc))

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.open_btn = button("Open in workspace")
        self.play_btn = button("Play")
        self.model_combo = QComboBox()
        self.model_combo.addItems(WHISPER_MODELS)
        self.model_combo.setCurrentText(self.model.whisper_name)
        self.eval_btn = button("Evaluate all with Whisper", "primary")
        self.reload_btn = button("Reload", "ghost")
        for w in (self.open_btn, self.play_btn):
            bar.addWidget(w)
        bar.addStretch()
        bar.addWidget(label("Model", "Muted"))
        bar.addWidget(self.model_combo)
        bar.addWidget(self.eval_btn)
        bar.addWidget(self.reload_btn)
        self.content.addLayout(bar)

        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        hh = self.table.horizontalHeader()
        hh.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for c in (2, 3, 5):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setStretchLastSection(False)
        card = Card(margins=(0, 0, 0, 0))
        card.add(self.table, 1)
        self.content.addWidget(card, 1)

        self.progress = QProgressBar()
        self.progress.hide()
        self.content.addWidget(self.progress)

        feat = Card("Feature file", "MFCC features for every recording, saved as "
                    "outputs/speech_dataset.npz (the job of prepare_dataset.py).")
        row = QHBoxLayout()
        self.feat_info = label("", "Mono", wrap=True)
        self.build_btn = button("Build feature file")
        row.addWidget(self.feat_info, 1)
        row.addWidget(self.build_btn)
        feat.body.addLayout(row)
        self.content.addWidget(feat)

        self.reload_btn.clicked.connect(self.refresh)
        self.open_btn.clicked.connect(self._open)
        self.play_btn.clicked.connect(self._play)
        self.eval_btn.clicked.connect(self._evaluate)
        self.build_btn.clicked.connect(self._build)
        self.table.itemSelectionChanged.connect(self._selection)
        self.table.cellDoubleClicked.connect(lambda *_: self._open())
        self.model_combo.currentTextChanged.connect(self.model.set_whisper)
        self.model.whisperChanged.connect(self._sync_model)

    def _sync_model(self, name: str) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.setCurrentText(name)
        self.model_combo.blockSignals(False)

    # ---- data
    def refresh(self) -> None:
        self.rows = read_metadata()
        self.table.setRowCount(len(self.rows))
        total = 0.0
        for i, row in enumerate(self.rows):
            path = dataset_audio_path(row["audio_file"])
            try:
                info = sf.info(str(path))
                length, rate = info.duration, info.samplerate
            except Exception:  # noqa: BLE001
                length = rate = None
            total += length or 0
            cells = [row["audio_file"], row["transcript"],
                     f"{length:.2f} s" if length else "missing",
                     f"{rate:,} Hz" if rate else "–", "", ""]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in (2, 3, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, item)
        self.t_n.set(str(len(self.rows)))
        self.t_len.set(f"{total:.1f}")
        self.t_wer.set("–")
        self.t_acc.set("–")
        self._show_features(describe_features())
        self._selection()
        if not self.rows:
            self.ctx.say(f"No recordings found in {DATASET_DIR / 'metadata.csv'}", "warn")

    def _selection(self) -> None:
        has = bool(self.table.selectedItems())
        self.open_btn.setEnabled(has)
        self.play_btn.setEnabled(has)

    def _selected_path(self):
        r = self.table.currentRow()
        return dataset_audio_path(self.rows[r]["audio_file"]) if 0 <= r < len(self.rows) else None

    def _open(self) -> None:
        if path := self._selected_path():
            self.ctx.open_audio(path)

    def _play(self) -> None:
        if path := self._selected_path():
            try:
                audio, sr, _ = read_audio(path)
                self.ctx.player.play(audio, sr)
            except Exception as err:  # noqa: BLE001
                self.ctx.say(str(err), "err")

    # ---- evaluation
    def _busy(self, busy: bool) -> None:
        for w in (self.eval_btn, self.build_btn, self.reload_btn):
            w.setEnabled(not busy)
        self.progress.setVisible(busy)

    def _evaluate(self) -> None:
        if self.job is not None or not self.rows:
            return
        if not WhisperService.installed():
            self.ctx.say("Whisper is not installed (pip install openai-whisper).", "err")
            return
        name = self.model.whisper_name
        self._busy(True)
        self.ctx.say(f"Evaluating with Whisper {name}…", "info")
        self.results = {}
        self.job = self.ctx.run_job(
            lambda job: evaluate_dataset(job, self.ctx.whisper, name),
            self._eval_done, self._failed, self._progress, self._partial)

    def _progress(self, done: int, total: int, msg: str) -> None:
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)
        self.ctx.say(msg, "info")

    def _partial(self, r: dict) -> None:
        for i, row in enumerate(self.rows):
            if row["audio_file"] == r["audio_file"]:
                self.table.item(i, 4).setText(r["predicted"])
                self.table.item(i, 5).setText(f"{r['wer'] * 100:.1f} %")
        self.results[r["audio_file"]] = r
        wers = [v["wer"] for v in self.results.values()]
        avg = sum(wers) / len(wers)
        self.t_wer.set(f"{avg * 100:.1f}")
        self.t_acc.set(f"{max(0.0, 1 - avg) * 100:.1f}")

    def _eval_done(self, _results) -> None:
        self.job = None
        self._busy(False)
        self.ctx.say("Evaluation finished.", "ok")

    # ---- features
    def _build(self) -> None:
        if self.job is not None:
            return
        self._busy(True)
        self.job = self.ctx.run_job(build_feature_file, self._build_done, self._failed,
                                    self._progress)

    def _build_done(self, info) -> None:
        self.job = None
        self._busy(False)
        self._show_features(info)
        self.ctx.say(f"Saved {FEATURES_NPZ}", "ok")

    def _show_features(self, info) -> None:
        if not info:
            self.feat_info.setText("No feature file yet. Build one to save the MFCCs.")
            return
        lines = [f"{info['count']} recordings · saved {info['saved']:%Y-%m-%d %H:%M}"]
        lines += [f"{f:<16} MFCC {s[0]} frames × {s[1]} coefficients"
                  for f, s in zip(info["files"], info["shapes"])]
        self.feat_info.setText("\n".join(lines))

    def _failed(self, message: str) -> None:
        self.job = None
        self._busy(False)
        self.ctx.fail("Dataset job failed", message)
