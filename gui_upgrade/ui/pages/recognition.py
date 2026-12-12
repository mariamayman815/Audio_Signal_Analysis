from __future__ import annotations

from html import escape

from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLineEdit, QProgressBar, QTextBrowser, QTextEdit

from ..core import WHISPER_MODELS, WhisperService, align_words
from ..theme import P
from ..widgets import Card, Chip, StatTile, button, label, tiles_row
from .base import Page


def alignment_html(ops) -> str:
    parts = []
    for kind, ref, hyp in ops:
        if kind == "ok":
            parts.append(f'<span style="color:{P["text"]}">{escape(ref)}</span>')
        elif kind == "sub":
            parts.append(f'<s style="color:{P["red"]}">{escape(ref)}</s>'
                         f'<span style="color:{P["amber"]}"> {escape(hyp)}</span>')
        elif kind == "del":
            parts.append(f'<s style="color:{P["red"]}">{escape(ref)}</s>')
        else:
            parts.append(f'<span style="color:{P["cyan"]}">+{escape(hyp)}</span>')
    return ('<div style="font-size:16px; line-height:170%">' + "&nbsp; ".join(parts) + "</div>"
            if parts else "")


class RecognitionPage(Page):
    title = "Speech recognition"
    blurb = ("Transcribe the open recording with Whisper and, if you know what was said, score it "
             "with word error rate.")

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.job = None
        self.banner = label("Whisper isn't installed in this environment. Run  pip install "
                            "openai-whisper  and restart the app to enable recognition.", "Banner",
                            wrap=True)
        self.banner.setVisible(not WhisperService.installed())
        self.content.addWidget(self.banner)

        ctrl = Card(margins=(16, 14, 16, 16))
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(label("Model", "Muted"))
        self.combo = QComboBox()
        self.combo.addItems(WHISPER_MODELS)
        self.combo.setCurrentText(self.model.whisper_name)
        self.combo.setToolTip("The first run of a model downloads it. Larger models are slower "
                              "but more accurate.")
        row.addWidget(self.combo)
        row.addSpacing(14)
        row.addWidget(label("Reference transcript", "Muted"))
        self.reference = QLineEdit()
        self.reference.setPlaceholderText("What was actually said (optional, enables WER)")
        row.addWidget(self.reference, 1)
        self.go = button("Recognise speech", "primary")
        self.play = button("Play")
        row.addWidget(self.play)
        row.addWidget(self.go)
        ctrl.body.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        ctrl.add(self.progress)
        self.content.addWidget(ctrl)

        self.t_wer = StatTile("Word error rate", "%")
        self.t_acc = StatTile("Word accuracy", "%")
        self.t_s = StatTile("Substitutions")
        self.t_d = StatTile("Deletions")
        self.t_i = StatTile("Insertions")
        self.t_n = StatTile("Reference words")
        self.content.addLayout(tiles_row(self.t_wer, self.t_acc, self.t_s, self.t_d, self.t_i,
                                         self.t_n))

        out = Card("Recognised text")
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumHeight(96)
        self.text.setPlaceholderText("The transcript appears here.")
        out.add(self.text)
        self.content.addWidget(out)

        al = Card("Alignment with the reference")
        legend = QHBoxLayout()
        legend.setSpacing(8)
        for text, tone in (("correct", ""), ("substituted", "warn"), ("missed", "err"),
                           ("inserted", "info")):
            legend.addWidget(Chip(text, tone))
        legend.addStretch()
        al.body.addLayout(legend)
        self.align = QTextBrowser()
        self.align.setPlaceholderText("Enter a reference transcript to see which words were "
                                      "right, replaced, missed or added.")
        al.add(self.align, 1)
        self.content.addWidget(al, 1)

        self.go.clicked.connect(self.recognise)
        self.play.clicked.connect(lambda: ctx.player.play(self.model.audio, self.model.sr))
        self.combo.currentTextChanged.connect(self.model.set_whisper)
        self.model.whisperChanged.connect(self._sync_model)
        self.reference.textChanged.connect(self._rescore)
        self._predicted = ""

    def _sync_model(self, name: str) -> None:
        self.combo.blockSignals(True)
        self.combo.setCurrentText(name)
        self.combo.blockSignals(False)

    def refresh(self) -> None:
        self._predicted = ""
        self.text.clear()
        self.reference.setText(self.model.reference_text())
        self._rescore()

    def recognise(self) -> None:
        if self.job is not None:
            return
        if not WhisperService.installed():
            self.ctx.say("Whisper is not installed (pip install openai-whisper).", "err")
            return
        audio, name = self.model.audio16(), self.model.whisper_name
        self.go.setEnabled(False)
        self.progress.show()
        self.ctx.say(f"Running Whisper {name} (the first run downloads the model)…", "info")
        self.job = self.ctx.run_job(lambda job: self.ctx.whisper.transcribe(name, audio),
                                    self._done, self._failed)

    def _done(self, text: str) -> None:
        self.job = None
        self.go.setEnabled(True)
        self.progress.hide()
        self._predicted = text
        self.text.setPlainText(text or "(nothing recognised)")
        self.ctx.say("Recognition finished.", "ok")
        self._rescore()

    def _failed(self, message: str) -> None:
        self.job = None
        self.go.setEnabled(True)
        self.progress.hide()
        self.ctx.fail("Speech recognition failed", message)

    def _rescore(self) -> None:
        ref = self.reference.text().strip()
        if not ref or not self._predicted:
            for t in (self.t_wer, self.t_acc, self.t_s, self.t_d, self.t_i, self.t_n):
                t.set("–")
            self.align.clear()
            return
        res = align_words(ref, self._predicted)
        self.t_wer.set(f"{res['wer'] * 100:.1f}")
        self.t_acc.set(f"{max(0.0, 1 - res['wer']) * 100:.1f}")
        self.t_s.set(str(res["subs"]))
        self.t_d.set(str(res["dels"]))
        self.t_i.set(str(res["ins"]))
        self.t_n.set(str(res["ref_words"]))
        self.align.setHtml(alignment_html(res["ops"]))
