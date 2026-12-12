from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..core import Context
from ..widgets import PageHeader


class Page(QWidget):
    """A screen. `refresh()` runs when the page is visible and the audio changed."""
    title = ""
    blurb = ""
    needs_audio = True

    def __init__(self, ctx: Context) -> None:
        super().__init__()
        self.setObjectName("Page")
        self.ctx = ctx
        self.model = ctx.model
        self._dirty = True
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 16)
        outer.setSpacing(14)
        outer.addWidget(PageHeader(self.title, self.blurb))
        self.content = QVBoxLayout()
        self.content.setSpacing(12)
        outer.addLayout(self.content, 1)
        self.model.loaded.connect(self.mark_dirty)

    def mark_dirty(self) -> None:
        self._dirty = True
        if self.isVisible():
            self._refresh_now()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._dirty:
            self._refresh_now()

    def _refresh_now(self) -> None:
        if self.needs_audio and not self.model.has_audio:
            return
        self._dirty = False
        try:
            self.refresh()
        except Exception as err:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.ctx.say(f"{self.title}: {err}", "err")

    def refresh(self) -> None:
        raise NotImplementedError
