"""The second model arena: its champions, the Track L hypotheses, its documents and its figures.

Read from `docs/arena_v2/` through `desktop.arena2`; nothing is computed or copied here. The Track L
section says plainly that it has not been reported until its results file exists.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from prometheus.desktop import arena2
from prometheus.desktop.arena2 import Arena2
from prometheus.desktop.ui.pages.base import PageBase
from prometheus.desktop.ui.pages.findings import MARKDOWN_FEATURES, SafeBrowser
from prometheus.desktop.ui.widgets import make_label, plain_tooltip


class Arena2Page(PageBase):
    def __init__(self, arena: Arena2 | None = None, parent: QWidget | None = None) -> None:
        super().__init__(
            "Model arena v2",
            "Every model family on the same problems, splits, search budget and decision rule. "
            "Champions, the Track L hypotheses, the documents and the figures, read from "
            "docs/arena_v2/.",
            parent,
        )
        self.arena = arena if arena is not None else arena2.load()
        body = QHBoxLayout()
        body.setSpacing(16)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        self.list = QListWidget()
        self.list.setObjectName("list")
        self.list.setAccessibleName("Arena sections")
        self.list.setWordWrap(True)
        self.list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.status = make_label("", "caption")
        left.addWidget(self.list, 1)
        left.addWidget(self.status)
        holder = QWidget()
        holder.setFixedWidth(320)
        holder.setLayout(left)
        body.addWidget(holder)

        self.views = QStackedWidget()
        self.browser = SafeBrowser()
        self.browser.setAccessibleName("Arena section text")
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.picture = QLabel()
        self.picture.setAccessibleName("Arena figure")
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.picture)
        self.views.addWidget(self.browser)
        self.views.addWidget(scroll)
        right = QVBoxLayout()
        right.addWidget(self.views, 1)
        self.unavailable = make_label("", "secondary")
        right.addWidget(self.unavailable)
        body.addLayout(right, 1)
        self.content.addLayout(body, 1)

        if not self.arena.available:
            self.unavailable.setText(
                "The arena's files are part of a checkout of the repository, not of the installed "
                "package, and they were not found next to this one. Nothing is invented in their "
                "place."
            )
            self.views.setVisible(False)
        for section in self.arena.sections:
            item = QListWidgetItem(section.label)
            item.setData(Qt.ItemDataRole.UserRole, section.key)
            item.setToolTip(plain_tooltip(section.label))
            self.list.addItem(item)
        self.status.setText(
            "Track L hypotheses: reported"
            if self.arena.track_l_reported
            else "Track L hypotheses: not reported yet"
        )
        self.list.currentItemChanged.connect(self._show)
        if self.list.count():
            self.list.setCurrentRow(0)

    def entries(self) -> list[str]:
        return [
            str(self.list.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.list.count())
        ]

    def select(self, key: str) -> None:
        for row in range(self.list.count()):
            if self.list.item(row).data(Qt.ItemDataRole.UserRole) == key:
                self.list.setCurrentRow(row)
                return
        raise KeyError(key)

    def _show(self, current: QListWidgetItem | None, _: QListWidgetItem | None) -> None:
        if current is None:
            return
        section = self.arena.get(str(current.data(Qt.ItemDataRole.UserRole)))
        if section.kind == "figure" and section.path is not None:
            pixmap = QPixmap(str(section.path))
            self.picture.setPixmap(pixmap)
            self.picture.setText("" if not pixmap.isNull() else "The figure could not be read.")
            self.views.setCurrentIndex(1)
            return
        self.browser.document().setMarkdown(section.markdown, MARKDOWN_FEATURES)
        self.views.setCurrentIndex(0)
