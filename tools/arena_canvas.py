"""The 16:9 drawing surface shared by the model arena's charts and flowcharts."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPen,
    QPolygonF,
)

from prometheus.desktop.ui.theme import LIGHT

WIDTH, HEIGHT, SCALE = 1920, 1080, 2
FAMILIES = ("classical", "deep", "quantum", "hybrid")
FAMILY_NAMES = {
    "classical": "Classical",
    "deep": "Deep learning",
    "quantum": "Quantum",
    "hybrid": "Hybrid",
}
FAMILY_COLORS = dict(zip(FAMILIES, LIGHT.series[:4], strict=True))
NEUTRAL_CELL = "#eeede8"


class Canvas:
    def __init__(self, title: str, subtitle: str) -> None:
        self.image = QImage(WIDTH * SCALE, HEIGHT * SCALE, QImage.Format.Format_RGB32)
        self.image.fill(QColor(LIGHT.surface))
        self.painter = QPainter(self.image)
        self.painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self.painter.scale(SCALE, SCALE)
        self.text(64, 78, title, size=44, bold=True)
        self.text(64, 124, subtitle, size=25, color=LIGHT.ink2)

    def font(self, size: int, bold: bool) -> QFont:
        font = QFont("Noto Sans")
        font.setPixelSize(size)
        font.setBold(bold)
        return font

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: int = 26,
        color: str = LIGHT.ink,
        bold: bool = False,
        align: str = "left",
    ) -> float:
        """Draw `value` with its baseline at `y`; returns its width."""
        font = self.font(size, bold)
        width = QFontMetricsF(font).horizontalAdvance(value)
        x -= {"left": 0.0, "center": width / 2, "right": width}[align]
        self.painter.setFont(font)
        self.painter.setPen(QColor(color))
        self.painter.drawText(QPointF(x, y), value)
        return float(width)

    def line(
        self, x1: float, y1: float, x2: float, y2: float, color: str, width: float = 1.0
    ) -> None:
        pen = QPen(QColor(color), width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        self.painter.setPen(pen)
        self.painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    def dot(self, x: float, y: float, color: str, radius: float = 9.0) -> None:
        self.painter.setPen(QPen(QColor(LIGHT.surface), 2))
        self.painter.setBrush(QColor(color))
        self.painter.drawEllipse(QPointF(x, y), radius, radius)

    def box(self, x: float, y: float, width: float, height: float, fill: str) -> None:
        self.painter.setPen(Qt.PenStyle.NoPen)
        self.painter.setBrush(QColor(fill))
        self.painter.drawRoundedRect(QRectF(x, y, width, height), 4, 4)

    def arrow(self, x: float, y: float, direction: int, color: str) -> None:
        """A head meaning "continues past the edge of the axis"."""
        self.painter.setPen(Qt.PenStyle.NoPen)
        self.painter.setBrush(QColor(color))
        self.painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(x + 12 * direction, y),
                    QPointF(x, y - 8),
                    QPointF(x, y + 8),
                ]
            )
        )

    def legend(self, x: float, y: float) -> None:
        for family in FAMILIES:
            self.dot(x + 9, y - 8, FAMILY_COLORS[family])
            x += 28 + self.text(x + 26, y, FAMILY_NAMES[family], size=23) + 26

    def save(self, path: Path) -> None:
        self.painter.end()
        if not self.image.save(str(path), "PNG", 0):  # 0: smallest, lossless
            raise OSError(f"could not write {path}")
