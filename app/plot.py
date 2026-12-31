"""Small residual curve, drawn without an extra plotting library."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


class ResidualPlot(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []
        self.setMinimumHeight(120)
        self.setToolTip("Mean nearest-point distance, in millimeters, after each iteration.")

    def set_values(self, values: list[float]) -> None:
        self.values = [float(value) for value in values]
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#f6f5f2"))
        frame = self.rect().adjusted(8, 8, -8, -20)
        painter.setPen(QColor("#b7b3aa"))
        painter.drawRect(frame)
        if not self.values:
            painter.setPen(QColor("#666"))
            painter.drawText(frame, Qt.AlignmentFlag.AlignCenter, "Residual curve")
            painter.end()
            return

        low = min(self.values)
        high = max(self.values)
        if high - low < 1e-9:
            high = low + 1.0
        path = QPainterPath()
        last_index = max(len(self.values) - 1, 1)
        for index, value in enumerate(self.values):
            x = frame.left() + (frame.width() - 1) * (index / last_index)
            y = frame.bottom() - (frame.height() - 1) * ((value - low) / (high - low))
            if index == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        painter.setPen(QPen(QColor("#1f6feb"), 2))
        painter.drawPath(path)
        painter.setPen(QColor("#333"))
        painter.drawText(8, self.height() - 4, f"{self.values[-1]:.3f} mm")
        painter.end()
