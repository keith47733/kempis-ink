"""Custom QPainter Point Curve widget with luminance histogram & leadlight diamond nodes."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from pipeline import build_curve_lut
from state import DEFAULT_CURVE_POINTS, clamp, normalize_curve_points
from widgets.common import (
    BORDER_SUBTLE,
    BORDER_WELL,
    COBALT,
    COBALT_HOVER,
    DARKROOM_BG,
    RULE_CURVE_DIAG,
    TEXT_MUTED,
    TEXT_PRIMARY,
)

_HIST_FILL = QColor(154, 154, 166, 48)
_HIST_STROKE = QColor(154, 154, 166, 100)


class CurveWidget(QWidget):
    """Interactive 256-entry tonal Point Curve editor with 10x10 leadlight diamond handles."""

    curve_changed = Signal(list)

    PADDING = 14
    HANDLE_HALF = 5.5  # Crisp 10x10 rotated diamond node
    HIT_RADIUS = 12.0
    MAX_POINTS = 8

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(180, 196)
        self.setMaximumHeight(228)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._points: List[List[float]] = [list(p) for p in DEFAULT_CURVE_POINTS]
        self._lut: np.ndarray = build_curve_lut(self._points)
        self._histogram: Optional[np.ndarray] = None
        self._drag_index: Optional[int] = None
        self._hover_index: Optional[int] = None

    def set_points(self, points: List[List[float]], emit: bool = False) -> None:
        normalized = normalize_curve_points(points)
        if not emit and normalized == self._points:
            return
        self._points = normalized
        self._lut = build_curve_lut(self._points)
        self.update()
        if emit:
            self.curve_changed.emit([list(p) for p in self._points])

    def get_points(self) -> List[List[float]]:
        return [list(p) for p in self._points]

    def set_histogram(self, histogram: Optional[np.ndarray]) -> None:
        if histogram is self._histogram:
            return
        self._histogram = histogram
        self.update()

    def _plot_rect(self) -> QRectF:
        p = float(self.PADDING)
        return QRectF(p, p, max(10.0, self.width() - 2 * p), max(10.0, self.height() - 2 * p))

    def _norm_to_widget(self, nx: float, ny: float) -> QPointF:
        r = self._plot_rect()
        return QPointF(r.left() + nx * r.width(), r.bottom() - ny * r.height())

    def _widget_to_norm(self, pos: QPointF) -> tuple[float, float]:
        r = self._plot_rect()
        nx = clamp((pos.x() - r.left()) / max(r.width(), 1.0), 0.0, 1.0)
        ny = clamp((r.bottom() - pos.y()) / max(r.height(), 1.0), 0.0, 1.0)
        return nx, ny

    def _hit_test(self, pos: QPointF) -> Optional[int]:
        best_idx: Optional[int] = None
        best_dist = self.HIT_RADIUS
        for idx, (nx, ny) in enumerate(self._points):
            pt = self._norm_to_widget(nx, ny)
            dist = float(np.hypot(pt.x() - pos.x(), pt.y() - pos.y()))
            if dist <= best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        hit = self._hit_test(pos)

        if event.button() == Qt.MouseButton.RightButton:
            if hit is not None and len(self._points) > 2:
                self._points.pop(hit)
                self._lut = build_curve_lut(self._points)
                self._hover_index = None
                self.update()
                self.curve_changed.emit(self.get_points())
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if hit is not None:
                self._drag_index = hit
            elif len(self._points) < self.MAX_POINTS and self._plot_rect().adjusted(-6, -6, 6, 6).contains(pos):
                nx, ny = self._widget_to_norm(pos)
                self._points.append([round(nx, 4), round(ny, 4)])
                self._points.sort(key=lambda p: p[0])
                # Find inserted point
                self._drag_index = min(
                    range(len(self._points)),
                    key=lambda i: abs(self._points[i][0] - nx) + abs(self._points[i][1] - ny),
                )
                self._points = normalize_curve_points(self._points)
                self._lut = build_curve_lut(self._points)
                self.update()
                self.curve_changed.emit(self.get_points())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._drag_index is not None:
            nx, ny = self._widget_to_norm(pos)
            idx = self._drag_index
            min_x = 0.0 if idx == 0 else self._points[idx - 1][0] + 0.015
            max_x = 1.0 if idx == len(self._points) - 1 else self._points[idx + 1][0] - 0.015
            nx = clamp(nx, min_x, max_x)
            self._points[idx] = [round(nx, 4), round(ny, 4)]
            self._lut = build_curve_lut(self._points)
            self.update()
            self.curve_changed.emit(self.get_points())
            event.accept()
            return

        hover = self._hit_test(pos)
        if hover != self._hover_index:
            self._hover_index = hover
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if hover is not None else Qt.CursorShape.CrossCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_index is not None:
            self._drag_index = None
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

            outer = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
            painter.setBrush(DARKROOM_BG)
            painter.setPen(QPen(BORDER_WELL, 1.0))
            painter.drawRoundedRect(outer, 4.0, 4.0)

            r = self._plot_rect()

            # 1. Live post-cleanup luminance histogram drawn cleanly BEHIND grid & diagonal
            if self._histogram is not None and len(self._histogram) == 256:
                hist_path = QPainterPath()
                hist_path.moveTo(r.left(), r.bottom())
                for i in range(256):
                    hx = r.left() + (i / 255.0) * r.width()
                    hy = r.bottom() - float(self._histogram[i]) * r.height() * 0.80
                    hist_path.lineTo(hx, hy)
                hist_path.lineTo(r.right(), r.bottom())
                hist_path.closeSubpath()
                painter.fillPath(hist_path, _HIST_FILL)
                painter.setPen(QPen(_HIST_STROKE, 1.0))
                painter.drawPath(hist_path)

            # 2. Subtle 4x4 darkroom grid
            grid_pen = QPen(BORDER_SUBTLE, 1.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(grid_pen)
            for i in range(1, 4):
                fx = r.left() + r.width() * (i / 4.0)
                fy = r.top() + r.height() * (i / 4.0)
                painter.drawLine(QPointF(fx, r.top()), QPointF(fx, r.bottom()))
                painter.drawLine(QPointF(r.left(), fy), QPointF(r.right(), fy))
            painter.drawRect(r)

            # 3. Diagonal linear reference line drawn cleanly above histogram
            diag_pen = QPen(RULE_CURVE_DIAG, 1.0, Qt.PenStyle.DashLine)
            painter.setPen(diag_pen)
            painter.drawLine(self._norm_to_widget(0.0, 0.0), self._norm_to_widget(1.0, 1.0))

            # Live 256-entry LUT curve in Cathedral Cobalt
            curve_path = QPainterPath()
            for i in range(256):
                pt = self._norm_to_widget(i / 255.0, float(self._lut[i]) / 255.0)
                if i == 0:
                    curve_path.moveTo(pt)
                else:
                    curve_path.lineTo(pt)
            painter.setPen(QPen(COBALT, 2.0))
            painter.drawPath(curve_path)

            # Draggable 10x10 leadlight diamond handles (#F2F2F5 center, 2px #2D6CDF border)
            for idx, (nx, ny) in enumerate(self._points):
                c = self._norm_to_widget(nx, ny)
                active_node = idx in (self._hover_index, self._drag_index)
                h = self.HANDLE_HALF + (1.0 if active_node else 0.0)
                diamond = QPolygonF(
                    [
                        QPointF(c.x(), c.y() - h),
                        QPointF(c.x() + h, c.y()),
                        QPointF(c.x(), c.y() + h),
                        QPointF(c.x() - h, c.y()),
                    ]
                )
                painter.setBrush(TEXT_PRIMARY)
                painter.setPen(QPen(COBALT_HOVER if active_node else COBALT, 2.0))
                painter.drawPolygon(diamond)

            # Compact BP / WP readout
            if len(self._points) >= 2:
                bp = int(round(self._points[0][0] * 100))
                wp = int(round(self._points[-1][0] * 100))
                painter.setPen(TEXT_MUTED)
                painter.drawText(
                    r.adjusted(4, 2, -4, -2),
                    Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                    f"BP {bp}%  •  WP {wp}%",
                )
        finally:
            painter.end()
