"""Document pixmap QGraphicsItem, overlay palette constants, and 2D geometry helpers."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem, QWidget

from state import clamp
from widgets.common import (
    AMBER_WARN,
    BORDER_VELLUM,
    COBALT,
    COBALT_HOVER,
    PANEL_BG,
    PURPLE_CROP,
    TEXT_MUTED,
    TEXT_PRIMARY,
)

__all__ = [
    "AMBER_WARN",
    "BORDER_VELLUM",
    "COBALT",
    "COBALT_HOVER",
    "DocumentCanvasItem",
    "PANEL_BG",
    "PURPLE_CROP",
    "TEXT_MUTED",
    "TEXT_PRIMARY",
    "bgr_to_pixmap",
    "clip_infinite_line_to_rect",
    "draw_diamond_node",
    "gray_to_pixmap",
    "point_to_segment_dist",
]


def gray_to_pixmap(img: np.ndarray) -> QPixmap:
    """Convert an 8-bit grayscale or 3-channel BGR NumPy array into a QPixmap."""
    if img.ndim == 3:
        return bgr_to_pixmap(img)
    buf = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = buf.shape[:2]
    qimg = QImage(buf.data, w, h, int(buf.strides[0]), QImage.Format.Format_Grayscale8)
    return QPixmap.fromImage(qimg)


def bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    """Convert an 8-bit BGR NumPy array directly into a QPixmap without an intermediate RGB copy."""
    buf = np.ascontiguousarray(bgr, dtype=np.uint8)
    h, w = buf.shape[:2]
    qimg = QImage(buf.data, w, h, int(buf.strides[0]), QImage.Format.Format_BGR888)
    return QPixmap.fromImage(qimg)


def clip_infinite_line_to_rect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Clip the infinite line passing through p1 and p2 to [rx0, rx1] x [ry0, ry1] via Liang-Barsky."""
    x1, y1 = p1
    dx = p2[0] - x1
    dy = p2[1] - y1
    if np.hypot(dx, dy) < 1e-7:
        return None

    t_min = -1e6
    t_max = 1e6
    for p, q in ((-dx, x1 - rx0), (dx, rx1 - x1), (-dy, y1 - ry0), (dy, ry1 - y1)):
        if abs(p) < 1e-9:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t_min:
                    t_min = r
            else:
                if r < t_max:
                    t_max = r
            if t_min > t_max:
                return None

    return ((x1 + t_min * dx, y1 + t_min * dy), (x1 + t_max * dx, y1 + t_max * dy))


def point_to_segment_dist(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    """Return Euclidean distance from point (px, py) to segment (x0, y0)-(x1, y1)."""
    dx = x1 - x0
    dy = y1 - y0
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-9:
        return float(np.hypot(px - x0, py - y0))
    t = clamp(((px - x0) * dx + (py - y0) * dy) / len_sq, 0.0, 1.0)
    return float(np.hypot(px - (x0 + t * dx), py - (y0 + t * dy)))


def draw_diamond_node(
    painter: QPainter,
    center: QPointF,
    half_size: float = 5.5,
    fill: QColor = TEXT_PRIMARY,
    border: QColor = COBALT,
    border_width: float = 2.0,
) -> None:
    """Draw a leadlight rotated-square diamond handle centered at `center`."""
    poly = QPolygonF(
        [
            QPointF(center.x(), center.y() - half_size),
            QPointF(center.x() + half_size, center.y()),
            QPointF(center.x(), center.y() + half_size),
            QPointF(center.x() - half_size, center.y()),
        ]
    )
    painter.setBrush(QBrush(fill))
    painter.setPen(QPen(border, border_width))
    painter.drawPolygon(poly)


class DocumentCanvasItem(QGraphicsItem):
    """Renders the processed after-pixmap and clipped before-pixmap for wipe / Backspace flash."""

    def __init__(self) -> None:
        super().__init__()
        self._after: Optional[QPixmap] = None
        self._before: Optional[QPixmap] = None
        self._wipe_x: float = 0.10
        self._wipe_active: bool = False
        self._flash_original: bool = False

    def set_pixmaps(self, after: QPixmap, before: QPixmap) -> None:
        self.prepareGeometryChange()
        self._after = after
        self._before = before
        self.update()

    def clear(self) -> None:
        self.prepareGeometryChange()
        self._after = None
        self._before = None
        self._flash_original = False
        self.update()

    def set_wipe_state(self, active: bool, wipe_x: float) -> None:
        self._wipe_active = active
        self._wipe_x = clamp(wipe_x, 0.0, 1.0)
        self.update()

    def set_flash_original(self, flash: bool) -> None:
        if self._flash_original != flash:
            self._flash_original = flash
            self.update()

    def has_image(self) -> bool:
        return self._after is not None and not self._after.isNull()

    def image_size(self) -> Tuple[int, int]:
        if not self.has_image():
            return 0, 0
        return self._after.width(), self._after.height()

    def boundingRect(self) -> QRectF:
        if not self.has_image():
            return QRectF(0, 0, 0, 0)
        return QRectF(0, 0, float(self._after.width()), float(self._after.height()))

    def paint(
        self,
        painter: QPainter,
        _option: QStyleOptionGraphicsItem,
        _widget: Optional[QWidget] = None,
    ) -> None:
        if not self.has_image():
            return

        rect = self.boundingRect()
        if self._flash_original and self._before is not None and not self._before.isNull():
            painter.drawPixmap(rect, self._before, QRectF(self._before.rect()))
            return

        if self._wipe_active and self._before is not None and not self._before.isNull():
            split_x = rect.width() * self._wipe_x
            # Left side: Before (Raw Original)
            painter.save()
            painter.setClipRect(QRectF(0.0, 0.0, split_x, rect.height()))
            painter.drawPixmap(rect, self._before, QRectF(self._before.rect()))
            painter.restore()
            # Right side: After (Restored)
            painter.save()
            painter.setClipRect(QRectF(split_x, 0.0, rect.width() - split_x, rect.height()))
            painter.drawPixmap(rect, self._after, QRectF(self._after.rect()))
            painter.restore()
            return

        painter.drawPixmap(rect, self._after, QRectF(self._after.rect()))
