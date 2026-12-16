"""Interactive QGraphicsView viewport with context-sensitive Leadlight overlays and Touch-Up input."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFocusEvent,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView, QToolTip, QWidget

from pipeline import HIGHLIGHT_PALETTE_RGB, compute_perspective_transform, is_valid_perspective_quad
from state import (
    DEFAULT_CROP_BOX,
    DEFAULT_PERSPECTIVE_QUAD,
    PageState,
    clamp,
    resize_crop_box_with_aspect,
    resolve_crop_aspect_ratio,
    stroke_crop_to_leaf,
)
from widgets.canvas_item import (
    AMBER_WARN,
    BORDER_VELLUM,
    COBALT,
    PANEL_BG,
    PURPLE_CROP,
    TEXT_MUTED,
    TEXT_PRIMARY,
    DocumentCanvasItem,
    bgr_to_pixmap,
    clip_infinite_line_to_rect,
    draw_diamond_node,
    gray_to_pixmap,
    point_to_segment_dist,
)
from widgets.common import BORDER_HOVER, SUPPORTED_EXTENSIONS


def _draw_stroked_path(
    painter: QPainter,
    path: QPainterPath,
    width: float,
    cap: Qt.PenCapStyle = Qt.PenCapStyle.RoundCap,
    join: Qt.PenJoinStyle = Qt.PenJoinStyle.RoundJoin,
) -> None:
    stroker = QPainterPathStroker()
    stroker.setWidth(width)
    stroker.setCapStyle(cap)
    stroker.setJoinStyle(join)
    painter.drawPath(stroker.createStroke(path).simplified())


class RestorationGraphicsView(QGraphicsView):
    """Hardware-friendly QGraphicsView with context-sensitive Leadlight overlays & brush input."""

    file_dropped = Signal(str)
    zoom_changed = Signal(float)
    crop_changed = Signal(list)
    reset_crop_requested = Signal()
    perspective_changed = Signal(list)
    brush_stroke_added = Signal(str, dict)
    brush_wheel_step_requested = Signal(int)
    touchup_mark_selected = Signal(int)
    touchup_mark_deleted = Signal(int)

    HANDLE_HIT_PX = 14.0

    CROP_CURSORS = {
        "tl": Qt.CursorShape.SizeFDiagCursor,
        "br": Qt.CursorShape.SizeFDiagCursor,
        "tr": Qt.CursorShape.SizeBDiagCursor,
        "bl": Qt.CursorShape.SizeBDiagCursor,
        "l": Qt.CursorShape.SizeHorCursor,
        "r": Qt.CursorShape.SizeHorCursor,
        "t": Qt.CursorShape.SizeVerCursor,
        "b": Qt.CursorShape.SizeVerCursor,
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("RestorationCanvas")
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._doc_item = DocumentCanvasItem()
        self._scene.addItem(self._doc_item)

        # Overlay & interaction state
        self._active_panel: str = ""
        self._wipe_x: float = 0.10
        self._flash_original: bool = False
        self._hold_preview: bool = False
        self._crop_box: List[float] = list(DEFAULT_CROP_BOX)
        self._crop_aspect: str = "free"
        self._crop_aspect_landscape: bool = False
        self._perspective_quad: List[List[float]] = [list(p) for p in DEFAULT_PERSPECTIVE_QUAD]
        self._show_deskew_grid: bool = True
        self._content_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

        # Brush & highlight state (panel == "touchup")
        self._brush_mode: str = "inpaint"  # "inpaint" | "ink_boost" | "highlight"
        self._brush_radius: float = 0.018
        self._brush_strength: float = 0.55
        self._hl_shape: str = "line"  # "line" | "box"
        self._hl_fill: bool = False
        self._hl_color: str = "yellow"
        self._hl_thickness: float = 0.016
        self._brush_cursor_norm: Optional[Tuple[float, float]] = None
        self._active_stroke: List[List[float]] = []
        self._touchup_strokes: Dict[str, List[Dict[str, Any]]] = {
            "inpaint": [],
            "ink_boost": [],
            "highlight": [],
        }
        self._selected_touchup_idx: Optional[int] = None
        self._hover_touchup_idx: Optional[int] = None

        # Drag & pan tracking (Middle button or Shift + Left-drag)
        self._shift_panning: bool = False
        self._pan_active: bool = False
        self._pan_start: QPoint = QPoint()
        self._drag_kind: Optional[str] = None
        self._drag_target: Any = None
        self._hover_handle: Optional[Tuple[str, Any]] = None
        self._zoom_factor: float = 1.0
        self._view_center_offset: Optional[QPointF] = None
        self._cached_before_src: Optional[np.ndarray] = None
        self._cached_before_pm: Optional[QPixmap] = None

    # --- Public configuration setters ---

    def _is_wipe_visible(self) -> bool:
        return (not self._hold_preview) and self._active_panel in ("", "light")

    def _bottom_bar_y(self, bar_h: float = 44.0) -> float:
        """Compute static vertical Y for bottom framing controls in the default Fit state."""
        vp_w = float(self.viewport().width())
        vp_h = float(self.viewport().height())
        img_w, img_h = self._doc_item.image_size()
        if img_w > 0 and img_h > 0:
            margin = max(img_w, img_h) * 0.05
            bot_margin = margin * 2.3
            box_w = float(img_w) + 2.0 * margin
            box_h = float(img_h) + margin + bot_margin
            s_fit = min(vp_w / max(box_w, 1.0), vp_h / max(box_h, 1.0))
            fitted_bottom = vp_h * 0.5 + (0.5 * float(img_h) - 0.5 * (bot_margin - margin)) * s_fit
            gap_y = vp_h - fitted_bottom
            bar_y = fitted_bottom + (gap_y - bar_h) * 0.5
        else:
            bar_y = vp_h - bar_h - 14.0
        return clamp(bar_y, 8.0, max(8.0, vp_h - bar_h - 10.0))

    def _crop_reset_pill_rect(self) -> QRectF:
        """Return static centered rect for the floating secondary '↺ Reset Crop' button."""
        vp_w = float(self.viewport().width())
        btn_w = 104.0
        btn_h = 26.0
        bar_y = self._bottom_bar_y(28.0) + 1.0
        return QRectF((vp_w - btn_w) * 0.5, bar_y, btn_w, btn_h)

    def reset_wipe(self) -> None:
        self._wipe_x = 0.10
        self._doc_item.set_wipe_state(self._is_wipe_visible(), self._wipe_x)
        self.viewport().update()

    def set_rendered_images(
        self,
        after_gray: np.ndarray,
        before_bgr: np.ndarray,
        fit: bool = False,
    ) -> None:
        prev_size = self._doc_item.image_size()
        if not fit and prev_size != (0, 0) and self._view_center_offset is None:
            old_center = self.mapToScene(self.viewport().rect().center())
            self._view_center_offset = QPointF(
                old_center.x() - prev_size[0] * 0.5,
                old_center.y() - prev_size[1] * 0.5,
            )
        after_pm = gray_to_pixmap(after_gray)
        if before_bgr is self._cached_before_src and self._cached_before_pm is not None:
            before_pm = self._cached_before_pm
        else:
            before_pm = bgr_to_pixmap(before_bgr)
            self._cached_before_src = before_bgr
            self._cached_before_pm = before_pm
        self._doc_item.set_pixmaps(after_pm, before_pm)
        rect = self._doc_item.boundingRect()
        pad = max(rect.width(), rect.height()) * 0.25
        self._scene.setSceneRect(rect.adjusted(-pad, -pad, pad, pad))
        self._doc_item.set_wipe_state(self._is_wipe_visible(), self._wipe_x)
        new_w, new_h = self._doc_item.image_size()
        if fit or prev_size == (0, 0):
            self.fit_to_window()
        elif new_w > 0 and new_h > 0 and self._view_center_offset is not None:
            self.centerOn(
                new_w * 0.5 + self._view_center_offset.x(),
                new_h * 0.5 + self._view_center_offset.y(),
            )
        self.viewport().update()

    def set_active_panel(self, panel_id: str) -> None:
        was_wipe = self._is_wipe_visible()
        self._active_panel = panel_id
        self._drag_kind = None
        self._hover_handle = None
        self._active_stroke = []
        if not was_wipe and self._is_wipe_visible():
            self._wipe_x = 0.10
        self._doc_item.set_wipe_state(self._is_wipe_visible(), self._wipe_x)
        self._update_cursor()
        self.viewport().update()

    def set_hold_preview(self, active: bool) -> None:
        self._hold_preview = bool(active)
        self._doc_item.set_wipe_state(self._is_wipe_visible(), self._wipe_x)
        self._update_cursor()
        self.viewport().update()

    def set_overlay_geometry(
        self,
        crop_box: List[float],
        perspective_quad: List[List[float]],
        show_deskew_grid: bool,
        content_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        crop_aspect: str = "free",
        crop_aspect_landscape: bool = False,
    ) -> None:
        self._crop_box = list(crop_box)
        self._crop_aspect = str(crop_aspect or "free")
        self._crop_aspect_landscape = bool(crop_aspect_landscape)
        self._perspective_quad = [list(p) for p in perspective_quad]
        self._show_deskew_grid = show_deskew_grid
        self._content_rect = content_rect
        self.viewport().update()

    def set_touchup_marks(
        self,
        inpaint: List[Dict[str, Any]],
        ink_boost: List[Dict[str, Any]],
        highlight: List[Dict[str, Any]],
        selected_idx: Optional[int] = None,
    ) -> None:
        self._touchup_strokes = {
            "inpaint": list(inpaint),
            "ink_boost": list(ink_boost),
            "highlight": list(highlight),
        }
        self._selected_touchup_idx = selected_idx
        active_len = len(self._touchup_strokes.get(self._brush_mode, []))
        if self._hover_touchup_idx is not None and self._hover_touchup_idx >= active_len:
            self._hover_touchup_idx = None
        self._update_cursor()
        self.viewport().update()

    def set_brush_settings(
        self,
        mode: str,
        radius: float,
        strength: float,
        hl_shape: str = "line",
        hl_fill: bool = False,
        hl_color: str = "yellow",
        hl_thickness: float = 0.016,
    ) -> None:
        if mode != self._brush_mode:
            self._hover_touchup_idx = None
        self._brush_mode = mode
        self._brush_radius = radius
        self._brush_strength = strength
        self._hl_shape = hl_shape
        self._hl_fill = bool(hl_fill)
        self._hl_color = hl_color
        self._hl_thickness = hl_thickness
        self._update_cursor()
        self.viewport().update()

    def set_flash_original(self, flash: bool) -> None:
        self._flash_original = flash
        self._doc_item.set_flash_original(flash)
        self.viewport().update()

    def clear(self) -> None:
        self._doc_item.clear()
        self._scene.setSceneRect(QRectF(0, 0, 0, 0))
        self.resetTransform()
        self._zoom_factor = 1.0
        self._wipe_x = 0.10
        self._drag_kind = None
        self._hover_handle = None
        self._active_stroke = []
        self._brush_cursor_norm = None
        self._flash_original = False
        self._hold_preview = False
        self._shift_panning = False
        self._pan_active = False
        self._view_center_offset = None
        self._cached_before_src = None
        self._cached_before_pm = None
        self.zoom_changed.emit(1.0)
        self.viewport().update()

    # --- Zoom & view helpers ---

    def _apply_zoom_factor(self, factor: float) -> None:
        if not self._doc_item.has_image():
            return
        next_zoom = self._zoom_factor * factor
        if next_zoom < 0.08 or next_zoom > 16.0:
            return
        self.scale(factor, factor)
        self._zoom_factor = self.transform().m11()
        self._view_center_offset = None
        self.zoom_changed.emit(self._zoom_factor)
        self.viewport().update()

    def zoom_in(self) -> None:
        self._apply_zoom_factor(1.2)

    def zoom_out(self) -> None:
        self._apply_zoom_factor(1.0 / 1.2)

    def fit_to_window(self) -> None:
        if not self._doc_item.has_image():
            return
        self.resetTransform()
        rect = self._doc_item.boundingRect()
        margin = max(rect.width(), rect.height()) * 0.05
        bot_margin = margin * 2.3 if self._active_panel == "crop" else margin
        self.fitInView(
            rect.adjusted(-margin, -margin, margin, bot_margin),
            Qt.AspectRatioMode.KeepAspectRatio,
        )
        self._zoom_factor = self.transform().m11()
        self._view_center_offset = None
        self.zoom_changed.emit(self._zoom_factor)
        self.viewport().update()

    def set_zoom_100(self) -> None:
        if not self._doc_item.has_image():
            return
        self.resetTransform()
        self._zoom_factor = 1.0
        self.centerOn(self._doc_item)
        self._view_center_offset = QPointF(0.0, 0.0)
        self.zoom_changed.emit(1.0)
        self.viewport().update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._view_center_offset = None

    # --- Coordinate conversion helpers ---

    def _norm_to_vp(self, nx: float, ny: float) -> QPointF:
        w, h = self._doc_item.image_size()
        return QPointF(self.mapFromScene(QPointF(nx * w, ny * h)))

    def _vp_to_norm(self, vp_pt: QPointF, clamp_bounds: bool = True) -> Tuple[float, float]:
        w, h = self._doc_item.image_size()
        if w <= 0 or h <= 0:
            return 0.0, 0.0
        scene_pt = self.mapToScene(vp_pt.toPoint())
        nx = scene_pt.x() / float(w)
        ny = scene_pt.y() / float(h)
        if clamp_bounds:
            nx = clamp(nx, 0.0, 1.0)
            ny = clamp(ny, 0.0, 1.0)
        return nx, ny

    def _vp_to_content_norm(
        self,
        vp_pt: QPointF,
        clamp_bounds: bool = True,
        pad: float = 0.0,
    ) -> Tuple[float, float]:
        """Map viewport point into inner cropped-leaf [0, 1] coordinates (excluding white margins)."""
        nx, ny = self._vp_to_norm(vp_pt, clamp_bounds=False)
        cx0, cy0, cx1, cy1 = self._content_rect
        cw = max(1e-5, cx1 - cx0)
        ch = max(1e-5, cy1 - cy0)
        ux = (nx - cx0) / cw
        uy = (ny - cy0) / ch
        if clamp_bounds:
            ux = clamp(ux, -pad, 1.0 + pad)
            uy = clamp(uy, -pad, 1.0 + pad)
        return ux, uy

    def _content_norm_to_vp(self, ux: float, uy: float) -> QPointF:
        cx0, cy0, cx1, cy1 = self._content_rect
        nx = cx0 + ux * (cx1 - cx0)
        ny = cy0 + uy * (cy1 - cy0)
        return self._norm_to_vp(nx, ny)

    def _leaf_longest_px(self) -> float:
        w, h = self._doc_item.image_size()
        if w <= 0 or h <= 0:
            return 1.0
        mx0, my0, mx1, my1 = self._content_rect
        cw = max(1.0, w * (mx1 - mx0))
        ch = max(1.0, h * (my1 - my0))
        bx0, by0, bx1, by1 = self._crop_box
        lw = cw / max(1e-4, bx1 - bx0)
        lh = ch / max(1e-4, by1 - by0)
        return max(1.0, lw, lh)

    def crop_to_leaf_radius_scale(self) -> float:
        w, h = self._doc_item.image_size()
        if w <= 0 or h <= 0:
            return 1.0
        mx0, my0, mx1, my1 = self._content_rect
        content_longest = max(1.0, w * (mx1 - mx0), h * (my1 - my0))
        return content_longest / self._leaf_longest_px()

    def _leaf_norm_to_vp(self, sx: float, sy: float) -> QPointF:
        bx0, by0, bx1, by1 = self._crop_box
        ux = (sx - bx0) / max(1e-5, bx1 - bx0)
        uy = (sy - by0) / max(1e-5, by1 - by0)
        return self._content_norm_to_vp(ux, uy)

    def _stroke_intersects_crop(self, st: Dict[str, Any], pad_norm: float = 0.05) -> bool:
        bx0, by0, bx1, by1 = self._crop_box
        bw = max(1e-5, bx1 - bx0)
        bh = max(1e-5, by1 - by0)
        r_leaf = float(st.get("radius", 0.016))
        px = max(pad_norm * bw, r_leaf)
        py = max(pad_norm * bh, r_leaf)
        if "box" in st:
            sx0, sy0, sx1, sy1 = st["box"]
            return not (
                max(sx0, sx1) < bx0 - px
                or min(sx0, sx1) > bx1 + px
                or max(sy0, sy1) < by0 - py
                or min(sy0, sy1) > by1 + py
            )
        if "p0" in st and "p1" in st:
            p0, p1 = st["p0"], st["p1"]
            return not (
                max(p0[0], p1[0]) < bx0 - px
                or min(p0[0], p1[0]) > bx1 + px
                or max(p0[1], p1[1]) < by0 - py
                or min(p0[1], p1[1]) > by1 + py
            )
        pts = st.get("points") or []
        if not pts:
            return False
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        return not (
            max(xs) < bx0 - px
            or min(xs) > bx1 + px
            or max(ys) < by0 - py
            or min(ys) > by1 + py
        )

    def _image_vp_rect(self) -> QRectF:
        tl = self._norm_to_vp(0.0, 0.0)
        br = self._norm_to_vp(1.0, 1.0)
        return QRectF(tl, br).normalized()

    def _has_custom_crop(self) -> bool:
        return any(abs(c - d) > 1e-3 for c, d in zip(self._crop_box, DEFAULT_CROP_BOX))

    def _has_custom_perspective(self) -> bool:
        return any(
            abs(cur[0] - ident[0]) > 1e-3 or abs(cur[1] - ident[1]) > 1e-3
            for cur, ident in zip(self._perspective_quad, DEFAULT_PERSPECTIVE_QUAD)
        )

    # --- Drag & Drop files onto center viewport ---

    @staticmethod
    def _extract_image_path(mime_data) -> Optional[str]:
        if not mime_data.hasUrls():
            return None
        for url in mime_data.urls():
            if url.isLocalFile():
                local = url.toLocalFile()
                if Path(local).suffix.lower() in SUPPORTED_EXTENSIONS:
                    return local
        return None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._extract_image_path(event.mimeData()) is not None:
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._extract_image_path(event.mimeData()) is not None:
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        path = self._extract_image_path(event.mimeData())
        if path is not None:
            event.acceptProposedAction()
            self.file_dropped.emit(path)
            return
        event.ignore()

    # --- Wheel, Keyboard & Mouse interaction ---

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self._doc_item.has_image():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and self._active_panel == "touchup":
            self.brush_wheel_step_requested.emit(1 if delta > 0 else -1)
            event.accept()
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self._apply_zoom_factor(factor)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Shift and not event.isAutoRepeat():
            self._shift_panning = True
            self._update_cursor()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Backspace:
            if not event.isAutoRepeat():
                self.set_flash_original(True)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Shift and not event.isAutoRepeat():
            self._shift_panning = False
            self._update_cursor()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Backspace:
            if not event.isAutoRepeat():
                self.set_flash_original(False)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self._shift_panning = False
        self._pan_active = False
        if self._flash_original:
            self.set_flash_original(False)
        self._update_cursor()
        super().focusOutEvent(event)

    def _crop_handle_positions(self) -> Dict[str, Tuple[float, float]]:
        x0, y0, x1, y1 = self._crop_box
        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        return {
            "tl": (x0, y0),
            "t": (mx, y0),
            "tr": (x1, y0),
            "r": (x1, my),
            "br": (x1, y1),
            "b": (mx, y1),
            "bl": (x0, y1),
            "l": (x0, my),
        }

    def _hit_test_overlay(self, vp_pt: QPointF) -> Optional[Tuple[str, Any]]:
        if not self._doc_item.has_image() or self._hold_preview or self._flash_original:
            return None

        if self._is_wipe_visible():
            img_rect = self._image_vp_rect()
            wipe_vp_x = self._norm_to_vp(self._wipe_x, 0.5).x()
            if abs(vp_pt.x() - wipe_vp_x) <= 18.0 and (
                img_rect.top() - 20 <= vp_pt.y() <= img_rect.bottom() + 20
            ):
                return ("wipe", None)
            return None

        if self._active_panel == "deskew":
            for idx, (nx, ny) in enumerate(self._perspective_quad[:4]):
                hp = self._norm_to_vp(nx, ny)
                if np.hypot(vp_pt.x() - hp.x(), vp_pt.y() - hp.y()) <= self.HANDLE_HIT_PX + 2:
                    return ("pin", idx)
            return None

        if self._active_panel == "crop":
            if self._has_custom_crop() and self._crop_reset_pill_rect().contains(vp_pt):
                return ("crop_reset", None)
            for name, (nx, ny) in self._crop_handle_positions().items():
                hp = self._norm_to_vp(nx, ny)
                if np.hypot(vp_pt.x() - hp.x(), vp_pt.y() - hp.y()) <= self.HANDLE_HIT_PX:
                    return ("crop", name)
            return None

        return None

    def _update_cursor(self) -> None:
        if self._pan_active:
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._shift_panning and self._doc_item.has_image():
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            return
        if self._active_panel == "touchup" and self._doc_item.has_image() and not self._hold_preview:
            if self._hover_touchup_idx is not None and self._drag_kind != "brush":
                self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
                return
            self.viewport().setCursor(Qt.CursorShape.BlankCursor)
            return
        active_hit = (self._drag_kind, self._drag_target) if self._drag_kind else self._hover_handle
        if active_hit is not None:
            kind, target = active_hit
            if kind == "wipe":
                self.viewport().setCursor(Qt.CursorShape.SizeHorCursor)
                return
            if kind == "crop_reset":
                self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
                return
            if kind == "crop" and target in self.CROP_CURSORS:
                self.viewport().setCursor(self.CROP_CURSORS[target])
                return
            if kind == "pin":
                self.viewport().setCursor(
                    Qt.CursorShape.ClosedHandCursor if self._drag_kind else Qt.CursorShape.OpenHandCursor
                )
                return
        if self._doc_item.has_image():
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            return
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._doc_item.has_image():
            if self._active_panel == "deskew" and not self._hold_preview:
                hit = self._hit_test_overlay(event.position())
                if hit is not None and hit[0] == "pin":
                    idx = int(hit[1])
                    self._perspective_quad[idx] = list(DEFAULT_PERSPECTIVE_QUAD[idx])
                    self.perspective_changed.emit([list(p) for p in self._perspective_quad])
                    self.viewport().update()
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def _hit_test_touchup_mark(self, vp_pt: QPointF) -> Optional[int]:
        strokes = self._touchup_strokes.get(self._brush_mode, [])
        if not strokes or not self._doc_item.has_image():
            return None
        content_vp = QRectF(
            self._content_norm_to_vp(0.0, 0.0), self._content_norm_to_vp(1.0, 1.0)
        ).normalized()
        if not content_vp.adjusted(-16.0, -16.0, 16.0, 16.0).contains(vp_pt):
            return None
        leaf_longest = self._leaf_longest_px()
        px, py = vp_pt.x(), vp_pt.y()

        for idx in range(len(strokes) - 1, -1, -1):
            st = strokes[idx]
            if not self._stroke_intersects_crop(st):
                continue
            rad_vp = max(5.0, float(st.get("radius", 0.016)) * leaf_longest * self._zoom_factor)
            if self._brush_mode == "highlight":
                shape = str(st.get("shape", "line")).lower()
                if shape == "box":
                    bx0, by0, bx1, by1 = st.get("box", [0.0, 0.0, 0.0, 0.0])
                    p0 = self._leaf_norm_to_vp(min(bx0, bx1), min(by0, by1))
                    p1 = self._leaf_norm_to_vp(max(bx0, bx1), max(by0, by1))
                    rect = QRectF(p0, p1).normalized()
                    if bool(st.get("fill", False)):
                        if rect.adjusted(-4.0, -4.0, 4.0, 4.0).contains(vp_pt):
                            return idx
                    else:
                        tol = rad_vp + 4.0
                        outer = rect.adjusted(-tol, -tol, tol, tol)
                        inner = rect.adjusted(tol, tol, -tol, -tol)
                        if outer.contains(vp_pt) and (
                            inner.width() <= 0 or inner.height() <= 0 or not inner.contains(vp_pt)
                        ):
                            return idx
                else:
                    p0_n = st.get("p0") or (st.get("points") or [[0.0, 0.0]])[0]
                    p1_n = st.get("p1") or (st.get("points") or [p0_n])[-1]
                    vp0 = self._leaf_norm_to_vp(p0_n[0], p0_n[1])
                    vp1 = self._leaf_norm_to_vp(p1_n[0], p1_n[1])
                    if point_to_segment_dist(px, py, vp0.x(), vp0.y(), vp1.x(), vp1.y()) <= rad_vp + 4.0:
                        return idx
            else:
                pts = st.get("points") or []
                if not pts:
                    continue
                vp_pts = [self._leaf_norm_to_vp(pt[0], pt[1]) for pt in pts]
                if len(vp_pts) == 1:
                    if np.hypot(px - vp_pts[0].x(), py - vp_pts[0].y()) <= rad_vp + 4.0:
                        return idx
                else:
                    for a, b in zip(vp_pts[:-1], vp_pts[1:]):
                        if point_to_segment_dist(px, py, a.x(), a.y(), b.x(), b.y()) <= rad_vp + 4.0:
                            return idx
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        vp_pt = event.position()
        shift_mod = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self._shift_panning = shift_mod

        # Pan via Middle-Drag or Shift + Left-Drag in ANY tool
        if (
            event.button() == Qt.MouseButton.MiddleButton
            or (event.button() == Qt.MouseButton.LeftButton and shift_mod)
        ):
            self._pan_active = True
            self._pan_start = vp_pt.toPoint()
            self._update_cursor()
            event.accept()
            return

        if (
            event.button() == Qt.MouseButton.RightButton
            and self._doc_item.has_image()
            and self._active_panel == "touchup"
            and not self._hold_preview
        ):
            hit_idx = self._hit_test_touchup_mark(vp_pt)
            if hit_idx is not None:
                QToolTip.hideText()
                self._hover_touchup_idx = None
                self.touchup_mark_deleted.emit(hit_idx)
                event.accept()
                return

        if event.button() == Qt.MouseButton.LeftButton and self._doc_item.has_image():
            hit = self._hit_test_overlay(vp_pt)
            if hit is not None:
                if hit[0] == "crop_reset":
                    self.reset_crop_requested.emit()
                    event.accept()
                    return
                self._drag_kind, self._drag_target = hit
                self._update_cursor()
                event.accept()
                return

            if self._active_panel == "touchup" and not self._hold_preview:
                hit_idx = self._hit_test_touchup_mark(vp_pt)
                if hit_idx is not None:
                    self._selected_touchup_idx = hit_idx
                    self.touchup_mark_selected.emit(hit_idx)
                    self.viewport().update()
                    event.accept()
                    return

                if self._selected_touchup_idx is not None:
                    self._selected_touchup_idx = None
                    self.touchup_mark_selected.emit(-1)

                r_crop = self._brush_radius / max(1e-4, self.crop_to_leaf_radius_scale())
                edge_pad = 0.0 if self._brush_mode == "highlight" else min(0.04, r_crop * 0.9)
                ux, uy = self._vp_to_content_norm(vp_pt, clamp_bounds=True, pad=edge_pad)
                self._hover_touchup_idx = None
                self._drag_kind = "brush"
                self._active_stroke = [[round(ux, 4), round(uy, 4)]]
                self._update_cursor()
                self.viewport().update()
                event.accept()
                return

            # Plain Left-Click + Drag anywhere else pans the image directly (hand cursor)
            self._pan_active = True
            self._pan_start = vp_pt.toPoint()
            self._update_cursor()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        vp_pt = event.position()
        self._shift_panning = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)

        if self._pan_active:
            delta = vp_pt.toPoint() - self._pan_start
            self._pan_start = vp_pt.toPoint()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._view_center_offset = None
            self.viewport().update()
            event.accept()
            return

        if self._doc_item.has_image():
            nx, ny = self._vp_to_norm(vp_pt, clamp_bounds=True)
            if self._active_panel == "touchup":
                raw_nx, raw_ny = self._vp_to_norm(vp_pt, clamp_bounds=False)
                self._brush_cursor_norm = (raw_nx, raw_ny)

            if self._drag_kind == "wipe":
                self._wipe_x = 0.0 if nx < 0.03 else (1.0 if nx > 0.97 else nx)
                self._doc_item.set_wipe_state(True, self._wipe_x)
                self.viewport().update()
                event.accept()
                return

            if self._drag_kind == "crop":
                w, h = self._doc_item.image_size()
                ratio = resolve_crop_aspect_ratio(
                    self._crop_aspect, self._crop_aspect_landscape, w, h
                )
                self._crop_box = resize_crop_box_with_aspect(
                    self._crop_box, str(self._drag_target), nx, ny, ratio, w, h
                )
                self.crop_changed.emit(list(self._crop_box))
                self.viewport().update()
                event.accept()
                return

            if self._drag_kind == "pin":
                idx = int(self._drag_target)
                self._perspective_quad[idx] = [round(nx, 4), round(ny, 4)]
                self.perspective_changed.emit([list(p) for p in self._perspective_quad])
                self.viewport().update()
                event.accept()
                return

            if self._drag_kind == "brush":
                r_crop = self._brush_radius / max(1e-4, self.crop_to_leaf_radius_scale())
                edge_pad = 0.0 if self._brush_mode == "highlight" else min(0.04, r_crop * 0.9)
                ux, uy = self._vp_to_content_norm(vp_pt, clamp_bounds=True, pad=edge_pad)
                if self._brush_mode == "highlight":
                    if len(self._active_stroke) >= 2:
                        self._active_stroke[1] = [round(ux, 4), round(uy, 4)]
                    else:
                        self._active_stroke.append([round(ux, 4), round(uy, 4)])
                elif not self._active_stroke or (
                    np.hypot(ux - self._active_stroke[-1][0], uy - self._active_stroke[-1][1]) > 0.0025
                ):
                    self._active_stroke.append([round(ux, 4), round(uy, 4)])
                self.viewport().update()
                event.accept()
                return

            # Hover feedback
            prev_handle = self._hover_handle
            self._hover_handle = self._hit_test_overlay(vp_pt)
            if self._active_panel == "touchup":
                prev_hover = self._hover_touchup_idx
                self._hover_touchup_idx = (
                    self._hit_test_touchup_mark(vp_pt)
                    if (not self._hold_preview and not self._flash_original)
                    else None
                )
                if self._hover_touchup_idx is not None:
                    QToolTip.showText(
                        event.globalPosition().toPoint(),
                        "Click to select & adjust sliders  •  Right-click to delete",
                        self.viewport(),
                    )
                elif prev_hover is not None:
                    QToolTip.hideText()
                self._update_cursor()
                self.viewport().update()
            else:
                self._hover_touchup_idx = None
                self._update_cursor()
                if self._hover_handle != prev_handle:
                    self.viewport().update()

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._shift_panning = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if self._pan_active and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
        ):
            self._pan_active = False
            self._update_cursor()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._drag_kind is not None:
            if self._drag_kind == "brush" and self._active_stroke:
                if self._brush_mode == "highlight":
                    p0 = self._active_stroke[0]
                    p1 = self._active_stroke[-1]
                    self._active_stroke = []
                    if self._hl_shape == "box":
                        x0, x1 = sorted((p0[0], p1[0]))
                        y0, y1 = sorted((p0[1], p1[1]))
                        if (x1 - x0) >= 0.004 and (y1 - y0) >= 0.004:
                            stroke = {
                                "shape": "box",
                                "box": [x0, y0, x1, y1],
                                "fill": bool(self._hl_fill),
                                "radius": round(self._hl_thickness, 5),
                                "color": self._hl_color,
                            }
                            self.brush_stroke_added.emit(
                                "highlight",
                                stroke_crop_to_leaf(stroke, self._crop_box, 1.0),
                            )
                    else:
                        if np.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 0.003 or len(p0) == 2:
                            stroke = {
                                "shape": "line",
                                "p0": p0,
                                "p1": p1,
                                "radius": round(self._hl_thickness, 5),
                                "color": self._hl_color,
                            }
                            self.brush_stroke_added.emit(
                                "highlight",
                                stroke_crop_to_leaf(stroke, self._crop_box, 1.0),
                            )
                else:
                    stroke = {
                        "points": list(self._active_stroke),
                        "radius": round(self._brush_radius, 5),
                    }
                    if self._brush_mode == "ink_boost":
                        stroke["strength"] = round(self._brush_strength, 3)
                    self._active_stroke = []
                    self.brush_stroke_added.emit(
                        self._brush_mode,
                        stroke_crop_to_leaf(stroke, self._crop_box, 1.0),
                    )
            self._drag_kind = None
            self._drag_target = None
            self._hover_handle = self._hit_test_overlay(event.position())
            self._update_cursor()
            self.viewport().update()
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._brush_cursor_norm = None
        if self._hover_touchup_idx is not None:
            self._hover_touchup_idx = None
            QToolTip.hideText()
        if self._active_panel == "touchup":
            self.viewport().update()
        super().leaveEvent(event)

    # --- Custom Leadlight Overlays in drawForeground() ---

    def _draw_top_badge(self, painter: QPainter, text: str, width: float) -> None:
        badge = QRectF(self.viewport().width() * 0.5 - width * 0.5, 14.0, width, 26.0)
        painter.setBrush(QColor(18, 18, 20, 220))
        painter.setPen(QPen(COBALT, 1.5))
        painter.drawRoundedRect(badge, 4.0, 4.0)
        painter.setPen(TEXT_PRIMARY)
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_crop_veil(self, painter: QPainter, img_rect: QRectF, alpha: int = 210) -> QRectF:
        x0, y0, x1, y1 = self._crop_box
        crop_rect = QRectF(self._norm_to_vp(x0, y0), self._norm_to_vp(x1, y1)).normalized()
        outer_path = QPainterPath()
        outer_path.addRect(img_rect)
        inner_path = QPainterPath()
        inner_path.addRect(crop_rect)
        painter.fillPath(outer_path.subtracted(inner_path), QColor(14, 14, 16, alpha))
        return crop_rect

    def _draw_static_orthogonal_grid(self, painter: QPainter, img_rect: QRectF) -> None:
        """Draw stationary orthogonal horizontal/vertical reference grid for 1. Rotate."""
        w, h = self._doc_item.image_size()
        vp_w = float(self.viewport().width())
        vp_h = float(self.viewport().height())
        if w <= 0 or h <= 0:
            return

        clip_x0 = max(0.0, img_rect.left())
        clip_y0 = max(0.0, img_rect.top())
        clip_x1 = min(vp_w, img_rect.right())
        clip_y1 = min(vp_h, img_rect.bottom())
        if clip_x1 <= clip_x0 + 2.0 or clip_y1 <= clip_y0 + 2.0:
            return

        step = max(18.0, min(vp_w, vp_h) * 0.055)
        cx = vp_w * 0.5
        cy = vp_h * 0.5
        major_pen = QPen(QColor(45, 108, 223, 110), 1.0, Qt.PenStyle.DashLine)
        minor_pen = QPen(QColor(45, 108, 223, 55), 1.0, Qt.PenStyle.DashLine)

        k_min_x = int(np.floor((clip_x0 - cx) / step))
        k_max_x = int(np.ceil((clip_x1 - cx) / step))
        for k in range(k_min_x, k_max_x + 1):
            x = cx + k * step
            if clip_x0 <= x <= clip_x1:
                painter.setPen(major_pen if (k % 2 == 0) else minor_pen)
                painter.drawLine(QPointF(x, clip_y0), QPointF(x, clip_y1))

        k_min_y = int(np.floor((clip_y0 - cy) / step))
        k_max_y = int(np.ceil((clip_y1 - cy) / step))
        for k in range(k_min_y, k_max_y + 1):
            y = cy + k * step
            if clip_y0 <= y <= clip_y1:
                painter.setPen(major_pen if (k % 2 == 0) else minor_pen)
                painter.drawLine(QPointF(clip_x0, y), QPointF(clip_x1, y))

    def _draw_projective_deskew_grid(self, painter: QPainter, img_rect: QRectF) -> None:
        """Draw stationary viewport-anchored projective grid lines so panning slides text onto lines."""
        quad = self._perspective_quad[:4]
        w, h = self._doc_item.image_size()
        vp_w = float(self.viewport().width())
        vp_h = float(self.viewport().height())
        if w <= 0 or h <= 0:
            return

        base_w = float(w) * self._zoom_factor
        base_h = float(h) * self._zoom_factor
        origin_x = vp_w * 0.5 - 0.5 * base_w
        origin_y = vp_h * 0.5 - 0.5 * base_h

        def _grid_to_vp(nx: float, ny: float) -> Tuple[float, float]:
            return (origin_x + nx * base_w, origin_y + ny * base_h)

        clip_x0 = max(0.0, img_rect.left())
        clip_y0 = max(0.0, img_rect.top())
        clip_x1 = min(vp_w, img_rect.right())
        clip_y1 = min(vp_h, img_rect.bottom())
        if clip_x1 <= clip_x0 + 2.0 or clip_y1 <= clip_y0 + 2.0:
            return

        if is_valid_perspective_quad(quad):
            pts_unit = np.array(
                [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32
            )
            pts_quad = np.array(quad, dtype=np.float32)
            h_inv = cv2.getPerspectiveTransform(pts_unit, pts_quad)

            def _map_uv(u: float, v: float) -> Optional[Tuple[float, float]]:
                denom = float(h_inv[2, 0] * u + h_inv[2, 1] * v + h_inv[2, 2])
                if abs(denom) < 1e-4:
                    return None
                nx = float((h_inv[0, 0] * u + h_inv[0, 1] * v + h_inv[0, 2]) / denom)
                ny = float((h_inv[1, 0] * u + h_inv[1, 1] * v + h_inv[1, 2]) / denom)
                return _grid_to_vp(nx, ny)

            inner_major_pen = QPen(QColor(45, 108, 223, 110), 1.0, Qt.PenStyle.DashLine)
            outer_major_pen = QPen(QColor(45, 108, 223, 72), 1.0, Qt.PenStyle.DashLine)
            inner_minor_pen = QPen(QColor(45, 108, 223, 55), 1.0, Qt.PenStyle.DashLine)
            outer_minor_pen = QPen(QColor(45, 108, 223, 36), 1.0, Qt.PenStyle.DashLine)

            for i in range(97):
                s = round(-2.5 + i * 0.0625, 4)
                is_major = (i % 2 == 0)
                if 0.0 < s < 1.0:
                    painter.setPen(inner_major_pen if is_major else inner_minor_pen)
                else:
                    painter.setPen(outer_major_pen if is_major else outer_minor_pen)
                pa = _map_uv(s, 0.20)
                pb = _map_uv(s, 0.80)
                if pa is not None and pb is not None:
                    seg = clip_infinite_line_to_rect(pa, pb, clip_x0, clip_y0, clip_x1, clip_y1)
                    if seg is not None:
                        painter.drawLine(QPointF(*seg[0]), QPointF(*seg[1]))

                pc = _map_uv(0.20, s)
                pd = _map_uv(0.80, s)
                if pc is not None and pd is not None:
                    seg = clip_infinite_line_to_rect(pc, pd, clip_x0, clip_y0, clip_x1, clip_y1)
                    if seg is not None:
                        painter.drawLine(QPointF(*seg[0]), QPointF(*seg[1]))
        else:
            tl, tr, br, bl = [np.array(p, dtype=np.float64) for p in quad]
            amber_major_pen = QPen(QColor(245, 158, 11, 110), 1.0, Qt.PenStyle.DashLine)
            amber_minor_pen = QPen(QColor(245, 158, 11, 55), 1.0, Qt.PenStyle.DashLine)
            for i in range(1, 16):
                painter.setPen(amber_major_pen if (i % 2 == 0) else amber_minor_pen)
                t = i / 16.0
                p_top = _grid_to_vp(*((1.0 - t) * tl + t * tr))
                p_bot = _grid_to_vp(*((1.0 - t) * bl + t * br))
                p_left = _grid_to_vp(*((1.0 - t) * tl + t * bl))
                p_right = _grid_to_vp(*((1.0 - t) * tr + t * br))
                painter.drawLine(QPointF(*p_top), QPointF(*p_bot))
                painter.drawLine(QPointF(*p_left), QPointF(*p_right))

    def _draw_active_crop_outline(self, painter: QPainter) -> None:
        """Draw subtle dashed purple crop outline in 1. Deskew and Rotate so crop remains visible."""
        if not self._has_custom_crop():
            return
        x0, y0, x1, y1 = self._crop_box
        w, h = self._doc_item.image_size()
        if w <= 0 or h <= 0:
            return

        poly_norm: List[Tuple[float, float]] = [
            (x0, y0),
            (x1, y0),
            (x1, y1),
            (x0, y1),
        ]

        if self._has_custom_perspective() and is_valid_perspective_quad(self._perspective_quad):
            tmp_page = PageState(perspective_quad=self._perspective_quad)
            persp = compute_perspective_transform(w, h, tmp_page)
            if persp is not None:
                h_mat, out_w, out_h = persp
                try:
                    h_inv = np.linalg.inv(h_mat)
                    warped_pts = np.array(
                        [
                            [x0 * out_w, y0 * out_h],
                            [x1 * out_w, y0 * out_h],
                            [x1 * out_w, y1 * out_h],
                            [x0 * out_w, y1 * out_h],
                        ],
                        dtype=np.float32,
                    ).reshape(1, 4, 2)
                    unwarped = cv2.perspectiveTransform(warped_pts, h_inv).reshape(4, 2)
                    poly_norm = [
                        (float(pt[0] / float(w)), float(pt[1] / float(h))) for pt in unwarped
                    ]
                except np.linalg.LinAlgError:
                    pass

        vp_pts = [self._norm_to_vp(nx, ny) for nx, ny in poly_norm]
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(PURPLE_CROP, 1.6, Qt.PenStyle.DashLine))
        painter.drawPolygon(QPolygonF(vp_pts))
        painter.restore()

    def _draw_leadlight_wipe_slider(self, painter: QPainter, img_rect: QRectF) -> None:
        vp_h = float(self.viewport().height())
        wipe_x = self._norm_to_vp(self._wipe_x, 0.5).x()
        top_y = max(0.0, img_rect.top())
        bot_y = min(vp_h, img_rect.bottom())
        if bot_y <= top_y:
            return

        painter.setPen(QPen(COBALT, 2.0))
        painter.drawLine(QPointF(wipe_x, top_y), QPointF(wipe_x, bot_y))

        mid_y = 0.5 * (top_y + bot_y)
        painter.save()
        painter.translate(wipe_x, mid_y)
        painter.rotate(45.0)
        painter.setBrush(QBrush(PANEL_BG))
        painter.setPen(QPen(COBALT, 2.0))
        painter.drawRect(QRectF(-9.0, -9.0, 18.0, 18.0))
        painter.restore()

        chev_pen = QPen(TEXT_PRIMARY, 1.6)
        chev_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        chev_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(chev_pen)
        painter.drawLine(QPointF(wipe_x - 2.5, mid_y - 3.2), QPointF(wipe_x - 6.0, mid_y))
        painter.drawLine(QPointF(wipe_x - 6.0, mid_y), QPointF(wipe_x - 2.5, mid_y + 3.2))
        painter.drawLine(QPointF(wipe_x + 2.5, mid_y - 3.2), QPointF(wipe_x + 6.0, mid_y))
        painter.drawLine(QPointF(wipe_x + 6.0, mid_y), QPointF(wipe_x + 2.5, mid_y + 3.2))

        badge_font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(badge_font)
        badge_y = top_y + 10.0
        badges = []
        if self._wipe_x > 0.01:
            badges.append(("BEFORE", wipe_x - 66.0))
        if self._wipe_x < 0.99:
            badges.append(("AFTER", wipe_x + 10.0))
        for label, bx in badges:
            brect = QRectF(bx, badge_y, 56.0, 20.0)
            painter.setBrush(QColor(18, 18, 20, 200))
            painter.setPen(QPen(BORDER_VELLUM, 1.0))
            painter.drawRoundedRect(brect, 3.0, 3.0)
            painter.setPen(TEXT_PRIMARY)
            painter.drawText(brect, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_saved_touchup_marks(self, painter: QPainter, leaf_longest: float) -> None:
        active_marks = self._touchup_strokes.get(self._brush_mode, [])
        content_vp = QRectF(
            self._content_norm_to_vp(0.0, 0.0), self._content_norm_to_vp(1.0, 1.0)
        ).normalized()
        painter.save()
        painter.setClipRect(content_vp.adjusted(-16.0, -16.0, 16.0, 16.0))
        for idx, st in enumerate(active_marks):
            if not self._stroke_intersects_crop(st):
                continue
            if self._brush_mode == "inpaint":
                if idx == self._selected_touchup_idx:
                    outline_pen = QPen(QColor(244, 114, 182, 245), 2.0, Qt.PenStyle.SolidLine)
                    outline_brush: QBrush | Qt.BrushStyle = QBrush(QColor(244, 114, 182, 34))
                elif idx == self._hover_touchup_idx:
                    outline_pen = QPen(QColor(249, 168, 212, 240), 1.85, Qt.PenStyle.DashLine)
                    outline_brush = Qt.BrushStyle.NoBrush
                else:
                    outline_pen = QPen(QColor(244, 114, 182, 185), 1.35, Qt.PenStyle.DashLine)
                    outline_brush = Qt.BrushStyle.NoBrush
            elif self._brush_mode == "ink_boost":
                if idx == self._selected_touchup_idx:
                    outline_pen = QPen(QColor(72, 220, 118, 245), 2.0, Qt.PenStyle.SolidLine)
                    outline_brush = QBrush(QColor(72, 220, 118, 42))
                elif idx == self._hover_touchup_idx:
                    outline_pen = QPen(QColor(134, 239, 172, 235), 1.85, Qt.PenStyle.DashLine)
                    outline_brush = Qt.BrushStyle.NoBrush
                else:
                    outline_pen = QPen(QColor(72, 220, 118, 175), 1.35, Qt.PenStyle.DashLine)
                    outline_brush = Qt.BrushStyle.NoBrush
            else:
                ckey = str(st.get("color", "yellow")).lower()
                if ckey == "yellow":
                    r_o, g_o, b_o = 225, 170, 10
                else:
                    r_o, g_o, b_o = HIGHLIGHT_PALETTE_RGB.get(ckey, (225, 170, 10))
                if idx == self._selected_touchup_idx:
                    outline_pen = QPen(QColor(r_o, g_o, b_o, 250), 2.0, Qt.PenStyle.SolidLine)
                    outline_brush = QBrush(QColor(r_o, g_o, b_o, 34))
                elif idx == self._hover_touchup_idx:
                    outline_pen = QPen(QColor(r_o, g_o, b_o, 240), 1.85, Qt.PenStyle.DashLine)
                    outline_brush = Qt.BrushStyle.NoBrush
                else:
                    outline_pen = QPen(QColor(r_o, g_o, b_o, 190), 1.35, Qt.PenStyle.DashLine)
                    outline_brush = Qt.BrushStyle.NoBrush

            st_rad = max(4.0, float(st.get("radius", 0.016)) * leaf_longest * self._zoom_factor)
            painter.setPen(outline_pen)
            painter.setBrush(outline_brush)

            if self._brush_mode == "highlight":
                shape = str(st.get("shape", "line")).lower()
                if shape == "box":
                    bx0, by0, bx1, by1 = st.get("box", [0.0, 0.0, 0.0, 0.0])
                    p0 = self._leaf_norm_to_vp(min(bx0, bx1), min(by0, by1))
                    p1 = self._leaf_norm_to_vp(max(bx0, bx1), max(by0, by1))
                    rect = QRectF(p0, p1).normalized()
                    if bool(st.get("fill", False)):
                        painter.drawRect(rect)
                    else:
                        r_path = QPainterPath()
                        r_path.addRect(rect)
                        _draw_stroked_path(
                            painter,
                            r_path,
                            st_rad * 2.0,
                            cap=Qt.PenCapStyle.SquareCap,
                            join=Qt.PenJoinStyle.MiterJoin,
                        )
                else:
                    p0_n = st.get("p0") or (st.get("points") or [[0.0, 0.0]])[0]
                    p1_n = st.get("p1") or (st.get("points") or [p0_n])[-1]
                    seg_path = QPainterPath()
                    seg_path.moveTo(self._leaf_norm_to_vp(p0_n[0], p0_n[1]))
                    seg_path.lineTo(self._leaf_norm_to_vp(p1_n[0], p1_n[1]))
                    _draw_stroked_path(painter, seg_path, st_rad * 2.0)
            else:
                pts = st.get("points") or []
                if not pts:
                    continue
                vp_pts = [self._leaf_norm_to_vp(pt[0], pt[1]) for pt in pts]
                if len(vp_pts) == 1:
                    painter.drawEllipse(vp_pts[0], st_rad, st_rad)
                else:
                    b_path = QPainterPath()
                    b_path.moveTo(vp_pts[0])
                    for vp_p in vp_pts[1:]:
                        b_path.lineTo(vp_p)
                    _draw_stroked_path(painter, b_path, st_rad * 2.0)
        painter.restore()

    def _draw_active_touchup_stroke(self, painter: QPainter, rad_vp: float) -> None:
        if self._brush_mode == "highlight":
            hl_rgb = HIGHLIGHT_PALETTE_RGB.get(self._hl_color, HIGHLIGHT_PALETTE_RGB["yellow"])
            hl_qcolor = QColor(*hl_rgb, 88)
            p0 = self._content_norm_to_vp(*self._active_stroke[0])
            p1 = self._content_norm_to_vp(*self._active_stroke[-1])
            if self._hl_shape == "box":
                box_rect = QRectF(p0, p1).normalized()
                if self._hl_fill:
                    painter.setBrush(QBrush(hl_qcolor))
                    painter.setPen(Qt.PenStyle.NoPen)
                else:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(
                        QPen(
                            hl_qcolor,
                            rad_vp * 2.0,
                            Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.SquareCap,
                            Qt.PenJoinStyle.MiterJoin,
                        )
                    )
                painter.drawRect(box_rect)
            else:
                painter.setPen(
                    QPen(
                        hl_qcolor,
                        rad_vp * 2.0,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                painter.drawLine(p0, p1)
            return

        trail_color = (
            QColor(244, 114, 182, 105)
            if self._brush_mode == "inpaint"
            else QColor(72, 220, 118, 95)
        )
        vp_stroke = [self._content_norm_to_vp(p[0], p[1]) for p in self._active_stroke]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(trail_color))
        if len(vp_stroke) == 1:
            painter.drawEllipse(vp_stroke[0], rad_vp, rad_vp)
        else:
            a_path = QPainterPath()
            a_path.moveTo(vp_stroke[0])
            for vp_p in vp_stroke[1:]:
                a_path.lineTo(vp_p)
            _draw_stroked_path(painter, a_path, rad_vp * 2.0)

    def _draw_touchup_overlays(self, painter: QPainter) -> None:
        leaf_longest = self._leaf_longest_px()
        rad_eff = self._hl_thickness if self._brush_mode == "highlight" else self._brush_radius
        rad_vp = max(4.0, rad_eff * leaf_longest * self._zoom_factor)

        self._draw_saved_touchup_marks(painter, leaf_longest)
        if self._active_stroke:
            self._draw_active_touchup_stroke(painter, rad_vp)

        if (
            self._brush_cursor_norm is not None
            and (self._hover_touchup_idx is None or self._drag_kind == "brush")
        ):
            c = self._norm_to_vp(*self._brush_cursor_norm)
            style = Qt.PenStyle.DashLine if self._brush_mode == "ink_boost" else Qt.PenStyle.SolidLine
            if self._brush_mode == "inpaint":
                ring_color = QColor(244, 114, 182)
            elif self._brush_mode == "ink_boost":
                ring_color = QColor(72, 220, 118)
            else:
                hl_rgb = HIGHLIGHT_PALETTE_RGB.get(self._hl_color, HIGHLIGHT_PALETTE_RGB["yellow"])
                ring_color = QColor(*hl_rgb)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(20, 20, 24, 165), 3.0, style))
            painter.drawEllipse(c, rad_vp, rad_vp)
            painter.setPen(QPen(ring_color, 1.75, style))
            painter.drawEllipse(c, rad_vp, rad_vp)
            painter.setPen(QPen(QColor(20, 20, 24, 190), 2.5))
            painter.drawEllipse(c, 1.5, 1.5)
            painter.setPen(QPen(TEXT_PRIMARY, 1.0))
            painter.drawEllipse(c, 1.5, 1.5)

    def drawForeground(self, painter: QPainter, _rect: QRectF) -> None:
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if not self._doc_item.has_image():
            vp_rect = QRectF(self.viewport().rect())
            painter.setPen(TEXT_MUTED)
            painter.setFont(QFont("Spectral", 15, QFont.Weight.Bold))
            painter.drawText(
                vp_rect.adjusted(0, -24, 0, -24),
                Qt.AlignmentFlag.AlignCenter,
                "KEMPIS INK",
            )
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(
                vp_rect.adjusted(0, 14, 0, 14),
                Qt.AlignmentFlag.AlignCenter,
                "Drop an archival scan here or select a file from the left Explorer",
            )
            painter.restore()
            return

        img_rect = self._image_vp_rect()

        if self._flash_original:
            self._draw_top_badge(painter, "ORIGINAL DOCUMENT ( BACKSPACE )", 232.0)
            painter.restore()
            return

        if self._hold_preview:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(BORDER_VELLUM, 1.0))
            painter.drawRect(img_rect)
            self._draw_top_badge(painter, "RESTORED PREVIEW", 176.0)
            painter.restore()
            return

        if self._is_wipe_visible():
            self._draw_leadlight_wipe_slider(painter, img_rect)
        elif self._active_panel == "rotate":
            if self._show_deskew_grid:
                self._draw_static_orthogonal_grid(painter, img_rect)
            self._draw_active_crop_outline(painter)
        elif self._active_panel == "deskew":
            if self._show_deskew_grid:
                self._draw_projective_deskew_grid(painter, img_rect)
            self._draw_active_crop_outline(painter)

            valid_quad = is_valid_perspective_quad(self._perspective_quad)
            quad_border = COBALT if valid_quad else AMBER_WARN
            vp_pts = [self._norm_to_vp(pt[0], pt[1]) for pt in self._perspective_quad[:4]]
            painter.setBrush(QColor(45, 108, 223, 14) if valid_quad else QColor(245, 158, 11, 18))
            painter.setPen(QPen(quad_border, 1.85))
            painter.drawPolygon(QPolygonF(vp_pts))
            for pt in vp_pts:
                draw_diamond_node(painter, pt, border=quad_border)
        elif self._active_panel == "crop":
            crop_rect = self._draw_crop_veil(painter, img_rect, alpha=210)
            painter.setPen(QPen(QColor(242, 242, 245, 55), 1.0, Qt.PenStyle.DashLine))
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                gx = crop_rect.left() + crop_rect.width() * frac
                gy = crop_rect.top() + crop_rect.height() * frac
                painter.drawLine(QPointF(gx, crop_rect.top()), QPointF(gx, crop_rect.bottom()))
                painter.drawLine(QPointF(crop_rect.left(), gy), QPointF(crop_rect.right(), gy))

            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(COBALT, 1.75))
            painter.drawRect(crop_rect)

            for nx, ny in self._crop_handle_positions().values():
                draw_diamond_node(painter, self._norm_to_vp(nx, ny))

            if self._has_custom_crop():
                reset_rect = self._crop_reset_pill_rect()
                hovered = self._hover_handle == ("crop_reset", None)
                painter.save()
                painter.setBrush(QColor(46, 46, 56, 245) if hovered else QColor(37, 37, 43, 240))
                painter.setPen(QPen(BORDER_HOVER if hovered else BORDER_VELLUM, 1.0))
                painter.drawRoundedRect(reset_rect, 4.0, 4.0)
                painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
                painter.setPen(TEXT_PRIMARY)
                painter.drawText(reset_rect, Qt.AlignmentFlag.AlignCenter, "↺ Reset Crop")
                painter.restore()
        elif self._active_panel == "margins":
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(BORDER_VELLUM, 1.0))
            painter.drawRect(img_rect)
        elif self._active_panel == "touchup":
            self._draw_touchup_overlays(painter)

        painter.restore()
