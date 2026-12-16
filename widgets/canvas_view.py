"""Center canvas pane chrome: Edit Document top bar, RestorationGraphicsView, and status bar."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from widgets.canvas_item import DocumentCanvasItem
from widgets.common import ASSETS_DIR, make_divider, set_dynamic_property
from widgets.graphics_view import RestorationGraphicsView
from widgets.inspector_widgets import RotateDialBar

__all__ = ["CanvasView", "DocumentCanvasItem", "RestorationGraphicsView"]


class CanvasView(QWidget):
    """Complete center pane: Preview header (with Hold Preview) + RestorationGraphicsView + status bar."""

    file_dropped = Signal(str)
    hold_preview_changed = Signal(bool)
    highlights_toggled = Signal(bool)
    crop_changed = Signal(list)
    reset_crop_requested = Signal()
    perspective_changed = Signal(list)
    brush_stroke_added = Signal(str, dict)
    touchup_mark_selected = Signal(int)
    touchup_mark_deleted = Signal(int)
    rotate_90_requested = Signal(bool)
    deskew_angle_changed = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CanvasContainer")
        self.setMinimumWidth(360)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Top Bar: Left EDIT DOCUMENT title + right View controls ([Highlights] [Preview] | % Fit 100%)
        top_bar = QWidget()
        top_bar.setObjectName("CanvasTopBar")
        top_bar.setFixedHeight(44)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 0, 12, 0)
        top_layout.setSpacing(6)

        self.preview_title = QLabel("EDIT DOCUMENT")
        self.preview_title.setObjectName("PanelTitle")
        top_layout.addWidget(self.preview_title, 0, Qt.AlignmentFlag.AlignVCenter)
        top_layout.addStretch()

        self.btn_toggle_highlights = QPushButton("")
        self.btn_toggle_highlights.setObjectName("ToggleHighlightsBtn")
        self.btn_toggle_highlights.setCheckable(True)
        self.btn_toggle_highlights.setChecked(True)
        self.btn_toggle_highlights.setFixedSize(26, 26)
        hl_svg = ASSETS_DIR / "tool_highlight.svg"
        if hl_svg.is_file():
            base_pm = QIcon(str(hl_svg)).pixmap(QSize(15, 15))
            dim_pm = QPixmap(base_pm.size())
            dim_pm.setDevicePixelRatio(base_pm.devicePixelRatio())
            dim_pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(dim_pm)
            p.setOpacity(0.32)
            p.drawPixmap(0, 0, base_pm)
            p.end()
            hl_icon = QIcon()
            hl_icon.addPixmap(base_pm, QIcon.Mode.Normal, QIcon.State.On)
            hl_icon.addPixmap(base_pm, QIcon.Mode.Normal, QIcon.State.Off)
            hl_icon.addPixmap(dim_pm, QIcon.Mode.Disabled, QIcon.State.On)
            hl_icon.addPixmap(dim_pm, QIcon.Mode.Disabled, QIcon.State.Off)
            self.btn_toggle_highlights.setIcon(hl_icon)
            self.btn_toggle_highlights.setIconSize(QSize(15, 15))
        self.btn_toggle_highlights.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_highlights.setEnabled(False)
        self.btn_toggle_highlights.toggled.connect(self._on_highlights_btn_toggled)
        top_layout.addWidget(self.btn_toggle_highlights, 0, Qt.AlignmentFlag.AlignVCenter)

        top_layout.addWidget(make_divider(vertical=True, length=16), 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_hold_preview = QPushButton("Preview")
        self.btn_hold_preview.setObjectName("HoldPreviewButton")
        self.btn_hold_preview.setCheckable(True)
        self.btn_hold_preview.setFixedHeight(26)
        self.btn_hold_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_hold_preview.setToolTip(
            "Toggle clean preview of the restored document without guides or wipe divider  •  "
            "Hold Backspace anywhere to view the unaltered original"
        )
        self.btn_hold_preview.setEnabled(False)
        self.btn_hold_preview.toggled.connect(self.hold_preview_changed.emit)
        top_layout.addWidget(self.btn_hold_preview, 0, Qt.AlignmentFlag.AlignVCenter)

        top_layout.addWidget(make_divider(vertical=True, length=16), 0, Qt.AlignmentFlag.AlignVCenter)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("ValueReadout")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.zoom_label.setMinimumWidth(34)
        top_layout.addWidget(self.zoom_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_fit = QPushButton("Fit")
        self.btn_fit.setProperty("class", "presetCompactBtn")
        self.btn_fit.setFixedHeight(26)
        self.btn_fit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fit.setToolTip("Fit entire document to window (Ctrl+0)")
        self.btn_fit.setEnabled(False)
        top_layout.addWidget(self.btn_fit, 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_actual = QPushButton("100%")
        self.btn_actual.setProperty("class", "presetCompactBtn")
        self.btn_actual.setFixedHeight(26)
        self.btn_actual.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_actual.setToolTip("Zoom to actual pixel size 100% (Ctrl+1)")
        self.btn_actual.setEnabled(False)
        top_layout.addWidget(self.btn_actual, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addWidget(top_bar)

        # Main GraphicsView
        self.graphics_view = RestorationGraphicsView(self)
        self.btn_fit.clicked.connect(self.graphics_view.fit_to_window)
        self.btn_actual.clicked.connect(self.graphics_view.set_zoom_100)
        self.graphics_view.file_dropped.connect(self.file_dropped.emit)
        self.graphics_view.crop_changed.connect(self.crop_changed.emit)
        self.graphics_view.reset_crop_requested.connect(self.reset_crop_requested.emit)
        self.graphics_view.perspective_changed.connect(self.perspective_changed.emit)
        self.graphics_view.brush_stroke_added.connect(self.brush_stroke_added.emit)
        self.graphics_view.touchup_mark_selected.connect(self.touchup_mark_selected.emit)
        self.graphics_view.touchup_mark_deleted.connect(self.touchup_mark_deleted.emit)
        self.graphics_view.zoom_changed.connect(self._on_zoom_changed)
        layout.addWidget(self.graphics_view, 1)

        # Bottom Rotate Bar (shown only when 1. Rotate is active)
        self.rotate_bar = QWidget()
        self.rotate_bar.setObjectName("CanvasRotateBar")
        self.rotate_bar.setFixedHeight(44)
        rot_layout = QHBoxLayout(self.rotate_bar)
        rot_layout.setContentsMargins(12, 6, 12, 6)
        rot_layout.setSpacing(8)

        self.btn_rot_left = QPushButton("↺ 90°")
        self.btn_rot_left.setProperty("class", "presetCompactBtn")
        self.btn_rot_left.setFixedSize(50, 28)
        self.btn_rot_left.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rot_left.setToolTip("Rotate document 90° counter-clockwise")
        self.btn_rot_left.clicked.connect(lambda: self.rotate_90_requested.emit(False))

        self.dial_deskew = RotateDialBar()
        self.dial_deskew.setMinimumWidth(180)
        self.dial_deskew.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.dial_deskew.angle_changed.connect(self._on_rotate_dial_changed)

        self.lbl_deskew_val = QLabel("0.00°")
        self.lbl_deskew_val.setObjectName("RotateValueReadout")
        self.lbl_deskew_val.setProperty("nonzero", False)
        self.lbl_deskew_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_deskew_val.setFixedWidth(48)

        self.btn_rot_right = QPushButton("90° ↻")
        self.btn_rot_right.setProperty("class", "presetCompactBtn")
        self.btn_rot_right.setFixedSize(50, 28)
        self.btn_rot_right.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rot_right.setToolTip("Rotate document 90° clockwise")
        self.btn_rot_right.clicked.connect(lambda: self.rotate_90_requested.emit(True))

        rot_layout.addWidget(self.btn_rot_left)
        rot_layout.addWidget(self.dial_deskew, 1)
        rot_layout.addWidget(self.lbl_deskew_val)
        rot_layout.addWidget(self.btn_rot_right)
        self.rotate_bar.setVisible(False)
        layout.addWidget(self.rotate_bar)

        # Bottom Status / Zoom Bar
        status_bar = QWidget()
        status_bar.setObjectName("CanvasStatusBar")
        status_layout = QHBoxLayout(status_bar)
        status_layout.setContentsMargins(12, 5, 12, 5)
        status_layout.setSpacing(10)

        self.dim_label = QLabel("No scan loaded")
        self.dim_label.setObjectName("ValueReadout")
        self.dim_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        status_layout.addWidget(self.dim_label)

        status_layout.addStretch(1)

        self.hint_label = QLabel("Wheel: Zoom  •  Drag: Pan")
        self.hint_label.setObjectName("MutedLabel")
        self.hint_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        status_layout.addWidget(self.hint_label)

        layout.addWidget(status_bar)

        self._document_loaded = False
        self._active_panel = ""
        self._has_highlights = False

    def _update_highlights_tooltip(self) -> None:
        if not (self._document_loaded and self._has_highlights):
            self.btn_toggle_highlights.setToolTip(
                "No highlights on this document yet — add a highlight under 6. Touch-Up to toggle visibility"
            )
        elif self.btn_toggle_highlights.isChecked():
            self.btn_toggle_highlights.setToolTip(
                "Highlights visible in preview — click to hide temporarily without deleting them"
            )
        else:
            self.btn_toggle_highlights.setToolTip(
                "Highlights hidden in preview — click to show them again"
            )

    def _refresh_header_buttons(self) -> None:
        self.btn_toggle_highlights.setEnabled(self._document_loaded and self._has_highlights)
        self._update_highlights_tooltip()
        self.btn_hold_preview.setEnabled(self._document_loaded)
        self.zoom_label.setEnabled(self._document_loaded)
        self.btn_fit.setEnabled(self._document_loaded)
        self.btn_actual.setEnabled(self._document_loaded)
        self.rotate_bar.setVisible(self._document_loaded and self._active_panel == "rotate")

    def _on_rotate_dial_changed(self, angle: float) -> None:
        self.set_rotate_angle(angle)
        self.deskew_angle_changed.emit(float(angle))

    def set_rotate_angle(self, angle: float) -> None:
        ang = 0.0 if abs(angle) < 0.005 else float(angle)
        nz = abs(ang) >= 0.005
        self.dial_deskew.blockSignals(True)
        self.dial_deskew.setValue(ang)
        self.dial_deskew.blockSignals(False)
        self.lbl_deskew_val.setText(f"{ang:+.2f}°" if nz else "0.00°")
        set_dynamic_property(self.lbl_deskew_val, "nonzero", nz)

    def _on_highlights_btn_toggled(self, checked: bool) -> None:
        self._update_highlights_tooltip()
        self.highlights_toggled.emit(bool(checked))

    def set_preview_checked(self, checked: bool) -> None:
        self.btn_hold_preview.blockSignals(True)
        self.btn_hold_preview.setChecked(bool(checked))
        self.btn_hold_preview.blockSignals(False)

    def set_highlights_state(self, has_highlights: bool, show_highlights: bool) -> None:
        self._has_highlights = bool(has_highlights)
        self.btn_toggle_highlights.blockSignals(True)
        self.btn_toggle_highlights.setChecked(bool(show_highlights))
        self.btn_toggle_highlights.blockSignals(False)
        self._refresh_header_buttons()

    def set_active_panel(self, panel_id: str) -> None:
        self._active_panel = panel_id
        self.graphics_view.set_active_panel(panel_id)
        if panel_id == "touchup":
            self.hint_label.setText("Wheel: Zoom  •  Ctrl+Wheel: Brush  •  Middle or Shift+Drag: Pan")
        else:
            self.hint_label.setText("Wheel: Zoom  •  Drag: Pan")
        self._refresh_header_buttons()

    def set_dimensions_readout(self, full_w: int, full_h: int) -> None:
        in_w = full_w / 300.0
        in_h = full_h / 300.0
        self.dim_label.setText(f'{full_w} × {full_h} px  •  {in_w:.1f}" × {in_h:.1f}" @ 300 PPI')
        self._refresh_header_buttons()

    def set_document_loaded(self, loaded: bool) -> None:
        self._document_loaded = bool(loaded)
        self._refresh_header_buttons()

    def clear_document(self) -> None:
        self.graphics_view.clear()
        self._active_panel = ""
        self._has_highlights = False
        self.set_document_loaded(False)
        self.dim_label.setText("No scan loaded")
        self.zoom_label.setText("100%")

    def _on_zoom_changed(self, factor: float) -> None:
        self.zoom_label.setText(f"{int(round(factor * 100))}%")
