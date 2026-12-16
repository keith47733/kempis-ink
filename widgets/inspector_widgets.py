"""Reusable custom controls for the right Restoration Tools inspector."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QKeyEvent, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from state import clamp
from widgets.common import (
    BORDER_CARD,
    BORDER_DIAL_FOCUS,
    BORDER_DIAL_THUMB_DISABLED,
    BORDER_DISABLED,
    COBALT,
    COBALT_DISABLED,
    COBALT_HOVER,
    DIAL_BG,
    RULE_DIAL_DISABLED,
    RULE_DIAL_ENABLED,
    TEXT_DISABLED,
    TEXT_PRIMARY,
    TRAY_BG,
    make_divider,
    make_reset_icon_button,
    set_dynamic_property,
)


class RotateDialBar(QWidget):
    """Compact camera-style degree ruler bar centered on 0.00° (-15°..+15°) with micro-fine drag."""

    angle_changed = Signal(float)
    MIN_DEG = -15.0
    MAX_DEG = 15.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._angle: float = 0.0
        self._raw_angle: float = 0.0
        self._dragging: bool = False
        self._last_x: float = 0.0
        self._hovered: bool = False
        self.setFixedHeight(30)
        self.setMinimumWidth(96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip(
            "Drag left/right to rotate (-15° to +15°)  •  "
            "Hold Shift while dragging for 5× fine control  •  "
            "Double-click to reset to 0°"
        )

    def value(self) -> float:
        return self._angle

    def setValue(self, angle: float) -> None:
        ang = clamp(round(float(angle), 2), self.MIN_DEG, self.MAX_DEG)
        if abs(ang) < 0.005:
            ang = 0.0
        angle_changed = abs(ang - self._angle) > 1e-4
        raw_changed = (not self._dragging) and abs(ang - self._raw_angle) > 1e-4
        if angle_changed or raw_changed:
            self._angle = ang
            if not self._dragging:
                self._raw_angle = ang
            if angle_changed:
                self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        event.ignore()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._dragging = True
            self._last_x = event.position().x()
            self._raw_angle = self._angle
            self.setFocus()
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self.isEnabled():
            x = event.position().x()
            dx = x - self._last_x
            self._last_x = x
            track_w = max(80.0, float(self.width()) - 20.0)
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            px_per_deg = (track_w / 30.0) * (5.0 if fine else 1.0)
            prev_raw = self._raw_angle
            self._raw_angle = clamp(prev_raw + dx / px_per_deg, self.MIN_DEG, self.MAX_DEG)
            detent = 0.015 if fine else 0.06
            crossed_zero = (prev_raw < 0.0 <= self._raw_angle) or (prev_raw > 0.0 >= self._raw_angle)
            if abs(self._raw_angle) < detent and (crossed_zero or abs(self._angle) >= detent):
                next_ang = 0.0
            else:
                next_ang = round(self._raw_angle, 2)
                if abs(next_ang) < 0.005:
                    next_ang = 0.0
            if abs(next_ang - self._angle) > 1e-4:
                self._angle = next_ang
                self.angle_changed.emit(self._angle)
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._raw_angle = self._angle
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._dragging = False
            self._raw_angle = 0.0
            if abs(self._angle) > 1e-4:
                self._angle = 0.0
                self.angle_changed.emit(0.0)
            self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.isEnabled() and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = 0.02 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 0.10
            if event.key() == Qt.Key.Key_Left:
                step = -step
            next_ang = clamp(round(self._angle + step, 2), self.MIN_DEG, self.MAX_DEG)
            if abs(next_ang) < 0.005:
                next_ang = 0.0
            if abs(next_ang - self._angle) > 1e-4:
                self._angle = next_ang
                self._raw_angle = next_ang
                self.angle_changed.emit(self._angle)
                self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w = float(self.width())
            h = float(self.height())
            enabled = self.isEnabled()

            bg = DIAL_BG if enabled else TRAY_BG
            if not enabled:
                border = BORDER_DISABLED
            elif self._dragging:
                border = COBALT_HOVER
            elif self._hovered or self.hasFocus():
                border = BORDER_DIAL_FOCUS
            else:
                border = BORDER_CARD

            slot = QRectF(0.5, 0.5, max(1.0, w - 1.0), max(1.0, h - 1.0))
            painter.setBrush(bg)
            painter.setPen(QPen(border, 1.0))
            painter.drawRoundedRect(slot, 5.0, 5.0)

            track_left = 10.0
            track_right = max(track_left + 10.0, w - 10.0)
            track_w = track_right - track_left
            mid_x = 0.5 * (track_left + track_right)
            mid_y = h * 0.5 + 1.0

            # Subtle baseline rule
            painter.setPen(QPen(RULE_DIAL_ENABLED if enabled else RULE_DIAL_DISABLED, 1.0))
            painter.drawLine(QPointF(track_left, mid_y), QPointF(track_right, mid_y))

            # Degree tick marks (-15° .. +15°)
            for deg in range(-15, 16):
                frac = (deg + 15.0) / 30.0
                tx = track_left + frac * track_w
                if deg == 0:
                    half_t = 6.5
                    col = QColor(220, 230, 250, 215 if enabled else 80)
                    pen_w = 1.4
                elif deg % 5 == 0:
                    half_t = 4.5
                    col = QColor(154, 154, 168, 175 if enabled else 65)
                    pen_w = 1.15
                else:
                    half_t = 2.5
                    col = QColor(110, 110, 124, 115 if enabled else 45)
                    pen_w = 1.0
                painter.setPen(QPen(col, pen_w))
                painter.drawLine(QPointF(tx, mid_y - half_t), QPointF(tx, mid_y + half_t))

            ang = clamp(self._angle, self.MIN_DEG, self.MAX_DEG)
            thumb_x = mid_x + (ang / 15.0) * (0.5 * track_w)

            if abs(ang) > 0.01:
                accent = COBALT_HOVER if self._dragging else COBALT
                if not enabled:
                    accent = COBALT_DISABLED
                painter.setPen(QPen(accent, 2.2))
                painter.drawLine(QPointF(mid_x, mid_y), QPointF(thumb_x, mid_y))

            # Centered diamond handle
            hs = 4.6
            poly = QPolygonF(
                [
                    QPointF(thumb_x, mid_y - hs),
                    QPointF(thumb_x + hs, mid_y),
                    QPointF(thumb_x, mid_y + hs),
                    QPointF(thumb_x - hs, mid_y),
                ]
            )
            painter.setBrush(QBrush(TEXT_PRIMARY if enabled else TEXT_DISABLED))
            painter.setPen(
                QPen(
                    COBALT_HOVER
                    if (enabled and self._dragging)
                    else (COBALT if enabled else BORDER_DIAL_THUMB_DISABLED),
                    1.8,
                )
            )
            painter.drawPolygon(poly)
        finally:
            painter.end()


class ClickableToolCaption(QLabel):
    """Centered tool label placed beneath an icon-only button; clicking it activates the button."""

    clicked = Signal()

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("CleanupToolCaption")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("active", False)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class ToolRailRow(QFrame):
    """Single fixed workflow step row in the left Tool Rail with subtle status badge & inline reset."""

    clicked = Signal(str)
    reset_clicked = Signal(str)

    def __init__(
        self,
        panel_id: str,
        rail_label: str,
        reset_icon: QIcon,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.panel_id = panel_id
        self._active = False
        self._compact_badge = ""
        self._can_reset = False
        self.setObjectName("ToolRailRow")
        self.setProperty("active", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        row = QHBoxLayout(self)
        row.setContentsMargins(5, 2, 4, 2)
        row.setSpacing(3)

        self.title_btn = QPushButton(rail_label.replace("&", "&&"))
        self.title_btn.setObjectName("ToolRailBtn")
        self.title_btn.setProperty("active", False)
        self.title_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.title_btn.clicked.connect(lambda: self.clicked.emit(self.panel_id))
        row.addWidget(self.title_btn, 1)

        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("RailStatusBadge")
        self.status_lbl.setVisible(False)
        row.addWidget(self.status_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        self.reset_btn = make_reset_icon_button(reset_icon, button_size=18, icon_size=12)
        self.reset_btn.setVisible(False)
        self.reset_btn.clicked.connect(lambda: self.reset_clicked.emit(self.panel_id))
        row.addWidget(self.reset_btn, 0, Qt.AlignmentFlag.AlignVCenter)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            if not self.reset_btn.isVisible() or not self.reset_btn.geometry().contains(
                event.position().toPoint()
            ):
                self.clicked.emit(self.panel_id)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def _sync_rail_indicators(self) -> None:
        show_collapsed = not self._active
        self.status_lbl.setVisible(show_collapsed and bool(self._compact_badge))
        self.reset_btn.setVisible(show_collapsed and bool(self._can_reset))

    def set_active(self, active: bool) -> None:
        val = bool(active)
        self._active = val
        set_dynamic_property(self, "active", val)
        set_dynamic_property(self.title_btn, "active", val)
        self._sync_rail_indicators()

    def set_badge(
        self, compact_badge: str, can_reset: bool, reset_tip: str, status_tip: str
    ) -> None:
        self._compact_badge = str(compact_badge or "")
        self._can_reset = bool(can_reset)
        self.status_lbl.setText(self._compact_badge)
        self.status_lbl.setToolTip(status_tip)
        self.reset_btn.setToolTip(reset_tip)
        self._sync_rail_indicators()


class ToolSectionCard(QFrame):
    """Elevated Active Tool Card paired with a fixed row in the Workflow Tool Rail."""

    reset_clicked = Signal(str)
    done_clicked = Signal()

    def __init__(
        self,
        panel_id: str,
        title: str,
        reset_icon: QIcon,
        rail_row: ToolRailRow,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.panel_id = panel_id
        self._title = title
        self._expanded = False
        self.rail_row = rail_row
        self.setObjectName("UiCard")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._header = QWidget()
        self._header.setObjectName("UiCardHeader")
        self._header.setProperty("active", True)
        self._header.setFixedHeight(32)
        h_layout = QHBoxLayout(self._header)
        h_layout.setContentsMargins(12, 0, 10, 0)
        h_layout.setSpacing(6)

        self.title_lbl = QLabel(title.upper())
        self.title_lbl.setObjectName("UiCardTitle")
        self.title_lbl.setProperty("active", True)
        h_layout.addWidget(self.title_lbl, 1)

        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("AccordionStatusBadge")
        self.status_lbl.setVisible(False)
        h_layout.addWidget(self.status_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        self.card_reset_btn = make_reset_icon_button(reset_icon, button_size=20, icon_size=13)
        self.card_reset_btn.setVisible(False)
        self.card_reset_btn.clicked.connect(lambda: self.reset_clicked.emit(self.panel_id))
        h_layout.addWidget(self.card_reset_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        # Keep rail row's reset_btn exposed as `sec.reset_btn` so in-place resets work anytime
        self.reset_btn = rail_row.reset_btn

        root.addWidget(self._header, 0)

        self.body = QWidget()
        self.body.setObjectName("UiCardBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(12, 10, 12, 10)
        self.body_layout.setSpacing(8)
        root.addWidget(self.body, 1)

        root.addWidget(make_divider())

        footer = QWidget()
        footer.setObjectName("UiCardBody")
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(12, 7, 12, 9)
        f_lay.setSpacing(6)
        f_lay.addStretch(1)

        self.done_btn = QPushButton("Done")
        self.done_btn.setObjectName("HoldPreviewButton")
        self.done_btn.setFixedHeight(25)
        self.done_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.done_btn.setToolTip(
            "Finish with this tool and return to Before / After view (Esc — changes stay saved)"
        )
        self.done_btn.clicked.connect(self.done_clicked.emit)
        f_lay.addWidget(self.done_btn)
        root.addWidget(footer, 0)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.rail_row.set_active(self._expanded)

    def set_header_state(
        self,
        status_text: str,
        can_reset: bool = False,
        reset_tooltip: str = "",
        status_tooltip: str = "",
        rail_badge: Optional[str] = None,
    ) -> None:
        clean = status_text.strip()
        self.status_lbl.setText(clean)
        self.status_lbl.setToolTip(status_tooltip)
        self.status_lbl.setVisible(bool(clean))

        tip = reset_tooltip or f"Reset {self._title}"
        self.card_reset_btn.setToolTip(tip)
        self.card_reset_btn.setVisible(bool(can_reset))

        if rail_badge is None:
            if clean in ("", "Default"):
                rail_badge = ""
            elif clean == "✓":
                rail_badge = "✓"
            else:
                rail_badge = "•"
        self.rail_row.set_badge(
            rail_badge, can_reset=can_reset, reset_tip=tip, status_tip=status_tooltip
        )
