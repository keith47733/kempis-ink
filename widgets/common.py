"""Shared darkroom UI primitives, event filters, and layout helpers for Kempis Ink."""

from __future__ import annotations

from typing import Optional, Tuple

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QSplitterHandle,
    QVBoxLayout,
    QWidget,
)

from state import resource_path


ASSETS_DIR = resource_path("assets")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Centralized Neutral Darkroom + Cathedral Cobalt theme palette
HEX_WORDMARK_LIGHT = "#F4F4F6"
HEX_WORDMARK_COBALT = "#4B89F0"
HEX_TEXT_PRIMARY = "#F2F2F5"
HEX_TEXT_SECONDARY = "#A8A8B4"

DARKROOM_BG = QColor("#121214")
TRAY_BG = QColor("#131317")
DIAL_BG = QColor("#15151A")
HEADER_BG = QColor("#1A1A20")
PANEL_BG = QColor("#1C1C20")
COBALT_TINT_BG = QColor("#1C2B4A")
COBALT = QColor("#2D6CDF")
COBALT_HOVER = QColor("#3B82F6")
COBALT_DISABLED = QColor("#3A4864")
TEXT_PRIMARY = QColor(HEX_TEXT_PRIMARY)
TEXT_TINT_LIGHT = QColor("#DCE6FA")
TEXT_MUTED = QColor("#9A9AA6")
TEXT_DISABLED = QColor("#5C5C68")
BORDER_VELLUM = QColor("#2E2E34")
BORDER_HEADER = QColor("#2A2A34")
BORDER_CARD = QColor("#2E2E38")
BORDER_SUBTLE = QColor("#25252B")
BORDER_DISABLED = QColor("#24242C")
BORDER_WELL = QColor("#383844")
BORDER_HOVER = QColor("#42424E")
BORDER_DIAL_FOCUS = QColor("#4A4A5A")
BORDER_DIAL_THUMB_DISABLED = QColor("#3A3A46")
RULE_CURVE_DIAG = QColor("#484856")
RULE_DIAL_ENABLED = QColor("#282832")
RULE_DIAL_DISABLED = QColor("#202026")
AMBER_WARN = QColor("#F59E0B")
PURPLE_CROP = QColor(172, 132, 255, 210)

BRAND_WORDMARK_HTML = (
    f'<span style="color: {HEX_WORDMARK_LIGHT};">KEMPIS</span> '
    f'<span style="color: {HEX_WORDMARK_COBALT};">INK</span>'
)


class NoWheelFilter(QObject):
    """Prevents mousewheel scrolling in a QScrollArea from snagging sliders, spinboxes, or combos."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return super().eventFilter(obj, event)


def set_dynamic_property(widget: QWidget, name: str, value: object) -> None:
    """Update a dynamic QSS property and repolish the widget only when its value changes."""
    if widget.property(name) != value:
        widget.setProperty(name, value)
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)


def make_panel_header(
    title: str,
    *,
    object_name: str = "InspectorHeader",
    margins: Tuple[int, int, int, int] = (12, 0, 12, 0),
    fixed_height: Optional[int] = 44,
) -> QWidget:
    """Build a standard darkroom panel or dialog header bar with a #PanelTitle label."""
    hdr = QWidget()
    hdr.setObjectName(object_name)
    if fixed_height is not None:
        hdr.setFixedHeight(fixed_height)
    layout = QHBoxLayout(hdr)
    layout.setContentsMargins(*margins)
    lbl = QLabel(title)
    lbl.setObjectName("PanelTitle")
    if fixed_height is not None:
        layout.addWidget(lbl, 0, Qt.AlignmentFlag.AlignVCenter)
    else:
        layout.addWidget(lbl)
    layout.addStretch()
    return hdr


def make_ui_card_with_header(
    title: str,
    *,
    header_margins: Tuple[int, int, int, int] = (10, 6, 10, 6),
    header_height: Optional[int] = None,
    body_margins: Tuple[int, int, int, int] = (10, 8, 10, 10),
    body_spacing: int = 6,
    body_stretch: int = 0,
    active: Optional[bool] = None,
) -> Tuple[QFrame, QVBoxLayout, QWidget, QLabel]:
    """Build an elevated #UiCard frame with #UiCardHeader, #UiCardTitle, and #UiCardBody."""
    card = QFrame()
    card.setObjectName("UiCard")
    card_layout = QVBoxLayout(card)
    card_layout.setContentsMargins(0, 0, 0, 0)
    card_layout.setSpacing(0)

    hdr = QWidget()
    hdr.setObjectName("UiCardHeader")
    if active is not None:
        hdr.setProperty("active", bool(active))
    if header_height is not None:
        hdr.setFixedHeight(header_height)
    hdr_layout = QHBoxLayout(hdr)
    hdr_layout.setContentsMargins(*header_margins)

    title_lbl = QLabel(title)
    title_lbl.setObjectName("UiCardTitle")
    if active is not None:
        title_lbl.setProperty("active", bool(active))
    hdr_layout.addWidget(title_lbl)
    card_layout.addWidget(hdr, 0)

    body = QWidget()
    body.setObjectName("UiCardBody")
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(*body_margins)
    body_layout.setSpacing(body_spacing)
    card_layout.addWidget(body, body_stretch)
    return card, body_layout, hdr, title_lbl


def make_ui_card(
    title: str,
    *,
    header_margins: Tuple[int, int, int, int] = (10, 6, 10, 6),
    header_height: Optional[int] = None,
    body_margins: Tuple[int, int, int, int] = (10, 8, 10, 10),
    body_spacing: int = 6,
    body_stretch: int = 0,
    active: Optional[bool] = None,
) -> Tuple[QFrame, QVBoxLayout]:
    """Build an elevated #UiCard frame and return (card_frame, body_layout)."""
    card, body_layout, _hdr, _lbl = make_ui_card_with_header(
        title,
        header_margins=header_margins,
        header_height=header_height,
        body_margins=body_margins,
        body_spacing=body_spacing,
        body_stretch=body_stretch,
        active=active,
    )
    return card, body_layout


def make_divider(*, vertical: bool = False, length: int = 16) -> QFrame:
    """Create a 1px #AccordionDivider hairline (horizontal by default, or fixed-height vertical)."""
    div = QFrame()
    div.setObjectName("AccordionDivider")
    if vertical:
        div.setFixedSize(1, length)
    else:
        div.setFixedHeight(1)
    return div


def make_subsection_title(text: str, top_pad: int = 0) -> QLabel:
    """Create a #SubSectionTitle label with optional top padding."""
    lbl = QLabel(text)
    lbl.setObjectName("SubSectionTitle")
    lbl.setContentsMargins(0, top_pad, 0, 0)
    return lbl


def make_reset_icon_button(
    icon: QIcon,
    tooltip: str = "",
    *,
    button_size: int = 20,
    icon_size: int = 13,
) -> QPushButton:
    """Create a compact #AccordionResetBtn icon button."""
    btn = QPushButton()
    btn.setObjectName("AccordionResetBtn")
    btn.setIcon(icon)
    btn.setIconSize(QSize(icon_size, icon_size))
    btn.setFixedSize(button_size, button_size)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


_SPLITTER_LINE_COLOR = BORDER_VELLUM
_SPLITTER_HOVER_COLOR = COBALT
_PANE_HEADER_HEIGHT = 44
_PANE_PALETTE = {
    "ExplorerPanel": (HEADER_BG, BORDER_HEADER, TRAY_BG),
    "InspectorPanel": (HEADER_BG, BORDER_HEADER, TRAY_BG),
    "CanvasContainer": (DARKROOM_BG, BORDER_VELLUM, DARKROOM_BG),
}
_DEFAULT_PANE_COLORS = (DARKROOM_BG, BORDER_VELLUM, DARKROOM_BG)


class DarkroomSplitterHandle(QSplitterHandle):
    """Splitter handle that renders a crisp 1px divider flush against adjacent headers."""

    def __init__(self, orientation: Qt.Orientation, parent: QSplitter) -> None:
        super().__init__(orientation, parent)
        self._hovered = False
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def enterEvent(self, event: QEvent) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def _adjacent_colors(self) -> tuple[int, tuple[QColor, QColor, QColor], tuple[QColor, QColor, QColor]]:
        splitter = self.splitter()
        handle_idx = -1
        for i in range(1, splitter.count()):
            if splitter.handle(i) is self:
                handle_idx = i
                break
        if handle_idx < 1:
            return 0, _DEFAULT_PANE_COLORS, _DEFAULT_PANE_COLORS

        left_name = splitter.widget(handle_idx - 1).objectName()
        right_name = splitter.widget(handle_idx).objectName()
        left_colors = _PANE_PALETTE.get(left_name, _DEFAULT_PANE_COLORS)
        right_colors = _PANE_PALETTE.get(right_name, _DEFAULT_PANE_COLORS)

        w = self.width()
        if handle_idx == 1:
            line_x = 0
        elif handle_idx == splitter.count() - 1:
            line_x = max(0, w - 1)
        else:
            line_x = w // 2
        return line_x, left_colors, right_colors

    def paintEvent(self, event: QPaintEvent) -> None:
        if self.orientation() != Qt.Orientation.Horizontal:
            super().paintEvent(event)
            return

        painter = QPainter(self)
        try:
            w = self.width()
            h = self.height()
            if w <= 0 or h <= 0:
                return

            if self._hovered and self.isEnabled():
                painter.fillRect(0, 0, w, h, _SPLITTER_HOVER_COLOR)
                return

            line_x, left_colors, right_colors = self._adjacent_colors()
            hdr_h = min(_PANE_HEADER_HEIGHT, h)

            def _paint_side(x0: int, width: int, colors: tuple[QColor, QColor, QColor]) -> None:
                if width <= 0:
                    return
                hdr_bg, hdr_border, body_bg = colors
                if hdr_h > 1:
                    painter.fillRect(x0, 0, width, hdr_h - 1, hdr_bg)
                if hdr_h >= 1:
                    painter.fillRect(x0, hdr_h - 1, width, 1, hdr_border)
                if h > hdr_h:
                    painter.fillRect(x0, hdr_h, width, h - hdr_h, body_bg)

            _paint_side(0, line_x, left_colors)
            painter.fillRect(line_x, 0, 1, h, _SPLITTER_LINE_COLOR)
            _paint_side(line_x + 1, w - (line_x + 1), right_colors)
        finally:
            painter.end()


class DarkroomSplitter(QSplitter):
    """QSplitter using DarkroomSplitterHandle for seamless 1px panel header dividers."""

    def createHandle(self) -> QSplitterHandle:
        return DarkroomSplitterHandle(self.orientation(), self)
