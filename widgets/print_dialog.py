"""Darkroom Print & Preview dialog with collapsible cards, 0.50"/0.75" margins, scaling, placement, and Header/Footer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QMarginsF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QIcon,
    QImage,
    QPageLayout,
    QPageSize,
    QPainter,
    QPen,
)
from PySide6.QtPrintSupport import QPrintDialog, QPrinter, QPrintPreviewWidget
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from widgets.common import (
    NoWheelFilter,
    make_panel_header,
    make_subsection_title,
    set_dynamic_property,
)


def _gray_array_to_qimage(arr: np.ndarray) -> QImage:
    buf = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = buf.shape[:2]
    fmt = QImage.Format.Format_BGR888 if buf.ndim == 3 else QImage.Format.Format_Grayscale8
    qimg = QImage(buf.data, w, h, int(buf.strides[0]), fmt).copy()
    dpm = int(round(300.0 / 0.0254))
    qimg.setDotsPerMeterX(dpm)
    qimg.setDotsPerMeterY(dpm)
    return qimg


def compute_print_placement(
    img_w: int,
    img_h: int,
    page_rect: QRectF,
    printer_dpi_x: float,
    printer_dpi_y: float,
    scale_mode: str,
    custom_percent: int,
    shrink_only_oversized: bool,
    h_align: str = "center",
    v_align: str = "middle",
) -> Tuple[QRectF, float, bool]:
    """Compute target draw rectangle inside page_rect (device pixels), 300-PPI %, and clip flag."""
    dpi_x = max(float(printer_dpi_x), 72.0)
    dpi_y = max(float(printer_dpi_y), 72.0)

    phys_w = img_w * (dpi_x / 300.0)
    phys_h = img_h * (dpi_y / 300.0)

    avail_w = max(1.0, float(page_rect.width()))
    avail_h = max(1.0, float(page_rect.height()))
    fit_ratio = min(avail_w / max(phys_w, 1.0), avail_h / max(phys_h, 1.0))

    if scale_mode == "fit":
        ratio = fit_ratio
    elif scale_mode == "custom":
        ratio = max(0.05, float(custom_percent) / 100.0)
    else:  # "actual"
        ratio = min(1.0, fit_ratio) if shrink_only_oversized else 1.0

    draw_w = phys_w * ratio
    draw_h = phys_h * ratio
    clipped = (draw_w > avail_w + 1.5) or (draw_h > avail_h + 1.5)

    if h_align == "left":
        x = page_rect.left()
    elif h_align == "right":
        x = page_rect.right() - draw_w
    else:
        x = page_rect.left() + (avail_w - draw_w) * 0.5

    if v_align == "top":
        y = page_rect.top()
    elif v_align == "bottom":
        y = page_rect.bottom() - draw_h
    else:
        y = page_rect.top() + (avail_h - draw_h) * 0.5

    return QRectF(x, y, draw_w, draw_h), ratio * 100.0, clipped


def _qt_h_align(align: str) -> Qt.AlignmentFlag:
    if align == "left":
        return Qt.AlignmentFlag.AlignLeft
    if align == "right":
        return Qt.AlignmentFlag.AlignRight
    return Qt.AlignmentFlag.AlignHCenter


class PrintAccordionSection(QFrame):
    """Collapsible darkroom card matching Document Tools styling."""

    header_clicked = Signal(str)

    def __init__(
        self,
        section_key: str,
        title: str,
        expanded: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.section_key = section_key
        self._title = title
        self._expanded = expanded
        self.setObjectName("AccordionCard")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header = QWidget()
        self.header.setObjectName("AccordionHeader")
        h_layout = QHBoxLayout(self.header)
        h_layout.setContentsMargins(10, 2, 10, 2)
        h_layout.setSpacing(6)

        self.title_btn = QPushButton()
        self.title_btn.setObjectName("AccordionTitleBtn")
        self.title_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.title_btn.clicked.connect(lambda: self.header_clicked.emit(self.section_key))
        h_layout.addWidget(self.title_btn, 1)
        root.addWidget(self.header)

        self.body = QWidget()
        self.body.setObjectName("AccordionBody")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(12, 10, 12, 12)
        self.body_layout.setSpacing(8)
        root.addWidget(self.body)

        self.set_expanded(expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self.body.setVisible(self._expanded)
        chevron = "▾" if self._expanded else "▸"
        self.title_btn.setText(f"{chevron}  {self._title}")
        set_dynamic_property(self.header, "active", self._expanded)


class KempisInkPrintDialog(QDialog):
    """Darkroom Print Preview & Scaling dialog backed by QPrintPreviewWidget and native QPrintDialog."""

    GUTTER_IN = 0.20

    PAPER_SIZES: List[Tuple[str, QPageSize.PageSizeId]] = [
        ("Letter (8.5 × 11 in)", QPageSize.PageSizeId.Letter),
        ("Legal (8.5 × 14 in)", QPageSize.PageSizeId.Legal),
        ("A4 (210 × 297 mm)", QPageSize.PageSizeId.A4),
        ("A5 (148 × 210 mm)", QPageSize.PageSizeId.A5),
    ]

    def __init__(
        self,
        pages: List[Tuple[str, np.ndarray]],
        doc_title: str,
        source_path: str = "",
        pages_no_highlights: Optional[List[Tuple[str, np.ndarray]]] = None,
        include_highlights: bool = True,
        app_icon: Optional[QIcon] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Print & Preview — {doc_title}")
        if app_icon is not None:
            self.setWindowIcon(app_icon)

        target_w, target_h = 960, 620
        screen = (
            parent.screen()
            if parent is not None and parent.screen() is not None
            else QGuiApplication.primaryScreen()
        )
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(target_w, int(avail.width() * 0.90))
            target_h = min(target_h, int(avail.height() * 0.86))
        self.setMinimumSize(780, 480)
        self.resize(target_w, target_h)

        self._doc_title = doc_title
        src_p = Path(source_path) if source_path else Path(doc_title)
        self._default_header_text = src_p.stem
        self._default_footer_text = str(src_p) if source_path else doc_title

        self._pages_with_hl: List[Tuple[str, QImage]] = [
            (label, _gray_array_to_qimage(arr)) for label, arr in pages
        ]
        self._pages_no_hl: Optional[List[Tuple[str, QImage]]] = (
            [(label, _gray_array_to_qimage(arr)) for label, arr in pages_no_highlights]
            if pages_no_highlights is not None
            else None
        )
        self._include_highlights: bool = bool(include_highlights)
        self._pages: List[Tuple[str, QImage]] = (
            self._pages_with_hl
            if (self._include_highlights or self._pages_no_hl is None)
            else self._pages_no_hl
        )
        self._scale_mode: str = "fit"
        self._custom_percent: int = 100
        self._shrink_only: bool = True
        self._margin_in: float = 0.50
        self._gutter_enabled: bool = True
        self._h_align: str = "center"
        self._v_align: str = "middle"

        self._header_enabled: bool = False
        self._header_align: str = "center"
        self._footer_enabled: bool = False
        self._footer_align: str = "center"
        self._active_section: str = "scaling"
        self._updating_controls: bool = False
        self._no_wheel_filter = NoWheelFilter(self)

        self._printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        if self._printer.resolution() <= 0:
            self._printer.setResolution(600)
        self._printer.setFullPage(True)
        self._printer.setDocName(f"Kempis Ink — {doc_title}")
        self._printer.setPageSize(QPageSize(QPageSize.PageSizeId.Letter))
        self._printer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0), QPageLayout.Unit.Inch)

        first_img = self._pages[0][1]
        default_orient = (
            QPageLayout.Orientation.Landscape
            if first_img.width() > first_img.height()
            else QPageLayout.Orientation.Portrait
        )
        self._orientation: QPageLayout.Orientation = default_orient
        self._printer.setPageOrientation(default_orient)

        self._build_ui(default_orient)
        self._sync_fit_readout_if_needed()
        self._preview.updatePreview()
        self._refresh_readout()
        QTimer.singleShot(0, self._preview.fitInView)

    def _build_ui(self, default_orient: QPageLayout.Orientation) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # --- Left: Preview Toolbar + QPrintPreviewWidget ---
        left_col = QWidget()
        left_col.setObjectName("CanvasContainer")
        left_layout = QVBoxLayout(left_col)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        toolbar = QWidget()
        toolbar.setObjectName("CanvasTopBar")
        toolbar.setFixedHeight(42)
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 0, 10, 0)
        tb_layout.setSpacing(6)

        preview_lbl = QLabel("PRINT PREVIEW")
        preview_lbl.setObjectName("PanelTitle")
        tb_layout.addWidget(preview_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        tb_layout.addStretch()

        btn_zoom_out = QPushButton("−")
        btn_zoom_out.setFixedWidth(28)
        btn_zoom_out.setToolTip("Zoom out preview")
        btn_zoom_out.clicked.connect(lambda: self._preview.zoomOut())

        btn_fit_view = QPushButton("Fit Sheet")
        btn_fit_view.clicked.connect(lambda: self._preview.fitInView())

        btn_fit_width = QPushButton("Fit Width")
        btn_fit_width.clicked.connect(lambda: self._preview.fitToWidth())

        btn_zoom_in = QPushButton("+")
        btn_zoom_in.setFixedWidth(28)
        btn_zoom_in.setToolTip("Zoom in preview")
        btn_zoom_in.clicked.connect(lambda: self._preview.zoomIn())

        tb_layout.addWidget(btn_zoom_out)
        tb_layout.addWidget(btn_fit_view)
        tb_layout.addWidget(btn_fit_width)
        tb_layout.addWidget(btn_zoom_in)
        left_layout.addWidget(toolbar)

        self._preview = QPrintPreviewWidget(self._printer, self)
        self._preview.paintRequested.connect(lambda pr: self._paint_pages(pr, is_preview=True))
        left_layout.addWidget(self._preview, 1)

        info_bar = QWidget()
        info_bar.setObjectName("CanvasStatusBar")
        info_layout = QHBoxLayout(info_bar)
        info_layout.setContentsMargins(12, 5, 12, 5)
        self.lbl_print_readout = QLabel("")
        self.lbl_print_readout.setObjectName("ValueReadout")
        info_layout.addWidget(self.lbl_print_readout)
        info_layout.addStretch()
        self.lbl_clip_warn = QLabel("")
        self.lbl_clip_warn.setObjectName("PrintClipWarning")
        info_layout.addWidget(self.lbl_clip_warn)
        left_layout.addWidget(info_bar)

        root.addWidget(left_col, 1)

        v_div = QFrame()
        v_div.setObjectName("PrintSidebarDivider")
        v_div.setFixedWidth(1)
        root.addWidget(v_div)

        # --- Right: Scrollable Accordion Print Settings Sidebar ---
        self.sidebar = QWidget()
        sidebar = self.sidebar
        sidebar.setObjectName("InspectorPanel")
        sidebar.setFixedWidth(320)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(0, 0, 0, 0)
        sb_layout.setSpacing(0)

        sb_layout.addWidget(make_panel_header("PRINT SETTINGS", fixed_height=42))

        scroll = QScrollArea()
        scroll.setObjectName("AccordionScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        acc_container = QWidget()
        acc_container.setObjectName("AccordionContainer")
        acc_layout = QVBoxLayout(acc_container)
        acc_layout.setContentsMargins(8, 8, 8, 8)
        acc_layout.setSpacing(8)

        self.sections: Dict[str, PrintAccordionSection] = {}

        # 1. Page Setup (collapsed by default)
        sec_setup = self._add_section(acc_layout, "setup", "1. Page Setup", expanded=False)
        sec_setup.body_layout.addWidget(make_subsection_title("Orientation:", top_pad=0))

        orient_widget, _orient_radios = self._make_inline_radios(
            [("portrait", "Portrait"), ("landscape", "Landscape")],
            default_key="landscape" if default_orient == QPageLayout.Orientation.Landscape else "portrait",
            on_select=lambda k: self._set_orientation(
                QPageLayout.Orientation.Landscape
                if k == "landscape"
                else QPageLayout.Orientation.Portrait
            ),
        )
        sec_setup.body_layout.addWidget(orient_widget)

        sec_setup.body_layout.addWidget(make_subsection_title("Paper Size:", top_pad=6))
        self.combo_paper = QComboBox()
        for label, size_id in self.PAPER_SIZES:
            self.combo_paper.addItem(label, userData=size_id)
        self.combo_paper.installEventFilter(self._no_wheel_filter)
        self.combo_paper.currentIndexChanged.connect(self._on_paper_changed)
        sec_setup.body_layout.addWidget(self.combo_paper)

        sec_setup.body_layout.addWidget(make_subsection_title("Margins:", top_pad=6))
        margin_widget, _margin_radios = self._make_inline_radios(
            [(0.50, '0.50"'), (0.75, '0.75"')],
            default_key=0.50,
            on_select=self._set_margin_inches,
        )
        sec_setup.body_layout.addWidget(margin_widget)

        self.cb_gutter = QCheckBox()
        self.cb_gutter.setChecked(self._gutter_enabled)
        self.cb_gutter.setToolTip(
            'Add 0.20" extra binding clearance for 3-hole punching '
            "(left edge in Portrait, top edge in Landscape)"
        )
        self.cb_gutter.toggled.connect(self._on_gutter_toggled)
        sec_setup.body_layout.addWidget(self.cb_gutter)
        self._sync_gutter_label()

        # 2. Document Scaling (expanded by default)
        sec_scale = self._add_section(acc_layout, "scaling", "2. Document Scaling", expanded=True)
        scale_box = QWidget()
        scale_layout = QVBoxLayout(scale_box)
        scale_layout.setContentsMargins(0, 0, 0, 0)
        scale_layout.setSpacing(7)

        self.radio_fit = QRadioButton("Fit to Paper")
        self.radio_fit.setChecked(True)
        self.radio_fit.toggled.connect(lambda checked: checked and self._set_scale_mode("fit"))
        scale_layout.addWidget(self.radio_fit)

        self.radio_actual = QRadioButton("Actual Size (300 PPI)")
        self.radio_actual.toggled.connect(lambda checked: checked and self._set_scale_mode("actual"))
        scale_layout.addWidget(self.radio_actual)

        shrink_row = QHBoxLayout()
        shrink_row.setContentsMargins(22, 0, 0, 2)
        self.cb_shrink_only = QCheckBox("Shrink only if larger than paper")
        self.cb_shrink_only.setChecked(True)
        self.cb_shrink_only.setEnabled(False)
        self.cb_shrink_only.toggled.connect(self._on_shrink_only_toggled)
        shrink_row.addWidget(self.cb_shrink_only)
        scale_layout.addLayout(shrink_row)

        self.radio_custom = QRadioButton("Custom Scale (%)")
        self.radio_custom.toggled.connect(lambda checked: checked and self._set_scale_mode("custom"))
        scale_layout.addWidget(self.radio_custom)

        pct_row = QHBoxLayout()
        pct_row.setContentsMargins(0, 2, 0, 0)
        pct_row.setSpacing(10)
        self.slider_scale = QSlider(Qt.Orientation.Horizontal)
        self.slider_scale.setRange(10, 400)
        self.slider_scale.setValue(100)
        self.slider_scale.installEventFilter(self._no_wheel_filter)
        self.slider_scale.valueChanged.connect(self._on_custom_scale_changed)

        self.spin_scale = QSpinBox()
        self.spin_scale.setRange(10, 400)
        self.spin_scale.setSuffix("%")
        self.spin_scale.setFixedWidth(74)
        self.spin_scale.setValue(100)
        self.spin_scale.installEventFilter(self._no_wheel_filter)
        self.spin_scale.valueChanged.connect(self._on_custom_scale_changed)

        pct_row.addWidget(self.slider_scale, 1)
        pct_row.addWidget(self.spin_scale)
        scale_layout.addLayout(pct_row)
        sec_scale.body_layout.addWidget(scale_box)

        # 3. Placement on Page (collapsed by default)
        sec_place = self._add_section(acc_layout, "placement", "3. Placement on Page", expanded=False)
        sec_place.body_layout.addWidget(make_subsection_title("Horizontal:", top_pad=0))
        h_widget, _h_radios = self._make_inline_radios(
            [("left", "Left"), ("center", "Centre"), ("right", "Right")],
            default_key="center",
            on_select=self._set_h_align,
        )
        sec_place.body_layout.addWidget(h_widget)

        sec_place.body_layout.addWidget(make_subsection_title("Vertical:", top_pad=6))
        v_widget, _v_radios = self._make_inline_radios(
            [("top", "Top"), ("middle", "Middle"), ("bottom", "Bottom")],
            default_key="middle",
            on_select=self._set_v_align,
        )
        sec_place.body_layout.addWidget(v_widget)

        # 4. Header & Footer (collapsed by default)
        sec_hf = self._add_section(acc_layout, "header_footer", "4. Header && Footer", expanded=False)
        self.cb_header = QCheckBox("Header")
        self.cb_header.setChecked(False)
        self.cb_header.toggled.connect(self._on_header_toggled)
        sec_hf.body_layout.addWidget(self.cb_header)

        self.edit_header = QLineEdit(self._default_header_text)
        self.edit_header.setPlaceholderText("Header text...")
        self.edit_header.setEnabled(False)
        self.edit_header.textChanged.connect(lambda _: self._preview.updatePreview())
        sec_hf.body_layout.addWidget(self.edit_header)

        h_align_widget, self.header_align_btns = self._make_inline_radios(
            [("left", "Left"), ("center", "Centre"), ("right", "Right")],
            default_key="center",
            on_select=self._set_header_align,
        )
        for b in self.header_align_btns.values():
            b.setEnabled(False)
        sec_hf.body_layout.addWidget(h_align_widget)

        footer_spacer = QWidget()
        footer_spacer.setFixedHeight(6)
        sec_hf.body_layout.addWidget(footer_spacer)

        self.cb_footer = QCheckBox("Footer")
        self.cb_footer.setChecked(False)
        self.cb_footer.toggled.connect(self._on_footer_toggled)
        sec_hf.body_layout.addWidget(self.cb_footer)

        self.edit_footer = QLineEdit(self._default_footer_text)
        self.edit_footer.setPlaceholderText("Footer text...")
        self.edit_footer.setEnabled(False)
        self.edit_footer.textChanged.connect(lambda _: self._preview.updatePreview())
        sec_hf.body_layout.addWidget(self.edit_footer)

        f_align_widget, self.footer_align_btns = self._make_inline_radios(
            [("left", "Left"), ("center", "Centre"), ("right", "Right")],
            default_key="center",
            on_select=self._set_footer_align,
        )
        for b in self.footer_align_btns.values():
            b.setEnabled(False)
        sec_hf.body_layout.addWidget(f_align_widget)

        acc_layout.addStretch(1)
        scroll.setWidget(acc_container)
        sb_layout.addWidget(scroll, 1)

        if self._pages_no_hl is not None:
            hl_wrap = QWidget()
            hl_wrap.setObjectName("AccordionContainer")
            hw_lay = QHBoxLayout(hl_wrap)
            hw_lay.setContentsMargins(8, 2, 8, 8)
            hw_lay.setSpacing(0)

            hl_card = QFrame()
            hl_card.setObjectName("AccordionCard")
            hc_lay = QHBoxLayout(hl_card)
            hc_lay.setContentsMargins(12, 8, 12, 8)
            self.cb_include_highlights = QCheckBox("Include Highlights (Colour)")
            self.cb_include_highlights.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self.cb_include_highlights.setChecked(self._include_highlights)
            self.cb_include_highlights.setToolTip(
                "Include or omit colour highlights on the printed page"
            )
            self.cb_include_highlights.toggled.connect(self._on_include_highlights_toggled)
            hc_lay.addWidget(self.cb_include_highlights)
            hw_lay.addWidget(hl_card)
            sb_layout.addWidget(hl_wrap)

        footer = QWidget()
        footer.setObjectName("ExportFooter")
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(12, 8, 12, 10)
        f_layout.setSpacing(8)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)

        btn_print = QPushButton("Print...")
        btn_print.setObjectName("ExportButton")
        btn_print.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_print.clicked.connect(self._on_print_clicked)

        f_layout.addWidget(btn_cancel)
        f_layout.addWidget(btn_print, 1)
        sb_layout.addWidget(footer)

        root.addWidget(sidebar)

    def _add_section(
        self, layout: QVBoxLayout, key: str, title: str, expanded: bool = False
    ) -> PrintAccordionSection:
        sec = PrintAccordionSection(key, title, expanded=expanded)
        sec.header_clicked.connect(self._on_section_header_clicked)
        self.sections[key] = sec
        layout.addWidget(sec)
        return sec

    def _on_section_header_clicked(self, key: str) -> None:
        if self._active_section == key:
            self._active_section = ""
            for sec in self.sections.values():
                sec.set_expanded(False)
        else:
            self._active_section = key
            for s_key, sec in self.sections.items():
                sec.set_expanded(s_key == key)

    def _make_inline_radios(
        self,
        options: list,
        default_key,
        on_select,
    ) -> Tuple[QWidget, Dict[object, QRadioButton]]:
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        grp = QButtonGroup(container)
        grp.setExclusive(True)
        radios: Dict[object, QRadioButton] = {}
        for key, text in options:
            rb = QRadioButton(text)
            grp.addButton(rb)
            row.addWidget(rb)
            radios[key] = rb
        radios[default_key].setChecked(True)
        for key, rb in radios.items():
            rb.toggled.connect(lambda checked, k=key: checked and on_select(k))
        row.addStretch(1)
        return container, radios

    # --- Controls & Preview Sync ---

    def _set_orientation(self, orientation: QPageLayout.Orientation) -> None:
        self._orientation = orientation
        self._printer.setPageOrientation(orientation)
        self._sync_gutter_label()
        self._sync_fit_readout_if_needed()
        self._preview.updatePreview()
        self._preview.fitInView()
        self._refresh_readout()

    def _sync_gutter_label(self) -> None:
        if not hasattr(self, "cb_gutter"):
            return
        is_land = self._orientation == QPageLayout.Orientation.Landscape
        edge = "top" if is_land else "left"
        self.cb_gutter.setText(f'Add 0.20" binding gutter ({edge})')

    def _on_gutter_toggled(self, checked: bool) -> None:
        self._gutter_enabled = bool(checked)
        self._sync_fit_readout_if_needed()
        self._preview.updatePreview()
        self._refresh_readout()

    def _on_paper_changed(self, index: int) -> None:
        if index < 0:
            return
        size_id = self.combo_paper.itemData(index)
        if size_id is not None:
            self._printer.setPageSize(QPageSize(size_id))
            self._sync_fit_readout_if_needed()
            self._preview.updatePreview()
            self._preview.fitInView()
            self._refresh_readout()

    def _set_margin_inches(self, margin_in: float) -> None:
        self._margin_in = float(margin_in)
        self._sync_fit_readout_if_needed()
        self._preview.updatePreview()
        self._refresh_readout()

    def _sync_fit_readout_if_needed(self) -> None:
        if self._scale_mode == "fit" and hasattr(self, "slider_scale"):
            _, eff_pct, _ = self._current_page_metrics(0)
            self._set_scale_widgets(int(max(10, min(400, math.floor(eff_pct)))))

    def _set_h_align(self, align: str) -> None:
        self._h_align = align
        self._preview.updatePreview()

    def _set_v_align(self, align: str) -> None:
        self._v_align = align
        self._preview.updatePreview()

    def _on_header_toggled(self, checked: bool) -> None:
        self._header_enabled = checked
        self.edit_header.setEnabled(checked)
        for b in self.header_align_btns.values():
            b.setEnabled(checked)
        self._preview.updatePreview()

    def _set_header_align(self, align: str) -> None:
        self._header_align = align
        self._preview.updatePreview()

    def _on_footer_toggled(self, checked: bool) -> None:
        self._footer_enabled = checked
        self.edit_footer.setEnabled(checked)
        for b in self.footer_align_btns.values():
            b.setEnabled(checked)
        self._preview.updatePreview()

    def _set_footer_align(self, align: str) -> None:
        self._footer_align = align
        self._preview.updatePreview()

    def _set_scale_mode(self, mode: str) -> None:
        self._scale_mode = mode
        self.cb_shrink_only.setEnabled(mode == "actual")
        if mode == "fit":
            self._sync_fit_readout_if_needed()
        elif mode == "actual":
            self._set_scale_widgets(100)
        self._preview.updatePreview()
        self._refresh_readout()

    def _on_shrink_only_toggled(self, checked: bool) -> None:
        self._shrink_only = checked
        self._preview.updatePreview()
        self._refresh_readout()

    def _set_scale_widgets(self, value: int) -> None:
        self._updating_controls = True
        self._custom_percent = value
        self.slider_scale.setValue(value)
        self.spin_scale.setValue(value)
        self._updating_controls = False

    def _on_custom_scale_changed(self, value: int) -> None:
        if self._updating_controls:
            return
        self._set_scale_widgets(value)
        if not self.radio_custom.isChecked():
            self.radio_custom.setChecked(True)
        else:
            self._preview.updatePreview()
            self._refresh_readout()

    def _gutter_insets_in(self) -> Tuple[float, float]:
        """Return (left_gutter_in, top_gutter_in) for 3-hole binding clearance."""
        if not self._gutter_enabled:
            return 0.0, 0.0
        is_land = self._orientation == QPageLayout.Orientation.Landscape
        return (0.0, self.GUTTER_IN) if is_land else (self.GUTTER_IN, 0.0)

    def _document_box_in_paper(self, paper_rect: QRectF, dpi_x: float, dpi_y: float) -> QRectF:
        """Compute the document box inside the full physical paper with margins and optional binding gutter."""
        g_left_in, g_top_in = self._gutter_insets_in()
        dx = max(dpi_x, 72.0)
        dy = max(dpi_y, 72.0)
        left_pad = (self._margin_in + g_left_in) * dx
        right_pad = self._margin_in * dx
        top_pad = (self._margin_in + g_top_in) * dy
        bot_pad = self._margin_in * dy
        return QRectF(
            paper_rect.left() + left_pad,
            paper_rect.top() + top_pad,
            max(10.0, paper_rect.width() - left_pad - right_pad),
            max(10.0, paper_rect.height() - top_pad - bot_pad),
        )

    def _header_footer_offset_in(self) -> float:
        """Header/footer distance from paper edge: 0.30\" for 0.50\" margins, 0.55\" for 0.75\"."""
        return 0.30 if self._margin_in <= 0.55 else 0.55

    @staticmethod
    def _effective_dpi(printer: QPrinter) -> Tuple[float, float]:
        res = float(printer.resolution() or 0)
        dpi_x = float(printer.logicalDpiX() or res or 600.0)
        dpi_y = float(printer.logicalDpiY() or res or 600.0)
        return max(dpi_x, 72.0), max(dpi_y, 72.0)

    def _effective_paper_rect(self) -> Tuple[QRectF, float, float]:
        if self._printer.resolution() <= 0:
            self._printer.setResolution(600)
        dpi_x, dpi_y = self._effective_dpi(self._printer)
        paper_rect = QRectF(self._printer.paperRect(QPrinter.Unit.DevicePixel))
        if paper_rect.width() <= 0.0 or paper_rect.height() <= 0.0:
            sz_in = self._printer.pageLayout().pageSize().size(QPageSize.Unit.Inch)
            w_in, h_in = float(sz_in.width()), float(sz_in.height())
            if self._orientation == QPageLayout.Orientation.Landscape:
                w_in, h_in = max(w_in, h_in), min(w_in, h_in)
            else:
                w_in, h_in = min(w_in, h_in), max(w_in, h_in)
            return QRectF(0.0, 0.0, w_in * dpi_x, h_in * dpi_y), dpi_x, dpi_y
        return QRectF(0.0, 0.0, paper_rect.width(), paper_rect.height()), dpi_x, dpi_y

    def _current_page_metrics(self, page_idx: int) -> Tuple[QRectF, float, bool]:
        _, qimg = self._pages[page_idx]
        paper_rect, dpi_x, dpi_y = self._effective_paper_rect()
        doc_box = self._document_box_in_paper(paper_rect, dpi_x, dpi_y)
        return compute_print_placement(
            qimg.width(),
            qimg.height(),
            doc_box,
            dpi_x,
            dpi_y,
            self._scale_mode,
            self._custom_percent,
            self._shrink_only,
            self._h_align,
            self._v_align,
        )

    def _refresh_readout(self) -> None:
        idx = 0
        label, qimg = self._pages[idx]
        _, eff_pct, clipped = self._current_page_metrics(idx)
        in_w = (qimg.width() / 300.0) * (eff_pct / 100.0)
        in_h = (qimg.height() / 300.0) * (eff_pct / 100.0)
        self.lbl_print_readout.setText(
            f"{label}: {qimg.width()}×{qimg.height()}px  •  "
            f'Print Size: {in_w:.2f}" × {in_h:.2f}" ({eff_pct:.0f}% @ 300 PPI)'
        )
        if clipped:
            self.lbl_clip_warn.setText("Exceeds printable area!")
        else:
            self.lbl_clip_warn.setText("")

    def _draw_header_and_footer(
        self,
        painter: QPainter,
        paper_h: float,
        doc_box: QRectF,
        dpi_y: float,
        warn_red: bool,
    ) -> None:
        hf_in = self._header_footer_offset_in()
        painter.setPen(QColor(220, 38, 38) if warn_red else QColor(24, 24, 28))

        if self._header_enabled and self.edit_header.text().strip():
            header_text = self.edit_header.text().strip()
            h_font = QFont("Times New Roman", 12, QFont.Weight.Bold)
            painter.setFont(h_font)
            fm = QFontMetricsF(h_font, painter.device())
            elided = fm.elidedText(header_text, Qt.TextElideMode.ElideMiddle, doc_box.width())
            line_h = fm.height()
            _, g_top_in = self._gutter_insets_in()
            center_y = (hf_in + g_top_in) * dpi_y
            h_rect = QRectF(doc_box.left(), center_y - line_h * 0.65, doc_box.width(), line_h * 1.3)
            painter.drawText(
                h_rect,
                int(_qt_h_align(self._header_align) | Qt.AlignmentFlag.AlignVCenter),
                elided,
            )

        if self._footer_enabled and self.edit_footer.text().strip():
            footer_text = self.edit_footer.text().strip()
            f_font = QFont("Arial", 9)
            painter.setFont(f_font)
            fm = QFontMetricsF(f_font, painter.device())
            center_y = paper_h - (hf_in * dpi_y)

            if self._margin_in <= 0.55:
                elided = fm.elidedText(footer_text, Qt.TextElideMode.ElideMiddle, doc_box.width())
                line_h = fm.height()
                f_rect = QRectF(
                    doc_box.left(), center_y - line_h * 0.65, doc_box.width(), line_h * 1.3
                )
                painter.drawText(
                    f_rect,
                    int(_qt_h_align(self._footer_align) | Qt.AlignmentFlag.AlignVCenter),
                    elided,
                )
            else:
                band_top = doc_box.bottom() + 0.04 * dpi_y
                band_bottom = paper_h - 0.22 * dpi_y
                band_h = max(fm.height() * 1.3, band_bottom - band_top)
                f_rect = QRectF(doc_box.left(), band_top, doc_box.width(), band_h)
                flags = int(
                    _qt_h_align(self._footer_align)
                    | Qt.AlignmentFlag.AlignVCenter
                    | Qt.TextFlag.TextWordWrap
                )
                needed = fm.boundingRect(
                    QRectF(0, 0, doc_box.width(), band_h * 3),
                    int(Qt.TextFlag.TextWordWrap),
                    footer_text,
                )
                if needed.width() > doc_box.width() + 2.0:
                    flags = int(
                        _qt_h_align(self._footer_align)
                        | Qt.AlignmentFlag.AlignVCenter
                        | Qt.TextFlag.TextWrapAnywhere
                    )
                painter.drawText(f_rect, flags, footer_text)

    def _paint_pages(self, printer: QPrinter, is_preview: bool = False) -> None:
        painter = QPainter(printer)
        if not painter.isActive():
            return
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            viewport_rect = QRectF(painter.viewport())
            dpi_x, dpi_y = self._effective_dpi(printer)
            doc_box = self._document_box_in_paper(viewport_rect, dpi_x, dpi_y)

            for idx, (_label, qimg) in enumerate(self._pages):
                if idx > 0:
                    printer.newPage()
                draw_rect, _, clipped = compute_print_placement(
                    qimg.width(),
                    qimg.height(),
                    doc_box,
                    dpi_x,
                    dpi_y,
                    self._scale_mode,
                    self._custom_percent,
                    self._shrink_only,
                    self._h_align,
                    self._v_align,
                )
                painter.drawImage(draw_rect, qimg)

                # Preview-only 1px grey cosmetic hairline around the image (never sent to printer)
                if is_preview:
                    painter.save()
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(168, 168, 178), 0.0))
                    painter.drawRect(draw_rect)
                    painter.restore()

                self._draw_header_and_footer(
                    painter,
                    viewport_rect.height(),
                    doc_box,
                    dpi_y,
                    warn_red=(is_preview and clipped),
                )
        finally:
            painter.end()

    def _on_include_highlights_toggled(self, checked: bool) -> None:
        self._include_highlights = bool(checked)
        self._pages = (
            self._pages_with_hl
            if (self._include_highlights or self._pages_no_hl is None)
            else self._pages_no_hl
        )
        self._refresh_readout()
        self._preview.updatePreview()

    def _on_print_clicked(self) -> None:
        any_clipped = any(self._current_page_metrics(i)[2] for i in range(len(self._pages)))
        if any_clipped:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Image Exceeds Printable Margins")
            box.setText("The scaled document extends beyond the selected printable margins.")
            box.setInformativeText(
                "Parts of the page or Header/Footer may overlap or clip. "
                "Do you want to print anyway?"
            )
            btn_anyway = box.addButton("Print Anyway", QMessageBox.ButtonRole.AcceptRole)
            btn_cancel = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_cancel)
            box.exec()
            if box.clickedButton() != btn_anyway:
                return

        dlg = QPrintDialog(self._printer, self)
        dlg.setWindowTitle(f"Print — {self._doc_title}")
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._paint_pages(self._printer, is_preview=False)
            self.accept()
