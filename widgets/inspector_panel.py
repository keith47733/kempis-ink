"""Right Restoration Tools: LAYOUT (1-4) + CLEANUP (5-6) + OUTPUT (Ink Usage, PRINT & EXPORT)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from state import CROP_ASPECT_RATIOS, TOOL_STEP_DEFS, PageState, ProjectState, clamp
from widgets.common import (
    ASSETS_DIR,
    NoWheelFilter,
    make_divider,
    make_panel_header,
    make_reset_icon_button,
    make_subsection_title,
    make_ui_card,
    make_ui_card_with_header,
    set_dynamic_property,
)
from widgets.curve_widget import CurveWidget
from widgets.inspector_widgets import (
    ClickableToolCaption,
    ToolRailRow,
    ToolSectionCard,
)

__all__ = ["InspectorPanel", "ToolSectionCard"]

_STEP_LABELS: Dict[str, str] = {pid: label for pid, label, _shortcut in TOOL_STEP_DEFS}
_LAYOUT_STEPS: Tuple[Tuple[str, str], ...] = tuple(
    (pid, label) for pid, label, _sc in TOOL_STEP_DEFS[:4]
)
_CLEANUP_STEPS: Tuple[Tuple[str, str], ...] = tuple(
    (pid, label) for pid, label, _sc in TOOL_STEP_DEFS[4:]
)


class InspectorPanel(QWidget):
    """Right sidebar with LAYOUT (1-4), CLEANUP (5-6), and sticky OUTPUT (Ink Usage, PRINT & EXPORT)."""

    # Preset signals
    preset_selected = Signal(str)
    preset_save_current = Signal()
    preset_save_as = Signal(str)
    preset_reset = Signal()
    preset_manage_requested = Signal()

    # Accordion exclusivity & header reset signals
    active_panel_changed = Signal(str)
    section_reset_requested = Signal(str)

    # Steps 1 & 2: Rotate / Deskew
    deskew_grid_toggled = Signal(bool)

    # Step 3: Crop
    crop_aspect_changed = Signal(str, bool)
    crop_left_page_requested = Signal()
    crop_right_page_requested = Signal()

    # Step 4: Padding
    margin_px_changed = Signal(int)

    # Step 5: Paper / Ink
    even_paper_changed = Signal(int)
    lighten_paper_changed = Signal(int)
    darken_text_changed = Signal(int)
    sharpen_ink_changed = Signal(int)
    curve_points_changed = Signal(list)
    reset_curve_requested = Signal()

    # Step 6: Touch-Up (mode, radius, strength, hl_shape, hl_fill, hl_color, hl_thickness)
    brush_settings_changed = Signal(str, float, float, str, bool, str, float)
    selected_touchup_params_changed = Signal(dict)
    undo_stroke_requested = Signal()

    # Sticky Footer
    print_requested = Signal()
    export_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorPanel")
        self.setMinimumWidth(442)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)

        self._updating_ui = False
        self._doc_loaded = False
        self._active_preset_name: str = ""
        self._active_preset_modified: bool = False
        self._active_preset_protected: bool = False
        self._matches_default_preset: bool = False
        self._active_panel = ""
        self._leaf_longest_px: int = 4000
        self._brush_mode = "inpaint"
        self._brush_radii_px: Dict[str, int] = {"inpaint": 75, "ink_boost": 40}
        self._brush_strength: int = 55
        self._hl_shape: str = "line"
        self._hl_fill: bool = False
        self._hl_color: str = "yellow"
        self._hl_thickness_px: int = 30
        self._editing_selected_mark: bool = False
        self._crop_aspect_landscape: bool = False
        self._last_ink_usage_pct: Optional[int] = None
        self._no_wheel_filter = NoWheelFilter(self)
        self._scroll_anim: Optional[QPropertyAnimation] = None

        reset_svg = ASSETS_DIR / "reset_tool.svg"
        self._reset_icon = QIcon(str(reset_svg)) if reset_svg.is_file() else QIcon()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header (unified 44px Panel Header Bar height)
        self.header_bar = make_panel_header("RESTORATION TOOLS", fixed_height=44)
        root.addWidget(self.header_bar)

        # 2-Column Body Tray: [ Left Fixed Workflow Rail (with VIEW..OUTPUT) | Right Active Tool Card ]
        tray = QWidget()
        tray.setObjectName("ToolsTray")
        tray_layout = QHBoxLayout(tray)
        tray_layout.setContentsMargins(8, 8, 8, 8)
        tray_layout.setSpacing(8)

        self.rail_rows: Dict[str, ToolRailRow] = {}
        self.sections: Dict[str, ToolSectionCard] = {}

        # --- Column 2 (Right Edge): Active Tool Card Scroll Host ---
        detail_col = QWidget()
        detail_layout = QVBoxLayout(detail_col)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(0)

        self.tools_scroll = QScrollArea()
        self.tools_scroll.setObjectName("AccordionScroll")
        self.tools_scroll.setWidgetResizable(True)
        self.tools_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        stack_host = QWidget()
        stack_host.setObjectName("AccordionContainer")
        stack_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        stack_host_layout = QVBoxLayout(stack_host)
        stack_host_layout.setContentsMargins(0, 0, 0, 0)
        stack_host_layout.setSpacing(0)

        self._cards_by_id: Dict[str, QWidget] = {}

        # --- Column 1 (Left, near Canvas): Fixed Vertical Workflow Rail ---
        self.workflow_rail = QWidget()
        self.workflow_rail.setObjectName("WorkflowRail")
        self.workflow_rail.setFixedWidth(160)
        rail_layout = QVBoxLayout(self.workflow_rail)
        rail_layout.setContentsMargins(0, 0, 0, 0)
        rail_layout.setSpacing(8)

        def _make_group_card(
            group_title: str, items: Tuple[Tuple[str, str], ...], checkable_preview: bool = False
        ) -> Tuple[QFrame, QWidget, QLabel]:
            card, b_lay, hdr, lbl = make_ui_card_with_header(
                group_title,
                body_margins=(4, 5, 4, 5),
                body_spacing=3,
                active=False,
            )
            for pid, short_label in items:
                row = ToolRailRow(pid, short_label, reset_icon=self._reset_icon)
                if checkable_preview:
                    row.title_btn.setCheckable(True)
                    row.title_btn.setChecked(True)
                    row.title_btn.setToolTip(
                        "View Before / After comparison wipe and summary of active adjustments"
                    )
                    row.clicked.connect(lambda _pid="": self.collapse_all(emit=True))
                else:
                    row.clicked.connect(self._on_section_header_clicked)
                    row.reset_clicked.connect(self.section_reset_requested.emit)
                self.rail_rows[pid] = row
                b_lay.addWidget(row)
            rail_layout.addWidget(card)
            return card, hdr, lbl

        _preview_card, self._preview_hdr, self._preview_hdr_lbl = _make_group_card(
            "VIEW", (("", "Before / After"),), checkable_preview=True
        )
        self._preview_row = self.rail_rows[""]
        self.btn_before_after = self._preview_row.title_btn

        self._layout_card, self._layout_hdr, self._layout_hdr_lbl = _make_group_card(
            "LAYOUT",
            _LAYOUT_STEPS,
        )
        self._cleanup_card, self._cleanup_hdr, self._cleanup_hdr_lbl = _make_group_card(
            "CLEANUP",
            _CLEANUP_STEPS,
        )
        rail_layout.addStretch(1)

        # --- OUTPUT Card (Pinned cleanly at bottom of the Workflow Rail) ---
        self.output_footer, out_body_layout, _out_hdr, _out_title = (
            make_ui_card_with_header(
                "OUTPUT",
                body_margins=(10, 9, 10, 10),
                body_spacing=7,
            )
        )

        ink_row = QHBoxLayout()
        ink_row.setContentsMargins(0, 0, 0, 1)
        ink_row.setSpacing(4)

        ink_tip = (
            "Estimated change in printer ink or toner compared to printing the unaltered original "
            "image (combines paper whitening, cropping, touch-up, and highlights)."
        )
        self.lbl_ink_title = QLabel("Est. Ink:")
        self.lbl_ink_title.setObjectName("InkDeltaLabel")
        self.lbl_ink_title.setToolTip(ink_tip)

        self.lbl_ink_pct = QLabel("--")
        self.lbl_ink_pct.setObjectName("InkSavingsReadout")
        self.lbl_ink_pct.setProperty("increased", False)
        self.lbl_ink_pct.setToolTip(ink_tip)

        ink_row.addStretch(1)
        ink_row.addWidget(self.lbl_ink_title)
        ink_row.addWidget(self.lbl_ink_pct)
        ink_row.addStretch(1)
        out_body_layout.addLayout(ink_row)

        self.print_btn = QPushButton("PRINT")
        self.print_btn.setObjectName("PrintButton")
        self.print_btn.setFixedHeight(32)
        self.print_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.print_btn.setToolTip("Open Print Preview & Scaling")
        self.print_btn.clicked.connect(self.print_requested.emit)
        out_body_layout.addWidget(self.print_btn)

        self.export_btn = QPushButton("EXPORT")
        self.export_btn.setObjectName("ExportButton")
        self.export_btn.setFixedHeight(32)
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_btn.setToolTip("Choose Quality Preset and Export Location")
        self.export_btn.clicked.connect(self.export_requested.emit)
        out_body_layout.addWidget(self.export_btn)

        rail_layout.addWidget(self.output_footer, 0)

        # Build Overview Card + 6 Tool Cards into Column 2 after rail_rows exist
        self.overview_card = self._build_overview_card()
        self._cards_by_id[""] = self.overview_card
        stack_host_layout.addWidget(self.overview_card, 0, Qt.AlignmentFlag.AlignTop)

        self._build_rotate_section(stack_host_layout)
        self._build_deskew_section(stack_host_layout)
        self._build_crop_section(stack_host_layout)
        self._build_margins_section(stack_host_layout)
        self._build_light_section(stack_host_layout)
        self._build_touchup_section(stack_host_layout)

        stack_host_layout.addStretch(1)
        self.tools_scroll.setWidget(stack_host)
        detail_layout.addWidget(self.tools_scroll, 1)

        tray_layout.addWidget(self.workflow_rail, 0)
        tray_layout.addWidget(detail_col, 1)
        root.addWidget(tray, 1)

        # Start in Before / After overview and lock tools until a document opens
        self.collapse_all(emit=False)
        self.set_document_loaded(False)

    # --- Section builders ---

    def _make_reset_icon_btn(self, tooltip: str) -> QPushButton:
        return make_reset_icon_button(self._reset_icon, tooltip)

    def _make_inline_spinbox(
        self,
        lo: int,
        hi: int,
        init_val: int,
        suffix: str,
        *,
        width: int = 68,
        special_zero_text: str = "",
        tooltip: str = "",
    ) -> QSpinBox:
        spin = QSpinBox()
        spin.setObjectName("InlineValueSpin")
        spin.setRange(lo, hi)
        spin.setValue(init_val)
        if suffix:
            spin.setSuffix(suffix)
        if special_zero_text:
            spin.setSpecialValueText(special_zero_text)
        spin.setFixedSize(width, 22)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        spin.setKeyboardTracking(False)
        if tooltip:
            spin.setToolTip(tooltip)
        spin.installEventFilter(self._no_wheel_filter)
        return spin

    @staticmethod
    def _set_slider_and_spin(slider: QSlider, spin: QSpinBox, value: int) -> None:
        slider.blockSignals(True)
        spin.blockSignals(True)
        slider.setValue(int(value))
        spin.setValue(int(value))
        slider.blockSignals(False)
        spin.blockSignals(False)

    def _make_slider_row(
        self,
        parent_layout: QVBoxLayout,
        label_text: str,
        default_val: int,
        tooltip: str,
        on_change,
        on_reset,
        *,
        special_zero_text: str = "",
    ) -> Tuple[QSlider, QSpinBox, QPushButton]:
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        lbl = QLabel(label_text)
        lbl.setToolTip(tooltip)
        reset_btn = self._make_reset_icon_btn(f"Reset {label_text.rstrip(':')} to default")
        reset_btn.clicked.connect(on_reset)
        hdr.addWidget(lbl)
        hdr.addStretch(1)
        hdr.addWidget(reset_btn)
        parent_layout.addLayout(hdr)

        ctrl_row = QHBoxLayout()
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        ctrl_row.setSpacing(6)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(default_val)
        slider.setToolTip(tooltip)
        slider.installEventFilter(self._no_wheel_filter)

        spin = self._make_inline_spinbox(
            0, 100, default_val, "%", width=66, special_zero_text=special_zero_text, tooltip=tooltip
        )

        def _from_slider(val: int) -> None:
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
            on_change(val)

        slider.valueChanged.connect(_from_slider)
        spin.valueChanged.connect(slider.setValue)

        ctrl_row.addWidget(slider, 1)
        ctrl_row.addWidget(spin)
        parent_layout.addLayout(ctrl_row)
        return slider, spin, reset_btn

    def _make_labeled_slider(
        self,
        parent_layout: QVBoxLayout,
        label_text: str,
        lo: int,
        hi: int,
        init_val: int,
        suffix: str,
        on_change,
    ) -> Tuple[QSlider, QSpinBox]:
        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.addWidget(QLabel(label_text))
        hdr.addStretch()
        parent_layout.addLayout(hdr)

        ctrl_row = QHBoxLayout()
        ctrl_row.setContentsMargins(0, 0, 0, 0)
        ctrl_row.setSpacing(6)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(init_val)
        slider.installEventFilter(self._no_wheel_filter)

        spin = self._make_inline_spinbox(lo, hi, init_val, suffix, width=70)

        def _from_slider(val: int) -> None:
            spin.blockSignals(True)
            spin.setValue(val)
            spin.blockSignals(False)
            on_change(val)

        slider.valueChanged.connect(_from_slider)
        spin.valueChanged.connect(slider.setValue)

        ctrl_row.addWidget(slider, 1)
        ctrl_row.addWidget(spin)
        parent_layout.addLayout(ctrl_row)
        return slider, spin

    def _build_overview_card(self) -> QFrame:
        card, b_lay = make_ui_card(
            "BEFORE / AFTER",
            header_margins=(12, 0, 12, 0),
            header_height=32,
            body_margins=(12, 10, 12, 12),
            body_spacing=8,
            active=True,
        )

        hint = QLabel(
            "Drag the blue divider across the scan to compare Original vs. Restored, "
            "or choose a restoration tool from the rail."
        )
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        b_lay.addWidget(hint)
        b_lay.addWidget(make_divider())

        self._overview_labels: Dict[str, QLabel] = {}
        for pid, label, _shortcut in TOOL_STEP_DEFS:
            row_frame = QFrame()
            row_frame.setObjectName("OverviewInfoRow")
            r_lay = QHBoxLayout(row_frame)
            r_lay.setContentsMargins(9, 5, 9, 5)
            r_lay.setSpacing(6)
            name_lbl = QLabel(label)
            name_lbl.setObjectName("OverviewRowName")
            val_lbl = QLabel("Untouched")
            val_lbl.setObjectName("OverviewRowValue")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            r_lay.addWidget(name_lbl)
            r_lay.addStretch(1)
            r_lay.addWidget(val_lbl)
            b_lay.addWidget(row_frame)
            self._overview_labels[pid] = val_lbl

        return card

    def _register_section(
        self,
        host_layout: QVBoxLayout,
        panel_id: str,
        title: str,
    ) -> ToolSectionCard:
        rail_row = self.rail_rows[panel_id]
        sec = ToolSectionCard(panel_id, title, reset_icon=self._reset_icon, rail_row=rail_row)
        sec.reset_clicked.connect(self.section_reset_requested.emit)
        sec.done_clicked.connect(lambda: self.collapse_all(emit=True))
        sec.setVisible(False)
        self.sections[panel_id] = sec
        self._cards_by_id[panel_id] = sec
        host_layout.addWidget(sec, 0, Qt.AlignmentFlag.AlignTop)
        return sec

    def _build_rotate_section(self, host_layout: QVBoxLayout) -> None:
        sec = self._register_section(host_layout, "rotate", _STEP_LABELS["rotate"])

        hint = QLabel(
            "Use the rotate bar below the document for 90° turns or fine leveling "
            "against the static horizontal and vertical alignment grid."
        )
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        sec.body_layout.addWidget(hint)

        rot_foot = QHBoxLayout()
        rot_foot.setContentsMargins(0, 2, 0, 0)
        rot_foot.setSpacing(6)

        self.cb_rotate_grid = QCheckBox("Static Alignment Grid")
        self.cb_rotate_grid.setChecked(True)
        self.cb_rotate_grid.toggled.connect(self._on_grid_checkbox_toggled)
        rot_foot.addWidget(self.cb_rotate_grid)
        rot_foot.addStretch(1)
        sec.body_layout.addLayout(rot_foot)

    def _build_deskew_section(self, host_layout: QVBoxLayout) -> None:
        sec = self._register_section(host_layout, "deskew", _STEP_LABELS["deskew"])

        hint = QLabel(
            "Drag the 4 blue corner handles onto skewed page borders or text columns "
            "(warps straight on Done)."
        )
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        sec.body_layout.addWidget(hint)

        deskew_foot = QHBoxLayout()
        deskew_foot.setContentsMargins(0, 2, 0, 0)
        deskew_foot.setSpacing(6)

        self.cb_deskew_grid = QCheckBox("Warping Grid Guides")
        self.cb_deskew_grid.setChecked(True)
        self.cb_deskew_grid.toggled.connect(self._on_grid_checkbox_toggled)
        deskew_foot.addWidget(self.cb_deskew_grid)
        deskew_foot.addStretch(1)

        sec.body_layout.addLayout(deskew_foot)

    def _build_crop_section(self, host_layout: QVBoxLayout) -> None:
        sec = self._register_section(host_layout, "crop", _STEP_LABELS["crop"])

        hint = QLabel("Drag the 8 handles on the preview to crop edges.")
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        sec.body_layout.addWidget(hint)

        aspect_row = QHBoxLayout()
        aspect_row.setContentsMargins(0, 2, 0, 0)
        aspect_row.setSpacing(6)
        aspect_row.addWidget(make_subsection_title("Aspect:"))

        self.combo_crop_aspect = QComboBox()
        self.combo_crop_aspect.setObjectName("CropAspectCombo")
        self.combo_crop_aspect.setFixedHeight(25)
        self.combo_crop_aspect.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.combo_crop_aspect.setMinimumContentsLength(10)
        self.combo_crop_aspect.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for key, p_lbl, _l_lbl, _ratio in CROP_ASPECT_RATIOS:
            self.combo_crop_aspect.addItem(p_lbl, userData=key)
        self.combo_crop_aspect.installEventFilter(self._no_wheel_filter)
        self.combo_crop_aspect.currentIndexChanged.connect(self._on_crop_aspect_combo_changed)
        aspect_row.addWidget(self.combo_crop_aspect, 1)

        self.btn_flip_crop_aspect = QPushButton("Flip")
        self.btn_flip_crop_aspect.setProperty("class", "presetCompactBtn")
        self.btn_flip_crop_aspect.setFixedSize(40, 25)
        self.btn_flip_crop_aspect.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_flip_crop_aspect.setEnabled(False)
        self.btn_flip_crop_aspect.setToolTip("Flip between Portrait and Landscape aspect ratio")
        self.btn_flip_crop_aspect.clicked.connect(self._on_flip_crop_aspect)
        aspect_row.addWidget(self.btn_flip_crop_aspect)
        sec.body_layout.addLayout(aspect_row)

        spread_row = QHBoxLayout()
        spread_row.setContentsMargins(0, 2, 0, 0)
        spread_row.setSpacing(6)
        spread_row.addWidget(make_subsection_title("Quick:"))

        self.btn_crop_left = QPushButton("Left Page")
        self.btn_crop_left.setToolTip("Snap crop to the left page and centre spine of a two-page spread")
        self.btn_crop_left.clicked.connect(self.crop_left_page_requested.emit)

        self.btn_crop_right = QPushButton("Right Page")
        self.btn_crop_right.setToolTip("Snap crop to the right page and centre spine of a two-page spread")
        self.btn_crop_right.clicked.connect(self.crop_right_page_requested.emit)

        spread_row.addWidget(self.btn_crop_left, 1)
        spread_row.addWidget(self.btn_crop_right, 1)
        sec.body_layout.addLayout(spread_row)

    def _build_margins_section(self, host_layout: QVBoxLayout) -> None:
        sec = self._register_section(host_layout, "margins", _STEP_LABELS["margins"])

        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("White Padding:"))
        hdr.addStretch()
        sec.body_layout.addLayout(hdr)

        m_row = QHBoxLayout()
        m_row.setContentsMargins(0, 0, 0, 0)
        m_row.setSpacing(6)

        self.slider_margin = QSlider(Qt.Orientation.Horizontal)
        self.slider_margin.setRange(0, 200)
        self.slider_margin.setValue(0)
        self.slider_margin.installEventFilter(self._no_wheel_filter)

        self.spin_margin = self._make_inline_spinbox(
            0, 200, 0, " px", width=72, tooltip="White padding around trimmed document edges"
        )
        self.slider_margin.valueChanged.connect(self._on_margin_slider_changed)
        self.spin_margin.valueChanged.connect(self.slider_margin.setValue)

        m_row.addWidget(self.slider_margin, 1)
        m_row.addWidget(self.spin_margin)
        sec.body_layout.addLayout(m_row)

        presets_row = QHBoxLayout()
        presets_row.setContentsMargins(0, 2, 0, 0)
        presets_row.setSpacing(6)

        self.btn_margin_10 = QPushButton("10 px")
        self.btn_margin_10.setProperty("class", "presetCompactBtn")
        self.btn_margin_10.setFixedHeight(24)
        self.btn_margin_10.setToolTip("Apply 10 px white padding")
        self.btn_margin_10.clicked.connect(lambda: self.slider_margin.setValue(10))

        self.btn_margin_default = QPushButton("20 px")
        self.btn_margin_default.setProperty("class", "presetCompactBtn")
        self.btn_margin_default.setFixedHeight(24)
        self.btn_margin_default.setToolTip("Apply standard archival 20 px white padding")
        self.btn_margin_default.clicked.connect(lambda: self.slider_margin.setValue(20))

        self.btn_margin_50 = QPushButton("50 px")
        self.btn_margin_50.setProperty("class", "presetCompactBtn")
        self.btn_margin_50.setFixedHeight(24)
        self.btn_margin_50.setToolTip("Apply 50 px white padding")
        self.btn_margin_50.clicked.connect(lambda: self.slider_margin.setValue(50))

        presets_row.addWidget(self.btn_margin_10, 1)
        presets_row.addWidget(self.btn_margin_default, 1)
        presets_row.addWidget(self.btn_margin_50, 1)
        sec.body_layout.addLayout(presets_row)

    def _build_light_section(self, host_layout: QVBoxLayout) -> None:
        sec = self._register_section(host_layout, "light", _STEP_LABELS["light"])

        self.preset_box = QWidget()
        preset_layout = QVBoxLayout(self.preset_box)
        preset_layout.setContentsMargins(0, 0, 0, 2)
        preset_layout.setSpacing(7)

        self.preset_combo = QComboBox()
        self.preset_combo.setObjectName("PresetCombo")
        self.preset_combo.setFixedHeight(25)
        self.preset_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.preset_combo.setMinimumContentsLength(10)
        self.preset_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.preset_combo.setToolTip("Choose a saved Paper / Ink preset")
        self.preset_combo.installEventFilter(self._no_wheel_filter)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        preset_layout.addWidget(self.preset_combo)

        p_btn_row = QHBoxLayout()
        p_btn_row.setContentsMargins(0, 0, 0, 0)
        p_btn_row.setSpacing(3)

        self.btn_save_preset = QPushButton("Update")
        self.btn_save_preset.setProperty("class", "presetCompactBtn")
        self.btn_save_preset.setFixedHeight(26)
        self.btn_save_preset.setToolTip("Update the selected preset with your current settings")
        self.btn_save_preset.clicked.connect(self.preset_save_current.emit)

        self.btn_save_as_preset = QPushButton("Save As...")
        self.btn_save_as_preset.setProperty("class", "presetCompactBtn")
        self.btn_save_as_preset.setFixedHeight(26)
        self.btn_save_as_preset.setToolTip("Save current Paper / Ink settings as a new preset")
        self.btn_save_as_preset.clicked.connect(self._prompt_save_as_preset)

        self.btn_reset_preset = QPushButton("Reset")
        self.btn_reset_preset.setProperty("class", "presetCompactBtn")
        self.btn_reset_preset.setFixedHeight(26)
        self.btn_reset_preset.setToolTip("Reset settings back to Default (Auto)")
        self.btn_reset_preset.clicked.connect(self.preset_reset.emit)

        self.btn_manage_presets = QPushButton("Manage...")
        self.btn_manage_presets.setObjectName("ManagePresetsBtn")
        self.btn_manage_presets.setFixedHeight(26)
        self.btn_manage_presets.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_manage_presets.setToolTip("Rename or delete saved presets")
        self.btn_manage_presets.clicked.connect(self.preset_manage_requested.emit)

        p_btn_row.addWidget(self.btn_save_preset)
        p_btn_row.addWidget(self.btn_save_as_preset, 1)
        p_btn_row.addWidget(self.btn_reset_preset)
        p_btn_row.addWidget(self.btn_manage_presets)
        preset_layout.addLayout(p_btn_row)

        sec.body_layout.addWidget(self.preset_box)
        sec.body_layout.addWidget(make_divider())

        self.slider_even_paper, self.spin_even_paper, self.btn_reset_even = self._make_slider_row(
            sec.body_layout,
            "Even Paper Tone:",
            100,
            "Smooth away shadows, yellowing edges, stains, and uneven lighting across the page",
            self._on_even_slider_changed,
            lambda: self._reset_single_slider("even"),
            special_zero_text="Off",
        )
        self.slider_lighten_paper, self.spin_lighten_paper, self.btn_reset_lighten = self._make_slider_row(
            sec.body_layout,
            "Lighten Paper:",
            28,
            "Brighten aged or off-white paper toward clean white for crisp printing",
            self._on_lighten_slider_changed,
            lambda: self._reset_single_slider("lighten"),
        )
        self.slider_darken_text, self.spin_darken_text, self.btn_reset_darken = self._make_slider_row(
            sec.body_layout,
            "Darken Text:",
            20,
            "Deepen faded ink and handwriting into rich black",
            self._on_darken_slider_changed,
            lambda: self._reset_single_slider("darken"),
        )
        self.slider_clarity, self.spin_clarity, self.btn_reset_sharpen = self._make_slider_row(
            sec.body_layout,
            "Sharpen Ink:",
            12,
            "Make faint or feathery pen strokes crisper without darkening clean paper",
            self._on_clarity_slider_changed,
            lambda: self._reset_single_slider("sharpen"),
        )

        # Optional Tone Curve drawer (hidden by default)
        curve_row = QHBoxLayout()
        curve_row.setContentsMargins(0, 4, 0, 0)
        self.btn_toggle_curve = QPushButton("Show Tone Curve ▸")
        self.btn_toggle_curve.setCheckable(True)
        self.btn_toggle_curve.setChecked(False)
        self.btn_toggle_curve.setProperty("class", "presetCompactBtn")
        self.btn_toggle_curve.setFixedHeight(26)
        self.btn_toggle_curve.setToolTip("Show or hide the interactive Tone Curve graph")
        self.btn_toggle_curve.toggled.connect(self._on_toggle_curve)
        curve_row.addWidget(self.btn_toggle_curve, 1)
        sec.body_layout.addLayout(curve_row)

        self.curve_frame = QFrame()
        self.curve_frame.setObjectName("CurveContainerFrame")
        cf_layout = QVBoxLayout(self.curve_frame)
        cf_layout.setContentsMargins(8, 8, 8, 8)
        cf_layout.setSpacing(6)

        self.curve_widget = CurveWidget()
        self.curve_widget.curve_changed.connect(self.curve_points_changed.emit)
        cf_layout.addWidget(self.curve_widget)

        c_foot = QHBoxLayout()
        c_foot.setContentsMargins(0, 0, 0, 0)
        c_foot.setSpacing(6)
        hint = QLabel("Click: add • Right-click: remove")
        hint.setObjectName("CurveHintLabel")
        c_foot.addWidget(hint, 1)

        reset_curve_btn = QPushButton("Reset Curve")
        reset_curve_btn.setProperty("class", "presetCompactBtn")
        reset_curve_btn.setFixedHeight(24)
        reset_curve_btn.clicked.connect(self.reset_curve_requested.emit)
        c_foot.addWidget(reset_curve_btn)
        cf_layout.addLayout(c_foot)

        self.curve_frame.setVisible(False)
        sec.body_layout.addWidget(self.curve_frame)

    def _build_touchup_section(self, host_layout: QVBoxLayout) -> None:
        sec = self._register_section(host_layout, "touchup", _STEP_LABELS["touchup"])

        tool_hdr = QHBoxLayout()
        tool_hdr.setContentsMargins(0, 0, 0, 0)
        tool_hdr.setSpacing(6)
        b_lbl = QLabel("Select cleanup tool:")
        b_lbl.setObjectName("MutedLabel")
        tool_hdr.addWidget(b_lbl)
        tool_hdr.addStretch()
        self.btn_undo_stroke = QPushButton("Undo")
        self.btn_undo_stroke.setProperty("class", "presetCompactBtn")
        self.btn_undo_stroke.setFixedHeight(22)
        self.btn_undo_stroke.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_undo_stroke.setToolTip("Undo last Touch-Up action (Ctrl+Z)")
        self.btn_undo_stroke.clicked.connect(self.undo_stroke_requested.emit)
        tool_hdr.addWidget(self.btn_undo_stroke)
        sec.body_layout.addLayout(tool_hdr)

        def _make_tool_item(
            text: str, svg_name: str, mode_key: str, tip: str
        ) -> Tuple[QWidget, QToolButton, ClickableToolCaption]:
            col = QWidget()
            col_layout = QVBoxLayout(col)
            col_layout.setContentsMargins(0, 2, 0, 2)
            col_layout.setSpacing(4)

            btn = QToolButton()
            btn.setText("")
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            btn.setAutoRaise(False)
            btn.setCheckable(True)
            btn.setProperty("class", "cleanupToolTile")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedSize(42, 36)
            svg_p = ASSETS_DIR / svg_name
            if svg_p.is_file():
                btn.setIcon(QIcon(str(svg_p)))
                btn.setIconSize(QSize(20, 20))
            btn.setToolTip(tip)

            cap = ClickableToolCaption(text)
            cap.setToolTip(tip)
            cap.clicked.connect(btn.click)

            btn.toggled.connect(lambda checked, label=cap: set_dynamic_property(label, "active", bool(checked)))
            btn.clicked.connect(lambda: self._select_brush_mode(mode_key))

            col_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)
            col_layout.addWidget(cap, 0, Qt.AlignmentFlag.AlignHCenter)
            return col, btn, cap

        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 2, 0, 2)
        mode_row.setSpacing(6)

        col_inpaint, self.btn_brush_inpaint, self.lbl_brush_inpaint = _make_tool_item(
            "Clean Paper",
            "tool_clean_paper.svg",
            "inpaint",
            "Brush away scanner lines, hole punches, and blotches using clean surrounding paper",
        )
        self.btn_brush_inpaint.setChecked(True)

        col_ink, self.btn_brush_ink, self.lbl_brush_ink = _make_tool_item(
            "Enhance Ink",
            "tool_enhance_ink.svg",
            "ink_boost",
            "Locally deepen faint handwriting without darkening clean white paper",
        )

        col_hl, self.btn_brush_highlight, self.lbl_brush_highlight = _make_tool_item(
            "Highlight",
            "tool_highlight.svg",
            "highlight",
            "Drag a translucent highlight line or box onto cleaned white paper",
        )

        mode_row.addWidget(col_inpaint, 1)
        mode_row.addWidget(col_ink, 1)
        mode_row.addWidget(col_hl, 1)
        sec.body_layout.addLayout(mode_row)

        # --- Brush controls (Clean Paper + Enhance Ink) ---
        self.brush_controls_box = QWidget()
        bc_layout = QVBoxLayout(self.brush_controls_box)
        bc_layout.setContentsMargins(0, 2, 0, 0)
        bc_layout.setSpacing(6)

        lo_b, hi_b = self._brush_px_bounds()
        init_b = self._clamped_brush_px("inpaint")
        self.slider_brush_size, self.spin_brush_size = self._make_labeled_slider(
            bc_layout,
            "Brush Size (Ctrl+Wheel):",
            lo_b,
            hi_b,
            init_b,
            " px",
            self._on_brush_radius_changed,
        )

        self.strength_box = QWidget()
        st_layout = QVBoxLayout(self.strength_box)
        st_layout.setContentsMargins(0, 2, 0, 0)
        st_layout.setSpacing(6)
        self.slider_ink_strength, self.spin_ink_strength = self._make_labeled_slider(
            st_layout,
            "Strength:",
            10,
            100,
            55,
            "%",
            self._on_ink_strength_changed,
        )
        self.strength_box.setVisible(False)
        bc_layout.addWidget(self.strength_box)
        sec.body_layout.addWidget(self.brush_controls_box)

        # --- Highlight controls (Line Size -> Shape radios w/ indented Fill -> Colour swatches) ---
        self.highlight_controls_box = QWidget()
        hl_layout = QVBoxLayout(self.highlight_controls_box)
        hl_layout.setContentsMargins(0, 2, 0, 0)
        hl_layout.setSpacing(8)

        self.hl_thickness_box = QWidget()
        th_layout = QVBoxLayout(self.hl_thickness_box)
        th_layout.setContentsMargins(0, 0, 0, 0)
        th_layout.setSpacing(6)

        lo_h, hi_h = self._hl_px_bounds()
        init_h = self._clamped_hl_px()
        self.slider_hl_thickness, self.spin_hl_thickness = self._make_labeled_slider(
            th_layout,
            "Line Size (Ctrl+Wheel):",
            lo_h,
            hi_h,
            init_h,
            " px",
            self._on_hl_thickness_changed,
        )
        hl_layout.addWidget(self.hl_thickness_box)

        shape_col = QVBoxLayout()
        shape_col.setContentsMargins(0, 2, 0, 2)
        shape_col.setSpacing(5)

        self.btn_hl_line = QRadioButton("Line")
        self.btn_hl_line.setChecked(True)
        self.btn_hl_line.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_hl_line.setToolTip("Click and drag a straight highlighter line")
        self.btn_hl_line.clicked.connect(lambda: self._select_hl_shape("line"))
        shape_col.addWidget(self.btn_hl_line)

        self.btn_hl_box = QRadioButton("Rectangle")
        self.btn_hl_box.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_hl_box.setToolTip("Click and drag a rectangular highlight")
        self.btn_hl_box.clicked.connect(lambda: self._select_hl_shape("box"))
        shape_col.addWidget(self.btn_hl_box)

        fill_row = QHBoxLayout()
        fill_row.setContentsMargins(22, 0, 0, 0)
        self.cb_hl_fill = QCheckBox("Fill")
        self.cb_hl_fill.setEnabled(False)
        self.cb_hl_fill.setToolTip("Fill the highlight rectangle with translucent colour")
        self.cb_hl_fill.toggled.connect(self._on_hl_fill_toggled)
        fill_row.addWidget(self.cb_hl_fill)
        fill_row.addStretch()
        shape_col.addLayout(fill_row)
        hl_layout.addLayout(shape_col)

        color_row = QHBoxLayout()
        color_row.setContentsMargins(0, 0, 0, 0)
        color_row.setSpacing(8)
        color_row.addWidget(QLabel("Colour:"))
        color_row.addStretch()

        self._hl_color_buttons: Dict[str, QPushButton] = {}
        swatch_defs = (
            ("yellow", "Yellow highlight"),
            ("orange", "Orange highlight (review / check)"),
            ("red", "Red highlight (error / correction)"),
        )
        for key, tip in swatch_defs:
            sw = QPushButton()
            sw.setCheckable(True)
            sw.setFixedSize(22, 22)
            sw.setCursor(Qt.CursorShape.PointingHandCursor)
            sw.setToolTip(tip)
            sw.setProperty("class", "hlColorSwatch")
            sw.setProperty("swatchColor", key)
            sw.clicked.connect(lambda _c=False, k=key: self._select_hl_color(k))
            self._hl_color_buttons[key] = sw
            color_row.addWidget(sw)
        self._hl_color_buttons["yellow"].setChecked(True)
        hl_layout.addLayout(color_row)

        self.highlight_controls_box.setVisible(False)
        sec.body_layout.addWidget(self.highlight_controls_box)

    # --- Accordion exclusivity & smooth animated scroll ---

    def _animate_scroll_to(self, target_val: int) -> None:
        sb = self.tools_scroll.verticalScrollBar()
        clamped = max(sb.minimum(), min(sb.maximum(), int(target_val)))
        if sb.value() == clamped:
            return
        if self._scroll_anim is not None:
            self._scroll_anim.stop()
        anim = QPropertyAnimation(sb, b"value", self)
        anim.setDuration(180)
        anim.setStartValue(sb.value())
        anim.setEndValue(clamped)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll_anim = anim
        anim.start()

    def _update_rail_group_styles(self) -> None:
        in_overview = self._doc_loaded and (self._active_panel == "")
        self.btn_before_after.setChecked(in_overview)
        self._preview_row.set_active(in_overview)
        in_layout = self._doc_loaded and (
            self._active_panel in ("rotate", "deskew", "crop", "margins")
        )
        in_cleanup = self._doc_loaded and (self._active_panel in ("light", "touchup"))
        for widget, flag in (
            (self._preview_hdr, in_overview),
            (self._preview_hdr_lbl, in_overview),
            (self._layout_hdr, in_layout),
            (self._layout_hdr_lbl, in_layout),
            (self._cleanup_hdr, in_cleanup),
            (self._cleanup_hdr_lbl, in_cleanup),
        ):
            set_dynamic_property(widget, "active", flag)

    def _on_section_header_clicked(self, panel_id: str) -> None:
        if self._active_panel == panel_id:
            self.collapse_all(emit=True)
        else:
            self.expand_section(panel_id, emit=True)

    def collapse_all(self, emit: bool = True) -> None:
        self._active_panel = ""
        for pid, card in self._cards_by_id.items():
            card.setVisible(pid == "")
        for sec in self.sections.values():
            sec.set_expanded(False)
        self._update_rail_group_styles()
        self.tools_scroll.verticalScrollBar().setValue(0)
        if emit:
            self.active_panel_changed.emit("")

    def expand_section(self, panel_id: str, emit: bool = True) -> None:
        if panel_id not in self.sections:
            return
        self._active_panel = panel_id
        for pid, card in self._cards_by_id.items():
            card.setVisible(pid == panel_id)
        for pid, sec in self.sections.items():
            sec.set_expanded(pid == panel_id)
        self._update_rail_group_styles()
        self.tools_scroll.verticalScrollBar().setValue(0)
        if emit:
            self.active_panel_changed.emit(panel_id)

    def active_panel(self) -> str:
        return self._active_panel

    # --- Synchronizing UI from ProjectState ---

    def set_preset_list(
        self,
        names: List[str],
        active_name: str,
        is_modified: bool,
        is_protected: bool = False,
        matches_default: bool = False,
    ) -> None:
        self._updating_ui = True
        self._active_preset_name = active_name
        self._active_preset_modified = bool(is_modified)
        self._active_preset_protected = bool(is_protected)
        self._matches_default_preset = bool(matches_default)

        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        active_idx = 0
        for idx, name in enumerate(names):
            display = f"{name} *" if (name == active_name and is_modified) else name
            self.preset_combo.addItem(display, userData=name)
            if name == active_name:
                active_idx = idx
        self.preset_combo.setCurrentIndex(active_idx)
        self.preset_combo.blockSignals(False)
        self._update_preset_button_states()
        self._refresh_light_header_state()
        self._updating_ui = False

    def _update_preset_button_states(self) -> None:
        if not self._doc_loaded:
            return
        can_update = self._active_preset_modified and not self._active_preset_protected
        self.btn_save_preset.setEnabled(can_update)
        if self._active_preset_protected:
            self.btn_save_preset.setToolTip(
                f"'{self._active_preset_name}' is automatic; click Save As... to save a named preset"
            )
        elif not self._active_preset_modified:
            self.btn_save_preset.setToolTip("No unsaved changes to the current preset")
        else:
            self.btn_save_preset.setToolTip(
                f"Update '{self._active_preset_name}' with current settings"
            )

        can_reset = not (
            self._active_preset_name == "Default (Auto)" and self._matches_default_preset
        )
        self.btn_reset_preset.setEnabled(can_reset)

    def _refresh_light_header_state(self) -> None:
        if not self._doc_loaded:
            self.sections["light"].set_header_state("")
            return
        can_reset = not (
            self._active_preset_name == "Default (Auto)" and self._matches_default_preset
        )
        if self._active_preset_modified:
            badge = "Edited*"
            rail_badge = "✓*" if not self._matches_default_preset else "*"
        else:
            raw_name = (
                "Default"
                if self._active_preset_name == "Default (Auto)"
                else self._active_preset_name
            )
            fm = QFontMetrics(self.sections["light"].status_lbl.font())
            badge = fm.elidedText(raw_name, Qt.TextElideMode.ElideRight, 118)
            rail_badge = (
                "✓"
                if (not self._matches_default_preset or self._active_preset_name != "Default (Auto)")
                else ""
            )
        preset_tip = f"Preset: {self._active_preset_name}" + (
            " (modified)" if self._active_preset_modified else ""
        )
        self.sections["light"].set_header_state(
            badge,
            can_reset=can_reset,
            reset_tooltip="Reset Paper / Ink to Default (Auto)",
            status_tooltip=preset_tip,
            rail_badge=rail_badge,
        )

    def sync_from_state(self, state: ProjectState, can_undo_touchup: bool = False) -> None:
        """Refresh all controls and section header status badges/reset icons from ProjectState."""
        self._updating_ui = True

        page: PageState = state.page

        # Rotate & Deskew status badges
        rotate_edited = page.has_custom_rotate()
        rotate_badge = "✓" if rotate_edited else ""

        deskew_edited = page.has_custom_perspective()
        deskew_badge = "✓" if deskew_edited else ""

        crop_key = str(page.crop_aspect or "free").lower()
        self._crop_aspect_landscape = bool(page.crop_aspect_landscape)
        self.combo_crop_aspect.blockSignals(True)
        for idx, (key, p_lbl, l_lbl, _ratio) in enumerate(CROP_ASPECT_RATIOS):
            self.combo_crop_aspect.setItemText(idx, l_lbl if self._crop_aspect_landscape else p_lbl)
            if key == crop_key:
                self.combo_crop_aspect.setCurrentIndex(idx)
        self.combo_crop_aspect.blockSignals(False)
        self.btn_flip_crop_aspect.setEnabled(
            self._doc_loaded and crop_key not in ("free", "square")
        )
        self.btn_flip_crop_aspect.setToolTip(
            "Orientation: Landscape — click to switch to Portrait"
            if self._crop_aspect_landscape
            else "Orientation: Portrait — click to switch to Landscape"
        )
        crop_badge = "✓" if page.has_custom_crop() else ""

        # Padding controls & status badge (0 px = untouched/blank, non-zero = ✓)
        self._set_slider_and_spin(self.slider_margin, self.spin_margin, page.margin_px)
        self.btn_margin_10.setEnabled(self._doc_loaded and page.margin_px != 10)
        self.btn_margin_default.setEnabled(self._doc_loaded and page.margin_px != 20)
        self.btn_margin_50.setEnabled(self._doc_loaded and page.margin_px != 50)
        margin_custom = page.margin_px != 0
        margin_badge = "✓" if margin_custom else ""

        # Paper / Ink sliders + Tone Curve (2-way sync without interrupting curve drag)
        even_pct = (
            int(round(state.shared_tonal.flatten_strength * 100))
            if state.shared_tonal.flatten_illumination
            else 0
        )
        self._set_slider_and_spin(self.slider_even_paper, self.spin_even_paper, even_pct)
        self.btn_reset_even.setEnabled(self._doc_loaded and even_pct != 100)

        pts = state.shared_tonal.curve_points
        bp_x = pts[0][0] if len(pts) >= 2 else 0.10
        wp_x = pts[-1][0] if len(pts) >= 2 else 0.86
        darken_pct = int(round(clamp(bp_x * 2.0, 0.0, 1.0) * 100))
        lighten_pct = int(round(clamp((1.0 - wp_x) * 2.0, 0.0, 1.0) * 100))

        self._set_slider_and_spin(self.slider_lighten_paper, self.spin_lighten_paper, lighten_pct)
        self.btn_reset_lighten.setEnabled(self._doc_loaded and lighten_pct != 28)

        self._set_slider_and_spin(self.slider_darken_text, self.spin_darken_text, darken_pct)
        self.btn_reset_darken.setEnabled(self._doc_loaded and darken_pct != 20)

        sharpen_pct = int(state.shared_tonal.clarity)
        self._set_slider_and_spin(self.slider_clarity, self.spin_clarity, sharpen_pct)
        self.btn_reset_sharpen.setEnabled(self._doc_loaded and sharpen_pct != 12)

        if self.curve_widget._drag_index is None:
            self.curve_widget.set_points(pts, emit=False)

        # Touch-Up marks
        total_strokes = (
            len(page.inpaint_strokes) + len(page.ink_boost_strokes) + len(page.highlight_strokes)
        )
        touchup_badge = "✓" if total_strokes > 0 else ""
        self.btn_undo_stroke.setEnabled(
            self._doc_loaded and (total_strokes > 0 or can_undo_touchup)
        )

        # Keep Before / After Overview Card summaries synced cleanly
        if hasattr(self, "_overview_labels"):
            q_rot = int(page.rotate_quadrants) % 4
            has_fine_rot = abs(page.deskew_angle) > 1e-2
            if q_rot and has_fine_rot:
                fine_str = (
                    f"{page.deskew_angle:+.1f}°"
                    if abs(page.deskew_angle) >= 0.05
                    else f"{page.deskew_angle:+.2f}°"
                )
                rot_txt = f"{q_rot * 90}°, {fine_str}"
            elif has_fine_rot:
                rot_txt = (
                    f"{page.deskew_angle:+.1f}°"
                    if abs(page.deskew_angle) >= 0.05
                    else f"{page.deskew_angle:+.2f}°"
                )
            elif q_rot:
                rot_txt = f"{q_rot * 90}°"
            else:
                rot_txt = "Unchanged"
            self._overview_labels["rotate"].setText(rot_txt)
            self._overview_labels["deskew"].setText(
                "Straightened" if deskew_edited else "Unchanged"
            )
            self._overview_labels["crop"].setText(
                "Custom Crop" if page.has_custom_crop() else "Full Scan"
            )
            self._overview_labels["margins"].setText(
                f"{page.margin_px} px" if margin_custom else "0 px"
            )
            light_txt = (
                f"{self._active_preset_name} *"
                if self._active_preset_modified
                else (self._active_preset_name or "Default (Auto)")
            )
            self._overview_labels["light"].setText(
                QFontMetrics(self._overview_labels["light"].font()).elidedText(
                    light_txt, Qt.TextElideMode.ElideRight, 130
                )
            )
            self._overview_labels["touchup"].setText(
                f"{total_strokes} mark{'s' if total_strokes != 1 else ''}"
                if total_strokes > 0
                else "None"
            )

        # Show section badges & reset icons only when a document is loaded
        if self._doc_loaded and state.source_file:
            self.sections["rotate"].set_header_state(
                rotate_badge,
                can_reset=rotate_edited,
                reset_tooltip="Reset 90° and fine rotation to 0°",
                status_tooltip="Edited" if rotate_edited else "",
            )
            self.sections["deskew"].set_header_state(
                deskew_badge,
                can_reset=deskew_edited,
                reset_tooltip="Reset 4 reference corners",
                status_tooltip="Edited" if deskew_edited else "",
            )
            self.sections["crop"].set_header_state(
                crop_badge,
                can_reset=page.has_custom_crop(),
                reset_tooltip="Reset Crop to full document",
                status_tooltip="Edited" if page.has_custom_crop() else "",
            )
            self.sections["margins"].set_header_state(
                margin_badge,
                can_reset=margin_custom,
                reset_tooltip="Reset White Padding to 0 px",
                status_tooltip="Edited" if margin_custom else "",
            )
            self._refresh_light_header_state()
            self.sections["touchup"].set_header_state(
                touchup_badge,
                can_reset=total_strokes > 0,
                reset_tooltip="Clear Touch-Up strokes",
                status_tooltip="Edited" if total_strokes > 0 else "",
            )
        else:
            for sec in self.sections.values():
                sec.set_header_state("")

        self._updating_ui = False

    def set_histogram(self, hist: Optional[np.ndarray]) -> None:
        self.curve_widget.set_histogram(hist)

    def set_ink_usage(self, pct: Optional[int]) -> None:
        if pct is None or not self._doc_loaded:
            self._last_ink_usage_pct = None
            set_dynamic_property(self.lbl_ink_pct, "increased", False)
            self.lbl_ink_title.setText("Est. Ink:")
            self.lbl_ink_pct.setText("--")
            self.lbl_ink_pct.setVisible(True)
            return

        usage = max(0, int(pct))
        self._last_ink_usage_pct = usage
        if usage < 100:
            increased = False
            self.lbl_ink_title.setText("Est. Ink Saved:")
            self.lbl_ink_pct.setText(f"{100 - usage}%")
            self.lbl_ink_pct.setVisible(True)
        elif usage > 100:
            increased = True
            self.lbl_ink_title.setText("Est. Extra Ink:")
            self.lbl_ink_pct.setText(f"{usage - 100}%")
            self.lbl_ink_pct.setVisible(True)
        else:
            increased = False
            self.lbl_ink_title.setText("No Ink Change")
            self.lbl_ink_pct.setText("")
            self.lbl_ink_pct.setVisible(False)

        set_dynamic_property(self.lbl_ink_pct, "increased", increased)

    def set_document_loaded(self, loaded: bool) -> None:
        self._doc_loaded = bool(loaded)
        self.header_bar.setEnabled(self._doc_loaded)
        self.workflow_rail.setEnabled(self._doc_loaded)
        self.preset_box.setEnabled(self._doc_loaded)
        self.tools_scroll.setEnabled(self._doc_loaded)
        self.output_footer.setEnabled(self._doc_loaded)
        self.print_btn.setEnabled(self._doc_loaded)
        self.export_btn.setEnabled(self._doc_loaded)
        if not self._doc_loaded:
            self.set_ink_usage(None)
            for sec in self.sections.values():
                sec.set_header_state("")
            self.collapse_all(emit=False)
        else:
            self._update_rail_group_styles()
            self._update_preset_button_states()

    # --- Internal control slots ---

    def _on_preset_combo_changed(self, index: int) -> None:
        if self._updating_ui or index < 0:
            return
        raw_name = self.preset_combo.itemData(index)
        if raw_name:
            self.preset_selected.emit(str(raw_name))

    def _prompt_save_as_preset(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Save As New Preset",
            "Preset name (e.g., Sepia Parish Register):",
        )
        if ok and name.strip():
            self.preset_save_as.emit(name.strip())

    def _on_grid_checkbox_toggled(self, visible: bool) -> None:
        vis = bool(visible)
        for cb in (self.cb_rotate_grid, self.cb_deskew_grid):
            cb.blockSignals(True)
            cb.setChecked(vis)
            cb.blockSignals(False)
        self.deskew_grid_toggled.emit(vis)

    def _on_crop_aspect_combo_changed(self, idx: int) -> None:
        if self._updating_ui or idx < 0:
            return
        key = str(self.combo_crop_aspect.itemData(idx) or "free")
        if key in ("free", "original", "square"):
            self._crop_aspect_landscape = False
        self.crop_aspect_changed.emit(key, bool(self._crop_aspect_landscape))

    def _on_flip_crop_aspect(self) -> None:
        idx = self.combo_crop_aspect.currentIndex()
        key = str(self.combo_crop_aspect.itemData(idx) or "free")
        if key in ("free", "square"):
            return
        self._crop_aspect_landscape = not self._crop_aspect_landscape
        self.crop_aspect_changed.emit(key, bool(self._crop_aspect_landscape))

    def _on_margin_slider_changed(self, px: int) -> None:
        self.spin_margin.blockSignals(True)
        self.spin_margin.setValue(int(px))
        self.spin_margin.blockSignals(False)
        if not self._updating_ui:
            self.margin_px_changed.emit(px)

    def _on_even_slider_changed(self, pct: int) -> None:
        if not self._updating_ui:
            self.even_paper_changed.emit(pct)

    def _on_lighten_slider_changed(self, pct: int) -> None:
        if not self._updating_ui:
            self.lighten_paper_changed.emit(pct)

    def _on_darken_slider_changed(self, pct: int) -> None:
        if not self._updating_ui:
            self.darken_text_changed.emit(pct)

    def _on_clarity_slider_changed(self, val: int) -> None:
        if not self._updating_ui:
            self.sharpen_ink_changed.emit(val)

    def _reset_single_slider(self, which: str) -> None:
        if which == "even":
            self.slider_even_paper.setValue(100)
        elif which == "lighten":
            self.slider_lighten_paper.setValue(28)
        elif which == "darken":
            self.slider_darken_text.setValue(20)
        elif which == "sharpen":
            self.slider_clarity.setValue(12)

    def _on_toggle_curve(self, checked: bool) -> None:
        self.curve_frame.setVisible(checked)
        self.btn_toggle_curve.setText("Hide Tone Curve ▾" if checked else "Show Tone Curve ▸")
        if checked:
            QTimer.singleShot(10, self._scroll_curve_into_view)

    def _scroll_curve_into_view(self) -> None:
        vp_h = self.tools_scroll.viewport().height()
        curve_bottom = self.curve_frame.mapTo(
            self.tools_scroll.widget(), self.curve_frame.rect().bottomLeft()
        ).y()
        sb = self.tools_scroll.verticalScrollBar()
        needed = curve_bottom + 12 - vp_h
        if needed > sb.value():
            self._animate_scroll_to(needed)

    def _select_brush_mode(self, mode: str) -> None:
        self._editing_selected_mark = False
        self._brush_mode = mode
        self.btn_brush_inpaint.setChecked(mode == "inpaint")
        self.btn_brush_ink.setChecked(mode == "ink_boost")
        self.btn_brush_highlight.setChecked(mode == "highlight")

        is_highlight = mode == "highlight"
        self.brush_controls_box.setVisible(not is_highlight)
        self.strength_box.setVisible(mode == "ink_boost")
        self.highlight_controls_box.setVisible(is_highlight)
        self.btn_hl_line.setEnabled(True)
        self.btn_hl_box.setEnabled(True)

        self._restore_default_touchup_controls()
        self._emit_brush_settings()
        if self._active_panel == "touchup":
            QTimer.singleShot(20, lambda: self.tools_scroll.verticalScrollBar().setValue(0))

    def _brush_px_bounds(self) -> Tuple[int, int]:
        lo = max(3, int(round(0.002 * self._leaf_longest_px)))
        return lo, 200

    def _hl_px_bounds(self) -> Tuple[int, int]:
        lo = max(3, int(round(0.002 * self._leaf_longest_px)))
        hi = min(200, max(lo + 20, int(round(0.050 * self._leaf_longest_px))))
        return lo, hi

    def _clamped_brush_px(self, mode: str) -> int:
        lo, hi = self._brush_px_bounds()
        return int(clamp(self._brush_radii_px.get(mode, 75), lo, hi))

    def _clamped_hl_px(self) -> int:
        lo, hi = self._hl_px_bounds()
        return int(clamp(self._hl_thickness_px, lo, hi))

    def step_brush_size(self, steps: int) -> None:
        """Adjust Touch-Up brush size (or highlight line size) from Ctrl+Wheel."""
        if not self._doc_loaded or steps == 0:
            return
        if self._brush_mode == "highlight":
            if not self.hl_thickness_box.isEnabled():
                return
            slider = self.slider_hl_thickness
        else:
            slider = self.slider_brush_size
        cur = slider.value()
        delta = max(2, int(round(cur * 0.12))) * (1 if steps > 0 else -1)
        slider.setValue(int(clamp(cur + delta, slider.minimum(), slider.maximum())))

    def _norm_to_px(self, norm: float, bounds: Tuple[int, int]) -> int:
        lo, hi = bounds
        return int(clamp(round(float(norm) * self._leaf_longest_px), lo, hi))

    def _px_to_norm(self, px_val: int) -> float:
        return round(clamp(float(px_val) / max(1, self._leaf_longest_px), 0.0005, 0.25), 5)

    def set_leaf_longest_px(self, longest_px: int) -> None:
        """Scale Touch-Up brush & line-thickness slider bounds cleanly to the loaded scan's pixels."""
        self._leaf_longest_px = max(200, int(longest_px))
        self._updating_ui = True
        b_bounds = self._brush_px_bounds()
        h_bounds = self._hl_px_bounds()
        self.slider_brush_size.setRange(*b_bounds)
        self.spin_brush_size.setRange(*b_bounds)
        self.slider_hl_thickness.setRange(*h_bounds)
        self.spin_hl_thickness.setRange(*h_bounds)
        self._updating_ui = False
        if not self._editing_selected_mark:
            self._restore_default_touchup_controls()
            self._emit_brush_settings()

    def _restore_default_touchup_controls(self) -> None:
        self._updating_ui = True
        if self._brush_mode in self._brush_radii_px:
            b_px = self._clamped_brush_px(self._brush_mode)
            self._set_slider_and_spin(self.slider_brush_size, self.spin_brush_size, b_px)
        self._set_slider_and_spin(self.slider_ink_strength, self.spin_ink_strength, self._brush_strength)
        self.btn_hl_line.setEnabled(True)
        self.btn_hl_box.setEnabled(True)
        self.btn_hl_line.setChecked(self._hl_shape == "line")
        self.btn_hl_box.setChecked(self._hl_shape == "box")
        self.cb_hl_fill.setEnabled(self._hl_shape == "box")
        self.cb_hl_fill.setChecked(self._hl_fill)
        for k, sw in self._hl_color_buttons.items():
            sw.setChecked(k == self._hl_color)
        h_px = self._clamped_hl_px()
        self._set_slider_and_spin(self.slider_hl_thickness, self.spin_hl_thickness, h_px)
        self.hl_thickness_box.setEnabled(self._hl_shape == "line" or not self._hl_fill)
        self._updating_ui = False

    def load_selected_touchup_mark(
        self, mode: str, stroke: Optional[Dict[str, object]]
    ) -> None:
        """Temporarily show & edit a selected mark's sliders, or restore defaults when deselected."""
        if stroke is None:
            if not self._editing_selected_mark:
                return
            self._editing_selected_mark = False
            self._restore_default_touchup_controls()
            self._emit_brush_settings()
            return

        self._editing_selected_mark = True
        self._updating_ui = True
        if mode in ("inpaint", "ink_boost"):
            b_px = self._norm_to_px(float(stroke.get("radius", 0.018)), self._brush_px_bounds())
            self._set_slider_and_spin(self.slider_brush_size, self.spin_brush_size, b_px)
            if mode == "ink_boost":
                st_val = int(round(clamp(float(stroke.get("strength", 0.55)), 0.10, 1.0) * 100))
                self._set_slider_and_spin(self.slider_ink_strength, self.spin_ink_strength, st_val)
        elif mode == "highlight":
            shape = str(stroke.get("shape", "line")).lower()
            fill = bool(stroke.get("fill", False))
            color = str(stroke.get("color", "yellow")).lower()
            h_px = self._norm_to_px(float(stroke.get("radius", 0.016)), self._hl_px_bounds())
            self.btn_hl_line.setChecked(shape == "line")
            self.btn_hl_box.setChecked(shape == "box")
            # Keep existing highlight shape fixed while allowing Fill/Colour/Thickness edits
            self.btn_hl_line.setEnabled(False)
            self.btn_hl_box.setEnabled(False)
            self.cb_hl_fill.setEnabled(shape == "box")
            self.cb_hl_fill.setChecked(fill)
            for k, sw in self._hl_color_buttons.items():
                sw.setChecked(k == color)
            self._set_slider_and_spin(self.slider_hl_thickness, self.spin_hl_thickness, h_px)
            self.hl_thickness_box.setEnabled(shape == "line" or not fill)
        self._updating_ui = False

    def _on_brush_radius_changed(self, raw_px: int) -> None:
        if self._updating_ui:
            return
        if self._editing_selected_mark:
            self.selected_touchup_params_changed.emit({"radius": self._px_to_norm(raw_px)})
            return
        if self._brush_mode in self._brush_radii_px:
            self._brush_radii_px[self._brush_mode] = int(raw_px)
        self._emit_brush_settings()

    def _on_ink_strength_changed(self, raw_val: int) -> None:
        if self._updating_ui:
            return
        if self._editing_selected_mark:
            self.selected_touchup_params_changed.emit({"strength": round(raw_val / 100.0, 3)})
            return
        self._brush_strength = int(raw_val)
        self._emit_brush_settings()

    def _select_hl_shape(self, shape: str) -> None:
        if self._editing_selected_mark:
            return
        self._hl_shape = shape
        self.btn_hl_line.setChecked(shape == "line")
        self.btn_hl_box.setChecked(shape == "box")
        self.cb_hl_fill.setEnabled(shape == "box")
        self.hl_thickness_box.setEnabled(shape == "line" or not self._hl_fill)
        self._emit_brush_settings()

    def _on_hl_fill_toggled(self, checked: bool) -> None:
        if self._updating_ui:
            return
        if self._editing_selected_mark:
            shape = "box" if self.btn_hl_box.isChecked() else "line"
            self.hl_thickness_box.setEnabled(shape == "line" or not checked)
            self.selected_touchup_params_changed.emit({"fill": bool(checked)})
            return
        self._hl_fill = bool(checked)
        self.hl_thickness_box.setEnabled(self._hl_shape == "line" or not self._hl_fill)
        self._emit_brush_settings()

    def _select_hl_color(self, color_key: str) -> None:
        if self._updating_ui:
            return
        for k, sw in self._hl_color_buttons.items():
            sw.setChecked(k == color_key)
        if self._editing_selected_mark:
            self.selected_touchup_params_changed.emit({"color": color_key})
            return
        self._hl_color = color_key
        self._emit_brush_settings()

    def _on_hl_thickness_changed(self, raw_px: int) -> None:
        if self._updating_ui:
            return
        if self._editing_selected_mark:
            self.selected_touchup_params_changed.emit({"radius": self._px_to_norm(raw_px)})
            return
        self._hl_thickness_px = int(raw_px)
        self._emit_brush_settings()

    def _emit_brush_settings(self) -> None:
        b_px = self.slider_brush_size.value()
        h_px = self.slider_hl_thickness.value()
        if self._editing_selected_mark:
            radius = self._px_to_norm(b_px)
            hl_thickness = self._px_to_norm(h_px)
        else:
            b_mode_px = (
                self._clamped_brush_px(self._brush_mode)
                if self._brush_mode in self._brush_radii_px
                else b_px
            )
            radius = self._px_to_norm(b_mode_px)
            hl_thickness = self._px_to_norm(self._clamped_hl_px())
        strength = self.slider_ink_strength.value() / 100.0
        self.brush_settings_changed.emit(
            self._brush_mode,
            radius,
            strength,
            self._hl_shape,
            self._hl_fill,
            self._hl_color,
            hl_thickness,
        )
