"""Kempis Ink
Archival Document Restoration
Pure Optical Math, Zero AI.
(PySide6 + OpenCV)
Cross-platform Windows 11 & macOS desktop application.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QDir, QEvent, QObject, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QFontDatabase, QFontMetrics, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pipeline import (
    EXPORT_PRESETS,
    PipelineEngine,
)
from state import (
    APP_NAME,
    DEFAULT_CURVE_POINTS,
    TOOL_STEP_DEFS,
    PresetManager,
    ProjectState,
    clamp,
    fit_crop_box_to_aspect,
    resolve_crop_aspect_ratio,
    resource_path,
)
from widgets.canvas_view import CanvasView
from widgets.common import (
    BRAND_WORDMARK_HTML,
    HEX_TEXT_PRIMARY,
    HEX_TEXT_SECONDARY,
    DarkroomSplitter,
    make_divider,
)
from widgets.explorer_panel import ExplorerPanel
from widgets.export_dialog import KempisInkExportDialog
from widgets.inspector_panel import InspectorPanel
from widgets.manage_presets_dialog import ManagePresetsDialog
from widgets.print_dialog import KempisInkPrintDialog


APP_TAGLINE = "Authentic Archival Document Restoration — No AI"
APP_VERSION = "1.0.0"

ICON_PATH = resource_path("assets/kempis_icon.svg")
THEME_PATH = resource_path("theme.qss")
FONT_SPECTRAL_PATH = resource_path("assets/fonts/Spectral-Bold.ttf")


class ExportWorker(QThread):
    """Runs full-resolution or sharing-scaled export off the UI thread."""

    finished_export = Signal(list)
    failed_export = Signal(str)

    def __init__(
        self,
        engine: PipelineEngine,
        state: ProjectState,
        output_dir: Path,
        base_stem: str,
        preset_key: str = "archival",
        include_highlights: Optional[bool] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._state = copy.deepcopy(state)
        self._output_dir = output_dir
        self._base_stem = base_stem
        self._preset_key = preset_key
        self._include_highlights = include_highlights

    def run(self) -> None:
        try:
            paths = self._engine.export_document(
                self._state,
                self._output_dir,
                base_stem=self._base_stem,
                preset_key=self._preset_key,
                include_highlights=self._include_highlights,
            )
            self.finished_export.emit([str(p) for p in paths])
        except Exception as exc:  # noqa: BLE001
            self.failed_export.emit(str(exc))


class RenderPrintPagesWorker(QThread):
    """Renders full-resolution document (with & without highlights when present) for Print & Preview."""

    finished_render = Signal(object, object)
    failed_render = Signal(str)

    def __init__(
        self,
        engine: PipelineEngine,
        state: ProjectState,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._state = copy.deepcopy(state)

    def run(self) -> None:
        try:
            pages_with_hl, pages_no_hl = self._engine.render_full_resolution_print_pair(
                self._state
            )
            self.finished_render.emit(pages_with_hl, pages_no_hl)
        except Exception as exc:  # noqa: BLE001
            self.failed_render.emit(str(exc))


class AboutKempisInkDialog(QDialog):
    """Branded About dialog displaying the stained-glass SVG icon, Spectral wordmark, and tagline."""

    def __init__(self, app_icon: QIcon, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setFixedSize(460, 355)
        self.setWindowIcon(app_icon)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        card = QFrame()
        card.setObjectName("AboutCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setProperty("class", "transparentLabel")
        icon_lbl.setPixmap(app_icon.pixmap(QSize(64, 64)))
        layout.addWidget(icon_lbl)

        wordmark = QLabel(BRAND_WORDMARK_HTML)
        wordmark.setTextFormat(Qt.TextFormat.RichText)
        wordmark.setObjectName("AboutWordmark")
        wordmark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(wordmark)

        tagline = QLabel(APP_TAGLINE)
        tagline.setObjectName("TaglineLabel")
        tagline.setProperty("class", "transparentLabel")
        tagline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tagline.setWordWrap(True)
        layout.addWidget(tagline)

        ver_row = QHBoxLayout()
        ver_row.addStretch()
        ver_badge = QLabel(f"Version {APP_VERSION}")
        ver_badge.setObjectName("AboutVersionBadge")
        ver_row.addWidget(ver_badge)
        ver_row.addStretch()
        layout.addLayout(ver_row)

        info = QLabel(
            "100% local optical image processing with zero generative AI and zero cloud uploads. "
            "Built for 300 PPI print-ready restoration with illumination flattening, "
            "256-entry LUT tone curves, homography perspective correction, and Telea inpainting."
        )
        info.setObjectName("MutedLabel")
        info.setProperty("class", "transparentLabel")
        info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info.setWordWrap(True)
        layout.addWidget(info)

        layout.addStretch()
        outer.addWidget(card, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("AboutCloseBtn")
        close_btn.setFixedWidth(104)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        btn_row.addStretch()
        outer.addLayout(btn_row)


class QuickStartDialog(QDialog):
    """Spacious step-by-step Quick Start guide (F1)."""

    def __init__(self, app_icon: QIcon, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Quick Start")
        self.setWindowIcon(app_icon)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        card = QFrame()
        card.setObjectName("AboutCard")
        card.setFixedWidth(518)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(10)

        hdr = QLabel("QUICK START GUIDE")
        hdr.setObjectName("PanelTitle")
        layout.addWidget(hdr)

        lead = QLabel(
            "Restore archival documents left to right across the 6 workflow steps, "
            "or press Esc anytime to inspect Before / After."
        )
        lead.setObjectName("QuickStartLead")
        lead.setWordWrap(True)
        layout.addWidget(lead)

        def _make_rich_lbl(title_txt: str, desc_txt: str) -> QLabel:
            lbl = QLabel(
                f'<span style="color:{HEX_TEXT_PRIMARY}; font-weight:600;">{title_txt}:</span> '
                f'<span style="color:{HEX_TEXT_SECONDARY};">{desc_txt}</span>'
            )
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setWordWrap(True)
            lbl.setProperty("class", "transparentLabel")
            return lbl

        start_lbl = _make_rich_lbl(
            "Choose a File & Begin Restoration",
            "Browse folders in File Explorer, select a file, and click Begin Restoration (or double-click / drag onto the canvas).",
        )
        layout.addWidget(start_lbl)
        layout.addWidget(make_divider())

        steps_data = (
            (
                "1",
                "Rotate",
                "Use the canvas rotate bar for 90° turns or fine leveling against the static grid.",
            ),
            (
                "2",
                "Deskew",
                "Drag the 4 blue corner handles onto skewed page borders or text margins.",
            ),
            (
                "3",
                "Crop",
                "Drag the 8 crop handles to trim margins, or split spreads with Left Page / Right Page.",
            ),
            (
                "4",
                "Padding",
                "Add clean white border padding (0–200 px) around the trimmed document.",
            ),
            (
                "5",
                "Paper / Ink",
                "Whiten aged paper, darken faded ink, sharpen strokes, or save reusable presets.",
            ),
            (
                "6",
                "Touch-Up",
                "Remove specks, enhance faint handwriting, or add translucent highlights.",
            ),
        )
        for badge_txt, title_txt, desc_txt in steps_data:
            row = QHBoxLayout()
            row.setContentsMargins(0, 1, 0, 1)
            row.setSpacing(10)

            num_lbl = QLabel(badge_txt)
            num_lbl.setObjectName("QuickStartStepNum")
            num_lbl.setFixedSize(20, 20)
            num_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(num_lbl, 0, Qt.AlignmentFlag.AlignTop)

            row.addWidget(_make_rich_lbl(title_txt, desc_txt), 1)
            layout.addLayout(row)

        layout.addWidget(make_divider())

        out_lbl = _make_rich_lbl(
            "Print and/or Export Restored Document",
            "Click PRINT for scaled page layout and duplex gutters, or EXPORT to save archival files (PNG, JPEG, or PDF).",
        )
        layout.addWidget(out_lbl)

        outer.addWidget(card, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setObjectName("AboutCloseBtn")
        close_btn.setFixedWidth(104)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        btn_row.addWidget(close_btn)
        btn_row.addStretch()
        outer.addLayout(btn_row)
        outer.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)


class KempisInkMainWindow(QMainWindow):
    """3-pane Neutral Darkroom + Cathedral Cobalt main window for Kempis Ink."""

    def __init__(self, app_icon: QIcon) -> None:
        super().__init__()
        self._app_icon = app_icon
        self.setWindowIcon(app_icon)
        self.setWindowTitle(APP_NAME)
        self.resize(1320, 800)
        self.setMinimumSize(1080, 640)

        # Core state, preset manager & OpenCV cached pipeline (new files always open on Default (Auto))
        self.presets = PresetManager()
        self.state = ProjectState(
            preset_name=PresetManager.DEFAULT_PRESET_NAME,
            shared_tonal=self.presets.get_default_preset(),
        )
        self.engine = PipelineEngine()
        self._active_panel: str = ""
        self._hold_preview: bool = False
        self._show_deskew_grid: bool = True
        self._touchup_undo_stack: List[Tuple[Any, ...]] = []
        self._selected_touchup: Optional[Tuple[str, int]] = None
        self._selected_edit_undo_pushed: bool = False
        self._session_states: dict[str, dict] = {}
        self._dirty_geometry: bool = False
        self._skip_switch_confirm: bool = False
        self._expanded_explorer_width: int = 242
        self._settings = QSettings(APP_NAME, APP_NAME)
        self._recent_files_cache: Optional[List[str]] = None
        self._export_worker: Optional[ExportWorker] = None
        self._print_worker: Optional[RenderPrintPagesWorker] = None
        self._pending_fit: bool = False
        self._last_rendered_shape: Optional[Tuple[int, int]] = None

        # Coalesce rapid slider updates at ~60fps without stalling the UI thread
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(12)
        self._render_timer.timeout.connect(self._render_preview_now)

        self._build_menu_bar()
        self._build_layout()
        self._wire_signals()
        self._refresh_preset_ui()
        self._sync_inspector()
        self.inspector.set_document_loaded(False)
        self.canvas.set_document_loaded(False)
        self.explorer.set_document_loaded(False)
        self._sync_menu_states()

        # _sync_inspector doesn't emit initial brush settings automatically; ensure canvas matches UI
        self.inspector._emit_brush_settings()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    # --- UI construction ---

    def _build_menu_bar(self) -> None:
        menubar = self.menuBar()

        # --- File Menu ---
        file_menu = menubar.addMenu("&File")
        act_open_img = QAction("Open Document...", self)
        act_open_img.setShortcut(QKeySequence.StandardKey.Open)
        act_open_img.triggered.connect(self._open_image_dialog)
        file_menu.addAction(act_open_img)

        act_open_dir = QAction("Open Folder...", self)
        act_open_dir.setShortcut(QKeySequence("Ctrl+Shift+O"))
        act_open_dir.triggered.connect(lambda: self.explorer.choose_folder())
        file_menu.addAction(act_open_dir)

        self._recent_menu = file_menu.addMenu("Open Recent")
        self._recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        self._rebuild_recent_menu()

        self._act_reload_scan = QAction("Reload Original Document", self)
        self._act_reload_scan.triggered.connect(self._reload_original_scan)
        file_menu.addAction(self._act_reload_scan)

        self._act_close_doc = QAction("Close Document", self)
        self._act_close_doc.setShortcut(QKeySequence("Ctrl+W"))
        self._act_close_doc.triggered.connect(self.close_document)
        file_menu.addAction(self._act_close_doc)
        file_menu.addSeparator()

        self._act_save_proj = QAction("Save Document Progress...", self)
        self._act_save_proj.setShortcut(QKeySequence.StandardKey.Save)
        self._act_save_proj.triggered.connect(self._save_project_dialog)
        file_menu.addAction(self._act_save_proj)

        act_load_proj = QAction("Load Document Progress...", self)
        act_load_proj.triggered.connect(self._load_project_dialog)
        file_menu.addAction(act_load_proj)
        file_menu.addSeparator()

        self._act_print = QAction("Print Restored Document...", self)
        self._act_print.setShortcut(QKeySequence.StandardKey.Print)
        self._act_print.triggered.connect(self._on_print_requested)
        file_menu.addAction(self._act_print)

        self._act_export = QAction("Export Restored Document...", self)
        self._act_export.setShortcut(QKeySequence("Ctrl+E"))
        self._act_export.triggered.connect(self._on_export_requested)
        file_menu.addAction(self._act_export)
        file_menu.addSeparator()

        act_quit = QAction("Exit", self)
        act_quit.setShortcuts([QKeySequence.StandardKey.Quit, QKeySequence("Alt+F4")])
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        # --- Edit Menu ---
        edit_menu = menubar.addMenu("&Edit")
        self._act_undo_touchup = QAction("Undo Touch-Up Stroke", self)
        self._act_undo_touchup.setShortcut(QKeySequence.StandardKey.Undo)
        self._act_undo_touchup.triggered.connect(self._on_undo_stroke)
        edit_menu.addAction(self._act_undo_touchup)

        self._act_delete_mark = QAction("Delete Selected Mark", self)
        self._act_delete_mark.setShortcut(QKeySequence("Del"))
        self._act_delete_mark.triggered.connect(self._delete_selected_touchup_from_menu)
        edit_menu.addAction(self._act_delete_mark)
        edit_menu.addSeparator()

        act_manage_presets = QAction("Manage Tonal Presets...", self)
        act_manage_presets.triggered.connect(self._on_manage_presets)
        edit_menu.addAction(act_manage_presets)
        edit_menu.addSeparator()

        self._act_reset_tool = QAction("Reset Current Tool", self)
        self._act_reset_tool.setShortcut(QKeySequence("Ctrl+Backspace"))
        self._act_reset_tool.triggered.connect(self._reset_current_tool)
        edit_menu.addAction(self._act_reset_tool)

        self._act_reset_all = QAction("Reset All Adjustments", self)
        self._act_reset_all.triggered.connect(self._reset_all_adjustments)
        edit_menu.addAction(self._act_reset_all)

        # --- View Menu ---
        view_menu = menubar.addMenu("&View")
        self._act_preview_restored = QAction("Preview Restored Document", self)
        self._act_preview_restored.setCheckable(True)
        self._act_preview_restored.toggled.connect(self._on_hold_preview_changed)
        view_menu.addAction(self._act_preview_restored)

        self._act_highlights = QAction("Toggle Highlights Overlay", self)
        self._act_highlights.setCheckable(True)
        self._act_highlights.setShortcut(QKeySequence("Ctrl+H"))
        self._act_highlights.toggled.connect(self._on_highlights_menu_toggled)
        view_menu.addAction(self._act_highlights)
        view_menu.addSeparator()

        self._act_zoom_in = QAction("Zoom In", self)
        self._act_zoom_in.setShortcuts([QKeySequence("Ctrl+="), QKeySequence("Ctrl++")])
        self._act_zoom_in.triggered.connect(lambda: self.canvas.graphics_view.zoom_in())
        view_menu.addAction(self._act_zoom_in)

        self._act_zoom_out = QAction("Zoom Out", self)
        self._act_zoom_out.setShortcut(QKeySequence("Ctrl+-"))
        self._act_zoom_out.triggered.connect(lambda: self.canvas.graphics_view.zoom_out())
        view_menu.addAction(self._act_zoom_out)

        self._act_fit = QAction("Fit to Window", self)
        self._act_fit.setShortcut(QKeySequence("Ctrl+0"))
        self._act_fit.triggered.connect(lambda: self.canvas.graphics_view.fit_to_window())
        view_menu.addAction(self._act_fit)

        self._act_100 = QAction("Actual Size — 100%", self)
        self._act_100.setShortcut(QKeySequence("Ctrl+1"))
        self._act_100.triggered.connect(lambda: self.canvas.graphics_view.set_zoom_100())
        view_menu.addAction(self._act_100)
        view_menu.addSeparator()

        self._act_show_explorer = QAction("Show File Explorer", self)
        self._act_show_explorer.setCheckable(True)
        self._act_show_explorer.setChecked(True)
        self._act_show_explorer.setShortcut(QKeySequence("Ctrl+B"))
        self._act_show_explorer.toggled.connect(
            lambda checked: self._set_explorer_collapsed(not checked, persist=True)
        )
        view_menu.addAction(self._act_show_explorer)

        self._act_show_preview = QAction("Show File Preview", self)
        self._act_show_preview.setCheckable(True)
        self._act_show_preview.setChecked(True)
        self._act_show_preview.toggled.connect(self._on_preview_menu_toggled)
        view_menu.addAction(self._act_show_preview)

        # --- Tools Menu ---
        tools_menu = menubar.addMenu("&Tools")
        self._act_before_after = QAction("Before / After\tEsc", self)
        self._act_before_after.triggered.connect(lambda: self.inspector.collapse_all(emit=True))
        tools_menu.addAction(self._act_before_after)
        tools_menu.addSeparator()

        self._tool_actions: Dict[str, QAction] = {}
        for pid, label, shortcut in TOOL_STEP_DEFS:
            act = QAction(label, self)
            act.setCheckable(True)
            act.setShortcut(QKeySequence(shortcut))
            act.triggered.connect(lambda _c=False, p=pid: self.inspector.expand_section(p, emit=True))
            tools_menu.addAction(act)
            self._tool_actions[pid] = act

        tools_menu.addSeparator()
        self._act_rot_left = QAction("Rotate 90° Left", self)
        self._act_rot_left.triggered.connect(lambda: self._on_rotate_90(False))
        tools_menu.addAction(self._act_rot_left)

        self._act_rot_right = QAction("Rotate 90° Right", self)
        self._act_rot_right.triggered.connect(lambda: self._on_rotate_90(True))
        tools_menu.addAction(self._act_rot_right)
        tools_menu.addSeparator()

        self._act_commit_tool = QAction("Done / Exit Active Tool", self)
        self._act_commit_tool.setShortcuts([QKeySequence("Ctrl+Return"), QKeySequence("Ctrl+Enter")])
        self._act_commit_tool.triggered.connect(lambda: self.inspector.collapse_all(emit=True))
        tools_menu.addAction(self._act_commit_tool)

        # --- Help Menu ---
        help_menu = menubar.addMenu("&Help")
        self._help_menu_action = help_menu.menuAction()
        act_quick_start = QAction("Quick Start", self)
        act_quick_start.setShortcut(QKeySequence("F1"))
        act_quick_start.triggered.connect(self._show_quick_start_dialog)
        help_menu.addAction(act_quick_start)
        help_menu.addSeparator()

        act_about = QAction(f"About {APP_NAME}", self)
        act_about.triggered.connect(self._show_about_dialog)
        help_menu.addAction(act_about)

        # Right-aligned Brand Corner inside the menu bar (keeps all 3 panels taller & aligned)
        brand_corner = QWidget(menubar)
        brand_corner.setObjectName("BrandCornerWidget")
        self._brand_corner = brand_corner
        bc_layout = QHBoxLayout(brand_corner)
        bc_layout.setContentsMargins(6, 0, 10, 4)
        bc_layout.setSpacing(6)

        icon_lbl = QLabel()
        icon_lbl.setPixmap(self._app_icon.pixmap(QSize(26, 26)))
        self._brand_icon = icon_lbl
        bc_layout.addWidget(icon_lbl, 0, Qt.AlignmentFlag.AlignBottom)

        wordmark = QLabel(BRAND_WORDMARK_HTML)
        wordmark.setTextFormat(Qt.TextFormat.RichText)
        wordmark.setObjectName("BrandWordmark")
        wordmark.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._brand_wordmark = wordmark
        bc_layout.addWidget(wordmark, 0, Qt.AlignmentFlag.AlignBottom)

        sep_lbl = QLabel("•")
        sep_lbl.setObjectName("MutedLabel")
        sep_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._brand_sep = sep_lbl
        bc_layout.addWidget(sep_lbl, 0, Qt.AlignmentFlag.AlignBottom)

        tagline_lbl = QLabel(APP_TAGLINE)
        tagline_lbl.setObjectName("TaglineLabel")
        tagline_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        self._brand_tagline = tagline_lbl
        bc_layout.addWidget(tagline_lbl, 0, Qt.AlignmentFlag.AlignBottom)

        self._align_brand_corner()
        menubar.setCornerWidget(brand_corner, Qt.Corner.TopRightCorner)

        # Active document chip ([filename  ✕]) centered in the open Menu Bar space
        self._menu_doc_name: str = ""
        self._menu_doc_chip = QWidget(menubar)
        self._menu_doc_chip.setObjectName("MenuDocChip")
        chip_layout = QHBoxLayout(self._menu_doc_chip)
        chip_layout.setContentsMargins(10, 2, 5, 2)
        chip_layout.setSpacing(6)

        self._menu_doc_label = QLabel("")
        self._menu_doc_label.setObjectName("MenuDocTitle")
        self._menu_doc_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        chip_layout.addWidget(self._menu_doc_label)

        self._menu_close_btn = QPushButton("✕")
        self._menu_close_btn.setObjectName("MenuDocCloseBtn")
        self._menu_close_btn.setFixedSize(20, 20)
        self._menu_close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._menu_close_btn.setToolTip("Close current document (Ctrl+W)")
        self._menu_close_btn.clicked.connect(self.close_document)
        chip_layout.addWidget(self._menu_close_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self._menu_doc_chip.setVisible(False)
        menubar.installEventFilter(self)
        brand_corner.installEventFilter(self)

    def _align_brand_corner(self) -> None:
        """Align icon, KEMPIS INK serifs, bullet, and tagline to a shared baseline via QFontMetrics."""
        if not hasattr(self, "_brand_wordmark"):
            return
        for widget in (
            self._brand_icon,
            self._brand_wordmark,
            self._brand_sep,
            self._brand_tagline,
        ):
            widget.ensurePolished()

        wm_fm = QFontMetrics(self._brand_wordmark.font())
        sep_fm = QFontMetrics(self._brand_sep.font())
        tag_fm = QFontMetrics(self._brand_tagline.font())

        # Outer arch glass bottom sits 16/256 above the bottom of the 256x256 SVG viewBox.
        icon_h = self._brand_icon.pixmap().deviceIndependentSize().height() or 26.0
        icon_bottom_inset = max(1, round(icon_h * (16.0 / 256.0)))
        target_baseline = max(tag_fm.descent(), icon_bottom_inset)

        icon_mb = max(0, target_baseline - icon_bottom_inset)
        tag_mb = max(0, target_baseline - tag_fm.descent())

        # Trim unused lowercase descender space beneath all-caps KEMPIS INK so its baseline
        # lands at target_baseline above the shared bottom edge without growing QMenuBar.
        wm_h = wm_fm.ascent() + target_baseline
        if self._brand_wordmark.height() != wm_h or self._brand_wordmark.maximumHeight() != wm_h:
            self._brand_wordmark.setFixedHeight(wm_h)
        self._brand_wordmark.setContentsMargins(0, 0, 0, 0)
        self._brand_icon.setContentsMargins(0, 0, 0, icon_mb)
        self._brand_tagline.setContentsMargins(0, 0, 0, tag_mb)

        # Center the bullet glyph optically against the average cap-height above the shared baseline.
        bullet_rect = sep_fm.tightBoundingRect("•")
        bullet_center_from_bottom = sep_fm.descent() - (bullet_rect.top() + bullet_rect.bottom()) / 2.0
        desired_center_from_bottom = target_baseline + (wm_fm.capHeight() + tag_fm.capHeight()) / 4.0
        sep_mb = max(0, round(desired_center_from_bottom - bullet_center_from_bottom))
        self._brand_sep.setContentsMargins(0, 0, 0, sep_mb)

    def _set_menu_doc_name(self, name: str) -> None:
        self._menu_doc_name = str(name or "")
        self._reposition_menu_doc_label()

    def _reposition_menu_doc_label(self) -> None:
        if not hasattr(self, "_menu_doc_chip"):
            return
        if not self._menu_doc_name:
            self._menu_doc_chip.setVisible(False)
            self._menu_doc_label.setText("")
            return
        menubar = self.menuBar()
        help_rect = menubar.actionGeometry(self._help_menu_action)
        left_bound = (help_rect.right() + 18) if help_rect.isValid() else 180
        corner_x = (
            self._brand_corner.x()
            if self._brand_corner.isVisible() and self._brand_corner.width() > 0
            else menubar.width()
        )
        right_bound = corner_x - 18
        avail_w = right_bound - left_bound
        if avail_w < 110:
            self._menu_doc_chip.setVisible(False)
            return

        overhead_w = 42  # horizontal padding + spacing + 20px close button
        target_cap = min(avail_w, min(460, max(240, int(menubar.width() * 0.32))))
        max_text_w = max(40, target_cap - overhead_w)
        fm = self._menu_doc_label.fontMetrics()
        elided = fm.elidedText(self._menu_doc_name, Qt.TextElideMode.ElideMiddle, max_text_w)
        chip_w = min(target_cap, fm.horizontalAdvance(elided) + overhead_w)
        ideal_x = (menubar.width() - chip_w) // 2
        x = max(left_bound, min(right_bound - chip_w, ideal_x))
        h = min(28, max(24, menubar.height() - 10))
        y = max(2, (menubar.height() - h) // 2)
        self._menu_doc_label.setText(elided)
        self._menu_doc_chip.setToolTip(self._menu_doc_name)
        self._menu_doc_chip.setGeometry(x, y, chip_w, h)
        self._menu_doc_chip.setVisible(True)
        self._menu_doc_chip.raise_()

    def _build_layout(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 3-Pane Horizontal QSplitter
        self.splitter = DarkroomSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(4)
        self.splitter.setOpaqueResize(True)

        self.explorer = ExplorerPanel()
        self.canvas = CanvasView()
        self.inspector = InspectorPanel()

        self.splitter.addWidget(self.explorer)
        self.splitter.addWidget(self.canvas)
        self.splitter.addWidget(self.inspector)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([242, 635, 443])

        root.addWidget(self.splitter, 1)
        self.setCentralWidget(central)

    def _wire_signals(self) -> None:
        # Explorer & Canvas drag-drop loading / Hold Preview
        self.explorer.file_selected.connect(lambda p: self.load_scan(p, confirm_switch=True))
        self.explorer.panel_collapse_requested.connect(
            lambda c: self._set_explorer_collapsed(c, persist=True)
        )
        self.explorer.preview_collapse_changed.connect(lambda _c: self._sync_menu_states())
        self.canvas.file_dropped.connect(lambda p: self.load_scan(p, confirm_switch=True))
        self.canvas.hold_preview_changed.connect(self._on_hold_preview_changed)
        self.canvas.highlights_toggled.connect(self._on_highlights_toggled)

        # Canvas interactive overlays & rotate bar -> state
        self.canvas.crop_changed.connect(self._on_crop_changed)
        self.canvas.reset_crop_requested.connect(self._on_reset_crop)
        self.canvas.perspective_changed.connect(self._on_perspective_changed)
        self.canvas.rotate_90_requested.connect(self._on_rotate_90)
        self.canvas.deskew_angle_changed.connect(self._on_deskew_angle_changed)
        self.canvas.brush_stroke_added.connect(self._on_brush_stroke_added)
        self.canvas.graphics_view.brush_wheel_step_requested.connect(self.inspector.step_brush_size)
        self.canvas.touchup_mark_selected.connect(self._on_touchup_mark_selected)
        self.canvas.touchup_mark_deleted.connect(self._on_touchup_mark_right_deleted)

        # Inspector presets
        self.inspector.preset_selected.connect(self._on_preset_selected)
        self.inspector.preset_save_current.connect(self._on_preset_save_current)
        self.inspector.preset_save_as.connect(self._on_preset_save_as)
        self.inspector.preset_reset.connect(self._on_preset_reset)
        self.inspector.preset_manage_requested.connect(self._on_manage_presets)

        # Accordion exclusivity & header reset icons
        self.inspector.active_panel_changed.connect(self._on_active_panel_changed)
        self.inspector.section_reset_requested.connect(self._on_section_reset)

        # Steps 1 & 2: Rotate / Deskew
        self.inspector.deskew_grid_toggled.connect(self._on_deskew_grid_toggled)

        # Step 3: Crop
        self.inspector.crop_aspect_changed.connect(self._on_crop_aspect_changed)
        self.inspector.crop_left_page_requested.connect(lambda: self._on_crop_half_page("left"))
        self.inspector.crop_right_page_requested.connect(lambda: self._on_crop_half_page("right"))

        # Panel 3: Margins
        self.inspector.margin_px_changed.connect(self._on_margin_changed)

        # Panel 4: Adjust Paper & Ink
        self.inspector.even_paper_changed.connect(self._on_even_paper_changed)
        self.inspector.lighten_paper_changed.connect(self._on_lighten_paper_changed)
        self.inspector.darken_text_changed.connect(self._on_darken_text_changed)
        self.inspector.sharpen_ink_changed.connect(self._on_sharpen_ink_changed)
        self.inspector.curve_points_changed.connect(self._on_curve_points_changed)
        self.inspector.reset_curve_requested.connect(self._on_reset_curve)

        # Panel 5: Touch-Up
        self.inspector.brush_settings_changed.connect(self._on_brush_settings_changed)
        self.inspector.selected_touchup_params_changed.connect(
            self._on_selected_touchup_params_changed
        )
        self.inspector.undo_stroke_requested.connect(self._on_undo_stroke)

        # Print & Export
        self.inspector.print_requested.connect(self._on_print_requested)
        self.inspector.export_requested.connect(self._on_export_requested)

    # --- Global Backspace hold-to-view-original filter & clean shutdown ---

    @staticmethod
    def _is_text_input_focused() -> bool:
        focus_widget = QApplication.focusWidget()
        if focus_widget is None:
            return False
        return focus_widget.metaObject().className() in (
            "QLineEdit",
            "QSpinBox",
            "QDoubleSpinBox",
        )

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if hasattr(self, "_menu_doc_label") and (
            obj is self.menuBar() or obj is getattr(self, "_brand_corner", None)
        ):
            if event.type() in (
                QEvent.Type.FontChange,
                QEvent.Type.StyleChange,
                QEvent.Type.Show,
            ):
                self._align_brand_corner()
            if event.type() in (
                QEvent.Type.Resize,
                QEvent.Type.Move,
                QEvent.Type.Show,
                QEvent.Type.LayoutRequest,
            ):
                self._reposition_menu_doc_label()
            return super().eventFilter(obj, event)

        if event.type() == QEvent.Type.WindowDeactivate:
            self.canvas.graphics_view.set_flash_original(False)
            if self._hold_preview:
                self._on_hold_preview_changed(False)
            return super().eventFilter(obj, event)

        if event.type() == QEvent.Type.ShortcutOverride and self._is_text_input_focused():
            if event.matches(QKeySequence.StandardKey.Undo) or event.key() in (
                Qt.Key.Key_Delete,
                Qt.Key.Key_Backspace,
            ):
                event.accept()
                return True

        if event.type() == QEvent.Type.KeyPress:
            if (
                QApplication.activeModalWidget() is None
                and self.engine.proxy_bgr is not None
                and not self._is_text_input_focused()
            ):
                if event.matches(QKeySequence.StandardKey.Undo):
                    self._on_undo_stroke()
                    return True
                if event.key() == Qt.Key.Key_Delete and self._selected_touchup is not None:
                    mode, idx = self._selected_touchup
                    self._delete_touchup_mark(mode, idx)
                    return True
                if event.key() == Qt.Key.Key_Escape:
                    if self._selected_touchup is not None:
                        self._clear_selected_touchup()
                        return True
                    if self.inspector.active_panel():
                        self.inspector.collapse_all(emit=True)
                        return True

        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            if event.key() == Qt.Key.Key_Backspace:
                if (
                    QApplication.activeModalWidget() is None
                    and self.engine.proxy_bgr is not None
                    and not self._is_text_input_focused()
                ):
                    if not event.isAutoRepeat():
                        self.canvas.graphics_view.set_flash_original(
                            event.type() == QEvent.Type.KeyPress
                        )
                    return True
        return super().eventFilter(obj, event)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._render_timer.stop()
        for worker in (self._print_worker, self._export_worker):
            if worker is not None and worker.isRunning():
                worker.wait(2000)
        self._capture_last_used_if_customized()
        super().closeEvent(event)

    # --- Helper accessors ---

    def _default_document_dir(self) -> Path:
        if self.state.source_file:
            parent = Path(self.state.source_file).parent
            if parent.is_dir():
                return parent
        return self.explorer.current_directory()

    def _capture_last_used_if_customized(self) -> None:
        """Persist current non-default tonal settings into 'Last Used' before switching/closing."""
        if not self.state.source_file:
            return
        if not self.presets.get_default_preset().matches(self.state.shared_tonal):
            self.presets.update_last_used(self.state.shared_tonal)

    def _update_dimensions_readout(self) -> None:
        dims = self.engine.estimate_output_dimensions(self.state)
        if dims is not None:
            self.canvas.set_dimensions_readout(dims[0], dims[1])

    def _sync_inspector(self) -> None:
        self._dirty_geometry = bool(self.state.source_file) and self.state.page.has_any_adjustments()
        self.inspector.sync_from_state(
            self.state,
            can_undo_touchup=bool(self._touchup_undo_stack),
        )
        self.canvas.set_rotate_angle(self.state.page.deskew_angle)
        self.canvas.set_highlights_state(
            bool(self.state.page.highlight_strokes),
            self.state.page.show_highlights,
        )
        self._update_dimensions_readout()
        self._sync_menu_states()

    def _refresh_preset_ui(self) -> None:
        modified = self.presets.is_modified(self.state.preset_name, self.state.shared_tonal)
        protected = self.presets.is_protected(self.state.preset_name)
        matches_default = self.presets.get_default_preset().matches(self.state.shared_tonal)
        self.inspector.set_preset_list(
            self.presets.list_names(),
            self.state.preset_name,
            modified,
            is_protected=protected,
            matches_default=matches_default,
        )

    def _effective_render_panel(self) -> str:
        return "" if self._hold_preview else self._active_panel

    def _compute_content_rect(
        self, img_shape: Optional[Tuple[int, int]]
    ) -> Tuple[float, float, float, float]:
        """Compute normalized inner paper bounds inside white margins for pixel-exact Touch-Up."""
        eff_panel = self._effective_render_panel()
        if (
            img_shape is None
            or eff_panel in ("rotate", "deskew", "crop")
            or self.state.page.margin_px <= 0
        ):
            return (0.0, 0.0, 1.0, 1.0)
        h, w = img_shape
        m = max(1, int(round(self.state.page.margin_px * self.engine.proxy_scale)))
        if w <= 2 * m + 4 or h <= 2 * m + 4:
            return (0.0, 0.0, 1.0, 1.0)
        return (m / float(w), m / float(h), (w - m) / float(w), (h - m) / float(h))

    def _sync_overlay_geometry(self, img_shape: Optional[Tuple[int, int]] = None) -> None:
        shape = img_shape if img_shape is not None else self._last_rendered_shape
        page = self.state.page
        self.canvas.graphics_view.set_overlay_geometry(
            page.crop_box,
            page.perspective_quad,
            self._show_deskew_grid,
            content_rect=self._compute_content_rect(shape),
            crop_aspect=page.crop_aspect,
            crop_aspect_landscape=page.crop_aspect_landscape,
        )
        sel_idx = (
            self._selected_touchup[1]
            if (
                self._selected_touchup is not None
                and self._selected_touchup[0] == self.inspector._brush_mode
            )
            else None
        )
        self.canvas.graphics_view.set_touchup_marks(
            page.inpaint_strokes,
            page.ink_boost_strokes,
            page.highlight_strokes,
            selected_idx=sel_idx,
        )

    @staticmethod
    def _panel_stage_group(panel_id: str) -> str:
        if panel_id == "deskew":
            return "deskew"
        if panel_id in ("rotate", "crop"):
            return "crop"
        return "final"

    def _schedule_render(self, fit: bool = False) -> None:
        if fit:
            self._pending_fit = True
        self._render_timer.start()

    def _render_preview_now(self) -> None:
        result = self.engine.render_preview(
            self.state, active_panel=self._effective_render_panel()
        )
        if result is None:
            return
        self._last_rendered_shape = result.after_gray.shape[:2]
        self.inspector.set_histogram(result.histogram)
        self.inspector.set_ink_usage(result.ink_usage_pct)
        self._sync_overlay_geometry(self._last_rendered_shape)
        self.canvas.graphics_view.set_rendered_images(
            result.after_gray, result.before_bgr, fit=self._pending_fit
        )
        self._pending_fit = False

    # --- File & Project loading ---

    def load_scan(
        self,
        file_path: str | Path,
        reset_geometry: bool = True,
        confirm_switch: bool = False,
    ) -> None:
        target = Path(file_path).resolve()
        if not target.is_file():
            QMessageBox.warning(self, APP_NAME, f"File not found:\n{target}")
            return

        # Confirm before switching away if the current document has geometry/brush adjustments
        current_src = Path(self.state.source_file).resolve() if self.state.source_file else None
        if (
            confirm_switch
            and not self._skip_switch_confirm
            and current_src is not None
            and current_src != target
            and self._dirty_geometry
        ):
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Switch Document?")
            box.setText(f"Load '{target.name}' into Preview?")
            box.setInformativeText(
                f"Your adjustments on '{current_src.name}' are kept for this session."
            )
            btn_switch = box.addButton("Load Document", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            cb_remember = QCheckBox("Don't ask again this session")
            box.setCheckBox(cb_remember)
            box.setDefaultButton(btn_switch)
            box.exec()
            remember = cb_remember.isChecked()
            accepted = box.clickedButton() == btn_switch
            box.deleteLater()
            if remember:
                self._skip_switch_confirm = True
            if not accepted:
                return

        # Snapshot outgoing document's non-default tonal state into 'Last Used' & session cache
        if current_src is not None and str(current_src) != str(target):
            self._capture_last_used_if_customized()
            if self._has_any_adjustments():
                self._session_states[str(current_src)] = self.state.to_dict()
            else:
                self._session_states.pop(str(current_src), None)
        elif current_src is not None and reset_geometry:
            self._capture_last_used_if_customized()

        try:
            full_w, full_h = self.engine.load_file(target)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, APP_NAME, f"Could not load document:\n{exc}")
            return

        self.inspector.set_leaf_longest_px(max(full_w, full_h))
        self._record_recent_file(target)

        if reset_geometry:
            saved_dict = self._session_states.get(str(target))
            if saved_dict is not None and (current_src is None or str(current_src) != str(target)):
                # Re-opening an already-edited document from this session restores its full state
                self.state = ProjectState.from_dict(saved_dict)
            else:
                # Freshly opened document always starts safely on Default (Auto)
                self.state.apply_new_source_file(
                    target,
                    default_tonal=self.presets.get_default_preset(),
                    default_preset_name=PresetManager.DEFAULT_PRESET_NAME,
                )
        self._dirty_geometry = self.state.page.has_any_adjustments()
        self._touchup_undo_stack.clear()

        # Always start every newly loaded document with all tool dropdowns closed
        self._active_panel = ""
        self._hold_preview = False
        self._selected_touchup = None
        self._selected_edit_undo_pushed = False
        self.inspector.collapse_all(emit=False)

        self.setWindowTitle(f"{APP_NAME} — {target.name}")
        self._set_menu_doc_name(target.name)
        self.explorer.set_active_file(target)

        self.canvas.set_document_loaded(True)
        self.explorer.set_document_loaded(True)
        self.canvas.set_preview_checked(False)
        self.canvas.graphics_view.set_hold_preview(False)
        self.canvas.set_active_panel("")
        self.canvas.graphics_view.reset_wipe()
        self.inspector.set_document_loaded(True)
        self._refresh_preset_ui()
        self._sync_inspector()
        self.canvas.graphics_view.setFocus()
        self._schedule_render(fit=True)

    def close_document(self) -> None:
        """Unload the active document from Preview and return cleanly to the empty canvas."""
        if not self.state.source_file and self.engine.full_bgr is None:
            return
        current_src = Path(self.state.source_file).resolve() if self.state.source_file else None
        self._capture_last_used_if_customized()
        if current_src is not None:
            if self._has_any_adjustments():
                self._session_states[str(current_src)] = self.state.to_dict()
            else:
                self._session_states.pop(str(current_src), None)

        self._render_timer.stop()
        self.engine.full_bgr = None
        self.engine.proxy_bgr = None
        self.engine.source_path = ""
        self.engine.invalidate_cache()
        self._last_rendered_shape = None

        self.state.apply_new_source_file(
            "",
            default_tonal=self.presets.get_default_preset(),
            default_preset_name=PresetManager.DEFAULT_PRESET_NAME,
        )
        self._active_panel = ""
        self._hold_preview = False
        self._dirty_geometry = False
        self._touchup_undo_stack.clear()
        self._selected_touchup = None
        self._selected_edit_undo_pushed = False

        self.setWindowTitle(APP_NAME)
        self._set_menu_doc_name("")
        self.explorer.set_active_file("")
        self.canvas.clear_document()
        self.canvas.set_preview_checked(False)
        self.inspector.set_histogram(None)
        self.inspector.set_document_loaded(False)
        self.explorer.set_document_loaded(False)
        if self.explorer.is_panel_collapsed():
            self._set_explorer_collapsed(False, persist=False)
        self._refresh_preset_ui()
        self._sync_inspector()

    def _load_recent_files(self) -> List[str]:
        if self._recent_files_cache is None:
            raw = self._settings.value("file/recent_scans_json", "")
            items: List[str] = []
            if isinstance(raw, str) and raw.strip():
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        items = [str(x) for x in parsed if x]
                except Exception:  # noqa: BLE001
                    items = []
            elif isinstance(raw, (list, tuple)):
                items = [str(x) for x in raw if x]
            self._recent_files_cache = items

        valid: List[str] = []
        seen: set[str] = set()
        for item in self._recent_files_cache:
            try:
                resolved = Path(item).resolve()
            except OSError:
                continue
            key = str(resolved)
            if key not in seen and resolved.is_file():
                seen.add(key)
                valid.append(key)
            if len(valid) >= 8:
                break
        if valid != self._recent_files_cache:
            self._recent_files_cache = valid
            self._settings.setValue("file/recent_scans_json", json.dumps(valid))
        return list(valid)

    def _record_recent_file(self, path: Path) -> None:
        resolved = str(Path(path).resolve())
        recents = [p for p in self._load_recent_files() if p != resolved]
        recents.insert(0, resolved)
        recents = recents[:8]
        self._recent_files_cache = recents
        self._settings.setValue("file/recent_scans_json", json.dumps(recents))
        self._rebuild_recent_menu()

    def _clear_recent_files(self) -> None:
        self._recent_files_cache = []
        self._settings.setValue("file/recent_scans_json", "[]")
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self) -> None:
        if not hasattr(self, "_recent_menu"):
            return
        self._recent_menu.clear()
        recents = self._load_recent_files()
        if not recents:
            empty_act = QAction("No Recent Files", self)
            empty_act.setEnabled(False)
            self._recent_menu.addAction(empty_act)
        else:
            name_counts = Counter(Path(p).name.lower() for p in recents)
            for p_str in recents:
                p_obj = Path(p_str)
                if name_counts[p_obj.name.lower()] > 1 and p_obj.parent.name:
                    label = f"{p_obj.parent.name}{os.sep}{p_obj.name}"
                else:
                    label = p_obj.name
                act = QAction(label.replace("&", "&&"), self)
                act.setToolTip(p_str)
                act.setStatusTip(p_str)
                act.triggered.connect(
                    lambda _c=False, target=p_str: self.load_scan(target, confirm_switch=True)
                )
                self._recent_menu.addAction(act)
        self._recent_menu.addSeparator()
        clear_act = QAction("Clear Recent Files", self)
        clear_act.setEnabled(bool(recents))
        clear_act.triggered.connect(self._clear_recent_files)
        self._recent_menu.addAction(clear_act)

    def _has_any_adjustments(self) -> bool:
        has_tonal = not self.presets.get_default_preset().matches(self.state.shared_tonal)
        return self.state.page.has_any_adjustments() or has_tonal

    def _reload_original_scan(self) -> None:
        if not self.state.source_file or self.engine.full_bgr is None:
            return
        src = Path(self.state.source_file).resolve()
        if not src.is_file():
            return
        if self._has_any_adjustments():
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Reload Original Document?")
            box.setText(f"Discard current adjustments on '{src.name}' and reload from disk?")
            btn_ok = box.addButton("Reload Original", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_ok)
            box.exec()
            accepted = box.clickedButton() == btn_ok
            box.deleteLater()
            if not accepted:
                return
        self._session_states.pop(str(src), None)
        self._dirty_geometry = False
        self.state.apply_new_source_file(
            src,
            default_tonal=self.presets.get_default_preset(),
            default_preset_name=PresetManager.DEFAULT_PRESET_NAME,
        )
        self.load_scan(src, reset_geometry=False, confirm_switch=False)

    def _delete_selected_touchup_from_menu(self) -> None:
        if self._selected_touchup is None:
            return
        mode, idx = self._selected_touchup
        self._delete_touchup_mark(mode, idx)

    def _reset_current_tool(self) -> None:
        pid = self._active_panel
        if pid:
            self._on_section_reset(pid)

    def _reset_all_adjustments(self) -> None:
        if not self.state.source_file or self.engine.full_bgr is None:
            return
        if not self._has_any_adjustments():
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Reset All Adjustments?")
        box.setText("Reset rotation, crop, padding, paper / ink, and touch-up marks?")
        box.setInformativeText("The scan will return to the Default (Auto) baseline.")
        btn_ok = box.addButton("Reset All", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_ok)
        box.exec()
        accepted = box.clickedButton() == btn_ok
        box.deleteLater()
        if not accepted:
            return
        self._clear_selected_touchup()
        self._touchup_undo_stack.clear()
        self.state.page.reset_deskew()
        self.state.page.reset_crop()
        self.state.page.margin_px = 0
        self.state.page.inpaint_strokes.clear()
        self.state.page.ink_boost_strokes.clear()
        self.state.page.highlight_strokes.clear()
        self.state.preset_name = PresetManager.DEFAULT_PRESET_NAME
        self.state.shared_tonal = self.presets.get_default_preset()
        self._dirty_geometry = False
        self._refresh_preset_ui()
        self._sync_inspector()
        self._sync_overlay_geometry()
        self._schedule_render(fit=True)

    def _on_highlights_menu_toggled(self, checked: bool) -> None:
        if self.engine.proxy_bgr is None or not self.state.page.highlight_strokes:
            return
        if bool(self.state.page.show_highlights) != bool(checked):
            self._on_highlights_toggled(checked)

    def _on_preview_menu_toggled(self, checked: bool) -> None:
        want_collapsed = not bool(checked)
        if self.explorer._preview_collapsed != want_collapsed:
            self.explorer.set_preview_collapsed(want_collapsed, persist=True)

    def _set_explorer_collapsed(self, collapsed: bool, persist: bool = True) -> None:
        want = bool(collapsed)
        has_doc = bool(self.state.source_file) and self.engine.full_bgr is not None
        if want and not has_doc:
            self._sync_menu_states()
            return
        if want == self.explorer.is_panel_collapsed():
            self._sync_menu_states()
            return
        sizes = self.splitter.sizes()
        total = sum(sizes)
        insp_w = sizes[2] if len(sizes) >= 3 else 443
        if want:
            if sizes and sizes[0] >= 200:
                self._expanded_explorer_width = sizes[0]
            self.explorer.set_panel_collapsed(True)
            canvas_w = max(360, total - 36 - insp_w)
            self.splitter.setSizes([36, canvas_w, insp_w])
        else:
            self.explorer.set_panel_collapsed(False)
            exp_w = max(238, self._expanded_explorer_width)
            canvas_w = max(360, total - exp_w - insp_w)
            self.splitter.setSizes([exp_w, canvas_w, insp_w])
        if persist:
            self._settings.setValue("explorer/panel_collapsed", want)
        self._sync_menu_states()

    def _sync_menu_states(self) -> None:
        if not hasattr(self, "_act_close_doc"):
            return
        has_doc = bool(self.state.source_file) and self.engine.full_bgr is not None
        page = self.state.page
        total_strokes = (
            len(page.inpaint_strokes) + len(page.ink_boost_strokes) + len(page.highlight_strokes)
        )
        has_hl = bool(page.highlight_strokes)

        self._act_reload_scan.setEnabled(has_doc)
        self._act_close_doc.setEnabled(has_doc)
        self._act_save_proj.setEnabled(has_doc)
        self._act_export.setEnabled(has_doc)
        self._act_print.setEnabled(has_doc)

        self._act_undo_touchup.setEnabled(
            has_doc and (total_strokes > 0 or bool(self._touchup_undo_stack))
        )
        self._act_delete_mark.setEnabled(has_doc and self._selected_touchup is not None)
        active_sec = self.inspector.sections.get(self._active_panel)
        self._act_reset_tool.setEnabled(
            has_doc and active_sec is not None and active_sec.card_reset_btn.isVisible()
        )
        self._act_reset_all.setEnabled(has_doc and self._has_any_adjustments())

        self._act_before_after.setEnabled(has_doc)

        self._act_preview_restored.setEnabled(has_doc)
        self._act_preview_restored.blockSignals(True)
        self._act_preview_restored.setChecked(has_doc and self._hold_preview)
        self._act_preview_restored.blockSignals(False)

        self._act_highlights.setEnabled(has_doc and has_hl)
        self._act_highlights.blockSignals(True)
        self._act_highlights.setChecked(has_doc and has_hl and bool(page.show_highlights))
        self._act_highlights.blockSignals(False)

        self._act_zoom_in.setEnabled(has_doc)
        self._act_zoom_out.setEnabled(has_doc)
        self._act_fit.setEnabled(has_doc)
        self._act_100.setEnabled(has_doc)

        explorer_visible = not self.explorer.is_panel_collapsed()
        self._act_show_explorer.setEnabled(has_doc or not explorer_visible)
        self._act_show_explorer.blockSignals(True)
        self._act_show_explorer.setChecked(explorer_visible)
        self._act_show_explorer.blockSignals(False)

        self._act_show_preview.setEnabled(explorer_visible)
        self._act_show_preview.blockSignals(True)
        self._act_show_preview.setChecked(not self.explorer._preview_collapsed)
        self._act_show_preview.blockSignals(False)

        for pid, act in self._tool_actions.items():
            act.setEnabled(has_doc)
            act.blockSignals(True)
            act.setChecked(has_doc and self._active_panel == pid)
            act.blockSignals(False)

        self._act_rot_left.setEnabled(has_doc)
        self._act_rot_right.setEnabled(has_doc)
        self._act_commit_tool.setEnabled(has_doc and bool(self._active_panel))

    def _open_image_dialog(self) -> None:
        start_dir = str(self._default_document_dir())
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Open Archival Document",
            start_dir,
            "Archival Documents (*.jpg *.jpeg *.png *.tif *.tiff)",
        )
        if chosen:
            self.load_scan(chosen)

    def _save_project_dialog(self) -> None:
        default_name = f"{Path(self.state.source_file).stem or 'document'}.kempisink.json"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            f"Save {APP_NAME} Document Progress",
            str(self._default_document_dir() / default_name),
            "Document Progress (*.json)",
        )
        if chosen:
            self.state.save_json(chosen)

    def _load_project_dialog(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            f"Load {APP_NAME} Document Progress",
            str(self._default_document_dir()),
            "Document Progress (*.json)",
        )
        if not chosen:
            return
        try:
            loaded = ProjectState.load_json(chosen)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, APP_NAME, f"Invalid progress file:\n{exc}")
            return
        self._capture_last_used_if_customized()
        self.state = loaded
        self._touchup_undo_stack.clear()
        if self.state.source_file and Path(self.state.source_file).is_file():
            self.load_scan(self.state.source_file, reset_geometry=False)
        else:
            self._refresh_preset_ui()
            self._sync_inspector()

    # --- Accordion panel transitions, Hold Preview & header reset dispatcher ---

    def _needs_stage_refit(self, group_a: str, group_b: str) -> bool:
        if group_a == group_b:
            return False
        if "deskew" in (group_a, group_b):
            return True
        p = self.state.page
        if "crop" in (group_a, group_b):
            if p.has_custom_crop() or p.has_custom_perspective() or p.margin_px > 0:
                return True
        return False

    def _on_active_panel_changed(self, panel_id: str) -> None:
        if panel_id == self._active_panel and not self._hold_preview:
            self._sync_menu_states()
            return
        prev_group = self._panel_stage_group(self._active_panel)
        next_group = self._panel_stage_group(panel_id)
        if panel_id != "touchup":
            self._clear_selected_touchup()
        self._active_panel = panel_id
        self._hold_preview = False
        self.canvas.set_preview_checked(False)
        self.canvas.graphics_view.set_hold_preview(False)
        self.canvas.set_active_panel(panel_id)
        self._sync_inspector()
        self._sync_overlay_geometry()
        self._schedule_render(fit=self._needs_stage_refit(prev_group, next_group))

    def _on_hold_preview_changed(self, active: bool) -> None:
        if self._hold_preview == bool(active):
            return
        prev_group = self._panel_stage_group(self._effective_render_panel())
        self._hold_preview = bool(active)
        next_group = self._panel_stage_group(self._effective_render_panel())
        self.canvas.set_preview_checked(self._hold_preview)
        self.canvas.graphics_view.set_hold_preview(self._hold_preview)
        self._sync_menu_states()
        self._pending_fit = self._needs_stage_refit(prev_group, next_group)
        self._render_preview_now()

    def _on_section_reset(self, panel_id: str) -> None:
        if panel_id == "rotate":
            self._on_reset_rotate()
        elif panel_id == "deskew":
            self._on_reset_corners()
        elif panel_id == "crop":
            self._on_reset_crop()
        elif panel_id == "margins":
            self._on_reset_margins()
        elif panel_id == "light":
            self._on_preset_reset()
        elif panel_id == "touchup":
            self._on_header_reset_touchup()

    # --- Tonal Preset handlers ---

    def _on_preset_selected(self, name: str) -> None:
        self.state.preset_name = name
        self.state.shared_tonal = self.presets.get_preset(name)
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    def _on_preset_save_current(self) -> None:
        if self.presets.is_protected(self.state.preset_name):
            QMessageBox.information(
                self,
                APP_NAME,
                f"'{self.state.preset_name}' is automatic.\nClick 'Save New...' to save your adjustments under a custom name.",
            )
            return
        self.presets.save_preset(self.state.preset_name, self.state.shared_tonal)
        self._refresh_preset_ui()
        self._sync_inspector()

    def _on_preset_save_as(self, new_name: str) -> None:
        if self.presets.is_protected(new_name.strip()):
            QMessageBox.warning(
                self,
                APP_NAME,
                f"'{new_name.strip()}' is reserved. Please choose a different preset name.",
            )
            return
        clean_new = new_name.strip()
        self.presets.save_preset(clean_new, self.state.shared_tonal)
        self.state.preset_name = clean_new
        self._refresh_preset_ui()
        self._sync_inspector()

    def _on_preset_reset(self) -> None:
        self._capture_last_used_if_customized()
        self.state.preset_name = PresetManager.DEFAULT_PRESET_NAME
        self.state.shared_tonal = self.presets.get_default_preset()
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    def _on_manage_presets(self) -> None:
        dlg = ManagePresetsDialog(
            self.presets,
            self.state.preset_name,
            app_icon=self._app_icon,
            parent=self,
        )
        dlg.exec()
        self.state.preset_name = dlg.resulting_active_name()
        dlg.deleteLater()
        self._refresh_preset_ui()
        self._sync_inspector()

    # --- Panel 1: Deskew and Rotate ---

    def _on_deskew_angle_changed(self, angle: float) -> None:
        self._dirty_geometry = True
        self.state.page.deskew_angle = float(angle)
        self._sync_inspector()
        self._sync_overlay_geometry()
        self._schedule_render()

    def _on_rotate_90(self, clockwise: bool) -> None:
        self._dirty_geometry = True
        self.state.page.rotate_90(clockwise)
        self._sync_inspector()
        self._sync_overlay_geometry()
        self._schedule_render(fit=True)

    def _on_reset_rotate(self) -> None:
        had_quad_rot = (int(self.state.page.rotate_quadrants) % 4) != 0
        self.state.page.reset_rotate()
        self._sync_inspector()
        self._sync_overlay_geometry()
        self._schedule_render(fit=had_quad_rot)

    def _on_deskew_grid_toggled(self, visible: bool) -> None:
        self._show_deskew_grid = visible
        self._sync_overlay_geometry()

    def _on_perspective_changed(self, quad: List[List[float]]) -> None:
        self._dirty_geometry = True
        self.state.page.perspective_quad = [list(p) for p in quad]
        self._sync_inspector()
        self._sync_overlay_geometry()
        if self._effective_render_panel() != "deskew":
            self._schedule_render()

    def _on_reset_corners(self) -> None:
        had_persp = self.state.page.has_custom_perspective()
        self.state.page.reset_perspective()
        self._sync_inspector()
        self._sync_overlay_geometry()
        if had_persp and self._effective_render_panel() != "deskew":
            self._schedule_render(fit=True)

    # --- Panel 2: Crop (including Left Page / Right Page spread auto-crop) ---

    def _apply_crop_box(self, box: List[float]) -> None:
        self._dirty_geometry = True
        self.state.page.crop_box = list(box)
        self._sync_inspector()
        self._sync_overlay_geometry()
        if self._effective_render_panel() != "crop":
            self._schedule_render(fit=True)

    def _on_crop_changed(self, crop_box: List[float]) -> None:
        self._dirty_geometry = True
        self.state.page.crop_box = list(crop_box)
        self._sync_inspector()
        self._sync_overlay_geometry()
        live_ink = self.engine.estimate_crop_ink_usage(self.state)
        if live_ink is not None:
            self.inspector.set_ink_usage(live_ink)
        if self._effective_render_panel() != "crop":
            self._schedule_render()

    def _on_crop_aspect_changed(self, aspect_key: str, landscape: bool) -> None:
        page = self.state.page
        page.crop_aspect = str(aspect_key or "free")
        page.crop_aspect_landscape = bool(landscape) and page.crop_aspect not in ("free", "square")
        w, h = self.canvas.graphics_view._doc_item.image_size()
        if w <= 1 or h <= 1:
            if self._last_rendered_shape is not None:
                h, w = self._last_rendered_shape
            else:
                w, h = 1000, 1000
        ratio = resolve_crop_aspect_ratio(page.crop_aspect, page.crop_aspect_landscape, w, h)
        if ratio is not None:
            self._dirty_geometry = True
            page.crop_box = fit_crop_box_to_aspect(page.crop_box, ratio, w, h)
        self._sync_inspector()
        self._sync_overlay_geometry()
        live_ink = self.engine.estimate_crop_ink_usage(self.state)
        if live_ink is not None:
            self.inspector.set_ink_usage(live_ink)
        if self._effective_render_panel() != "crop":
            self._schedule_render(fit=True)

    def _on_crop_half_page(self, side: str) -> None:
        box = self.engine.detect_half_page_crop(self.state, side=side)
        if box is None:
            return
        self.state.page.crop_aspect = "free"
        self.state.page.crop_aspect_landscape = False
        self._apply_crop_box(box)
        live_ink = self.engine.estimate_crop_ink_usage(self.state)
        if live_ink is not None:
            self.inspector.set_ink_usage(live_ink)

    def _on_reset_crop(self) -> None:
        self.state.page.reset_crop()
        self._sync_inspector()
        self._sync_overlay_geometry()
        if self._effective_render_panel() != "crop":
            self._schedule_render(fit=True)
        else:
            live_ink = self.engine.estimate_crop_ink_usage(self.state)
            if live_ink is not None:
                self.inspector.set_ink_usage(live_ink)

    # --- Panel 3: Margins ---

    def _on_margin_changed(self, px: int) -> None:
        self._dirty_geometry = True
        self.state.page.margin_px = px
        self._sync_inspector()
        self._schedule_render()

    def _on_reset_margins(self) -> None:
        self.state.page.margin_px = 0
        self._sync_inspector()
        self._schedule_render()

    # --- Panel 4: Adjust Paper & Ink ---

    def _on_even_paper_changed(self, pct: int) -> None:
        self.state.shared_tonal.flatten_illumination = pct > 0
        self.state.shared_tonal.flatten_strength = clamp(pct / 100.0, 0.0, 1.0)
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    def _on_lighten_paper_changed(self, pct: int) -> None:
        pts = copy.deepcopy(self.state.shared_tonal.curve_points)
        if len(pts) < 2:
            pts = copy.deepcopy(DEFAULT_CURVE_POINTS)
        lo_bound = pts[-2][0] + 0.015 if len(pts) >= 2 else 0.02
        wp_x = clamp(1.0 - 0.5 * (pct / 100.0), lo_bound, 1.0)
        pts[-1] = [round(wp_x, 4), pts[-1][1]]
        self.state.shared_tonal.curve_points = pts
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    def _on_darken_text_changed(self, pct: int) -> None:
        pts = copy.deepcopy(self.state.shared_tonal.curve_points)
        if len(pts) < 2:
            pts = copy.deepcopy(DEFAULT_CURVE_POINTS)
        hi_bound = pts[1][0] - 0.015 if len(pts) >= 2 else 0.98
        bp_x = clamp(0.5 * (pct / 100.0), 0.0, hi_bound)
        pts[0] = [round(bp_x, 4), pts[0][1]]
        self.state.shared_tonal.curve_points = pts
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    def _on_sharpen_ink_changed(self, clarity: int) -> None:
        self.state.shared_tonal.clarity = int(clamp(clarity, 0, 100))
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    def _on_curve_points_changed(self, points: List[List[float]]) -> None:
        self.state.shared_tonal.curve_points = [list(p) for p in points]
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    def _on_reset_curve(self) -> None:
        default_tonal = self.presets.get_default_preset()
        self.state.shared_tonal.curve_points = copy.deepcopy(default_tonal.curve_points)
        self._refresh_preset_ui()
        self._sync_inspector()
        self._schedule_render()

    # --- Panel 5: Touch-Up ---

    def _touchup_list_for_mode(self, mode: str) -> List[Dict[str, Any]]:
        page = self.state.page
        if mode == "inpaint":
            return page.inpaint_strokes
        if mode == "ink_boost":
            return page.ink_boost_strokes
        return page.highlight_strokes

    def _clear_selected_touchup(self) -> None:
        if self._selected_touchup is not None:
            self._selected_touchup = None
            self._selected_edit_undo_pushed = False
            self.inspector.load_selected_touchup_mark("", None)
            self._sync_overlay_geometry()
            self._sync_menu_states()

    def _on_brush_settings_changed(
        self,
        mode: str,
        radius: float,
        strength: float,
        hl_shape: str,
        hl_fill: bool,
        hl_color: str,
        hl_thickness: float,
    ) -> None:
        if self._selected_touchup is not None and self._selected_touchup[0] != mode:
            self._selected_touchup = None
            self._selected_edit_undo_pushed = False
        self.canvas.graphics_view.set_brush_settings(
            mode, radius, strength, hl_shape, hl_fill, hl_color, hl_thickness
        )
        self._sync_overlay_geometry()

    def _on_highlights_toggled(self, visible: bool) -> None:
        self.state.page.show_highlights = bool(visible)
        self._sync_inspector()
        self._schedule_render()

    def _on_touchup_mark_selected(self, idx: int) -> None:
        mode = self.inspector._brush_mode
        lst = self._touchup_list_for_mode(mode)
        if 0 <= idx < len(lst):
            self._selected_touchup = (mode, idx)
            self._selected_edit_undo_pushed = False
            self.inspector.load_selected_touchup_mark(mode, lst[idx])
        else:
            self._selected_touchup = None
            self._selected_edit_undo_pushed = False
            self.inspector.load_selected_touchup_mark(mode, None)
        self._sync_overlay_geometry()
        self._sync_menu_states()

    def _on_selected_touchup_params_changed(self, params: dict) -> None:
        if self._selected_touchup is None:
            return
        mode, idx = self._selected_touchup
        lst = self._touchup_list_for_mode(mode)
        if not (0 <= idx < len(lst)):
            return
        if not self._selected_edit_undo_pushed:
            self._touchup_undo_stack.append(("edit", mode, idx, copy.deepcopy(lst[idx])))
            self._selected_edit_undo_pushed = True
        lst[idx].update(params)
        self._dirty_geometry = True
        self._sync_overlay_geometry()
        self._sync_inspector()
        self._schedule_render()

    def _on_touchup_mark_right_deleted(self, idx: int) -> None:
        self._delete_touchup_mark(self.inspector._brush_mode, idx)

    def _delete_touchup_mark(self, mode: str, idx: int) -> None:
        lst = self._touchup_list_for_mode(mode)
        if not (0 <= idx < len(lst)):
            return
        removed = lst.pop(idx)
        self._touchup_undo_stack.append(("delete", mode, idx, copy.deepcopy(removed)))
        self._dirty_geometry = True
        if self._selected_touchup == (mode, idx):
            self._selected_touchup = None
            self._selected_edit_undo_pushed = False
            self.inspector.load_selected_touchup_mark(mode, None)
        elif self._selected_touchup is not None and self._selected_touchup[0] == mode:
            smode, sidx = self._selected_touchup
            if sidx > idx:
                self._selected_touchup = (smode, sidx - 1)
        self._sync_overlay_geometry()
        self._sync_inspector()
        self._schedule_render()

    def _on_brush_stroke_added(self, mode: str, stroke: dict) -> None:
        self._dirty_geometry = True
        self._selected_touchup = None
        self._selected_edit_undo_pushed = False
        self.inspector.load_selected_touchup_mark(mode, None)
        page = self.state.page
        if mode == "inpaint":
            page.inpaint_strokes.append(stroke)
        elif mode == "ink_boost":
            page.ink_boost_strokes.append(stroke)
        elif mode == "highlight":
            page.highlight_strokes.append(stroke)
            page.show_highlights = True
        self._touchup_undo_stack.append(("stroke", mode))
        self._sync_overlay_geometry()
        self._sync_inspector()
        self._schedule_render()

    def _on_undo_stroke(self) -> None:
        page = self.state.page
        self._clear_selected_touchup()
        if self._touchup_undo_stack:
            entry = self._touchup_undo_stack.pop()
            kind = entry[0]
            if kind == "clear":
                _, saved_inp, saved_ink, saved_hl = entry
                page.inpaint_strokes = copy.deepcopy(saved_inp)
                page.ink_boost_strokes = copy.deepcopy(saved_ink)
                page.highlight_strokes = copy.deepcopy(saved_hl)
            elif kind == "delete":
                _, mode, idx, saved_st = entry
                lst = self._touchup_list_for_mode(mode)
                insert_idx = max(0, min(len(lst), int(idx)))
                lst.insert(insert_idx, copy.deepcopy(saved_st))
            elif kind == "edit":
                _, mode, idx, old_st = entry
                lst = self._touchup_list_for_mode(mode)
                if 0 <= int(idx) < len(lst):
                    lst[int(idx)] = copy.deepcopy(old_st)
            elif kind == "stroke":
                mode = entry[1]
                lst = self._touchup_list_for_mode(mode)
                if lst:
                    lst.pop()
        elif page.highlight_strokes:
            page.highlight_strokes.pop()
        elif page.inpaint_strokes:
            page.inpaint_strokes.pop()
        elif page.ink_boost_strokes:
            page.ink_boost_strokes.pop()
        self._sync_overlay_geometry()
        self._sync_inspector()
        self._schedule_render()

    def _on_clear_strokes(self) -> None:
        page = self.state.page
        if not page.inpaint_strokes and not page.ink_boost_strokes and not page.highlight_strokes:
            return
        self._clear_selected_touchup()
        self._touchup_undo_stack.append(
            (
                "clear",
                copy.deepcopy(page.inpaint_strokes),
                copy.deepcopy(page.ink_boost_strokes),
                copy.deepcopy(page.highlight_strokes),
            )
        )
        page.inpaint_strokes.clear()
        page.ink_boost_strokes.clear()
        page.highlight_strokes.clear()
        self._sync_overlay_geometry()
        self._sync_inspector()
        self._schedule_render()

    def _on_header_reset_touchup(self) -> None:
        page = self.state.page
        total = len(page.inpaint_strokes) + len(page.ink_boost_strokes) + len(page.highlight_strokes)
        if total == 0:
            return
        if total >= 2:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Reset Touch-Up?")
            box.setText(f"Clear all {total} touch-up marks on this document?")
            box.setInformativeText("You can still restore them with Undo inside 6. Touch-Up.")
            btn_clear = box.addButton("Clear All", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_clear)
            box.exec()
            accepted = box.clickedButton() == btn_clear
            box.deleteLater()
            if not accepted:
                return
        self._on_clear_strokes()

    # --- Full-Resolution Print & 300 PPI Export ---

    def _on_print_requested(self) -> None:
        if self.engine.full_bgr is None:
            QMessageBox.information(self, APP_NAME, "Load an archival document before printing.")
            return

        src_path = Path(self.state.source_file)
        progress = QProgressDialog(
            "Preparing full-resolution document for Print & Preview...", None, 0, 0, self
        )
        progress.setWindowTitle(f"{APP_NAME} — Print")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.show()

        worker = RenderPrintPagesWorker(self.engine, self.state, parent=self)
        self._print_worker = worker

        def _cleanup_worker() -> None:
            progress.close()
            progress.deleteLater()
            worker.deleteLater()
            if self._print_worker is worker:
                self._print_worker = None

        def _ready(pages_with_hl: list, pages_no_hl: Optional[list]) -> None:
            _cleanup_worker()
            dlg = KempisInkPrintDialog(
                pages_with_hl,
                src_path.name or APP_NAME,
                source_path=str(src_path),
                pages_no_highlights=pages_no_hl,
                include_highlights=self.state.page.show_highlights,
                app_icon=self._app_icon,
                parent=self,
            )
            dlg.exec()
            dlg.deleteLater()

        def _fail(msg: str) -> None:
            _cleanup_worker()
            QMessageBox.critical(self, f"{APP_NAME} — Print Failed", msg)

        worker.finished_render.connect(_ready)
        worker.failed_render.connect(_fail)
        worker.start()

    def _default_export_stem(self, src_path: Path) -> str:
        stem = src_path.stem or "kempisink_export"
        half = self.state.page.inferred_crop_half()
        if half == "left" and not stem.lower().endswith("_left"):
            return f"{stem}_left"
        if half == "right" and not stem.lower().endswith("_right"):
            return f"{stem}_right"
        return stem

    def _on_export_requested(self) -> None:
        if self.engine.full_bgr is None:
            QMessageBox.information(self, APP_NAME, "Load an archival document before exporting.")
            return

        self._capture_last_used_if_customized()
        src_path = Path(self.state.source_file)
        default_dir = self._default_document_dir()
        has_hl = bool(self.state.page.highlight_strokes)
        dlg = KempisInkExportDialog(
            default_dir=default_dir,
            default_stem=self._default_export_stem(src_path),
            has_highlights=has_hl,
            include_highlights=self.state.page.show_highlights,
            output_dims=self.engine.estimate_output_dimensions(self.state),
            app_icon=self._app_icon,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            dlg.deleteLater()
            return

        out_dir = dlg.selected_dir()
        base_stem = dlg.base_stem()
        preset_key = dlg.selected_preset_key()
        preset_label = str(EXPORT_PRESETS[preset_key]["label"])
        include_hl = dlg.include_highlights() if has_hl else None
        dlg.deleteLater()

        progress = QProgressDialog(f"Exporting {preset_label}...", None, 0, 0, self)
        progress.setWindowTitle(f"{APP_NAME} — Export")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.show()

        worker = ExportWorker(
            self.engine,
            self.state,
            out_dir,
            base_stem,
            preset_key=preset_key,
            include_highlights=include_hl,
            parent=self,
        )
        self._export_worker = worker

        def _cleanup_export() -> None:
            progress.close()
            progress.deleteLater()
            worker.deleteLater()
            if self._export_worker is worker:
                self._export_worker = None

        def _done(paths: List[str]) -> None:
            _cleanup_export()
            joined = "\n".join(paths)
            QMessageBox.information(
                self,
                f"{APP_NAME} — Export Complete",
                f"Saved ({preset_label}):\n\n{joined}",
            )

        def _fail(msg: str) -> None:
            _cleanup_export()
            QMessageBox.critical(self, f"{APP_NAME} — Export Failed", msg)

        worker.finished_export.connect(_done)
        worker.failed_export.connect(_fail)
        worker.start()

    def _show_quick_start_dialog(self) -> None:
        dlg = QuickStartDialog(self._app_icon, self)
        dlg.exec()
        dlg.deleteLater()

    def _show_about_dialog(self) -> None:
        dlg = AboutKempisInkDialog(self._app_icon, self)
        dlg.exec()
        dlg.deleteLater()


def _configure_windows_taskbar_identity() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "KempisInk.ArchivalRestoration.1"
            )
        except Exception:  # noqa: BLE001
            pass


def create_application(argv: Optional[List[str]] = None) -> tuple[QApplication, KempisInkMainWindow]:
    _configure_windows_taskbar_identity()
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)

    if FONT_SPECTRAL_PATH.is_file():
        QFontDatabase.addApplicationFont(str(FONT_SPECTRAL_PATH))

    app_icon = QIcon(str(ICON_PATH)) if ICON_PATH.is_file() else QIcon()
    app.setWindowIcon(app_icon)

    QDir.addSearchPath("assets", str(resource_path("assets")))
    if THEME_PATH.is_file():
        app.setStyleSheet(THEME_PATH.read_text(encoding="utf-8"))

    window = KempisInkMainWindow(app_icon)
    return app, window


def main() -> int:
    app, window = create_application(sys.argv)
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
