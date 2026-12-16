"""Left embedded file explorer with Choose Folder, Choose Document, and Preview subsections."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import (
    QDir,
    QEvent,
    QFileInfo,
    QItemSelectionModel,
    QMimeData,
    QModelIndex,
    QObject,
    QPoint,
    QRect,
    QRectF,
    QSettings,
    QSize,
    QStandardPaths,
    Qt,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QDrag,
    QIcon,
    QImageReader,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFileIconProvider,
    QFileSystemModel,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionViewItem,
    QStyledItemDelegate,
    QToolTip,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from state import APP_NAME
from widgets.common import (
    ASSETS_DIR,
    COBALT,
    COBALT_TINT_BG,
    DARKROOM_BG,
    SUPPORTED_EXTENSIONS,
    TEXT_TINT_LIGHT,
    make_panel_header,
    make_ui_card,
    make_ui_card_with_header,
    set_dynamic_property,
)


NAME_FILTERS = [
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.tif",
    "*.tiff",
    "*.JPG",
    "*.JPEG",
    "*.PNG",
    "*.TIF",
    "*.TIFF",
]


class ElidedPathLabel(QLabel):
    """Single-line label that elides directory paths by collapsing whole segments from the inside out."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._full_text = ""
        self.setObjectName("ElidedPathLabel")
        self.setWordWrap(False)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_path(self, display_path: str, tooltip_path: Optional[str] = None) -> None:
        self._full_text = str(display_path)
        self.setToolTip(str(tooltip_path) if tooltip_path else self._full_text)
        self._update_elided()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elided()

    @staticmethod
    def _join_segments(segments: List[str]) -> str:
        if not segments:
            return ""
        if len(segments) == 1:
            return segments[0]
        head = segments[0]
        tail = os.sep.join(segments[1:])
        if head.endswith(("/", "\\")):
            return f"{head}{tail}"
        return f"{head}{os.sep}{tail}"

    def _update_elided(self) -> None:
        text = self._full_text
        if not text:
            super().setText("")
            return
        avail = max(40, self.width() - 4)
        fm = self.fontMetrics()
        if fm.horizontalAdvance(text) <= avail:
            super().setText(text)
            return

        parts = list(Path(text).parts)
        if len(parts) >= 3:
            anchor = parts[0]
            leaf = parts[-1]
            middle = parts[1:-1]
            # Progressively collapse intermediate folders from the inside out.
            for keep_total in range(len(middle) - 1, -1, -1):
                left_keep = (keep_total + 1) // 2
                right_keep = keep_total - left_keep
                segs = [anchor]
                segs.extend(middle[:left_keep])
                segs.append("…")
                if right_keep > 0:
                    segs.extend(middle[-right_keep:])
                segs.append(leaf)
                candidate = self._join_segments(segs)
                if fm.horizontalAdvance(candidate) <= avail:
                    super().setText(candidate)
                    return

            leaf_with_ellipsis = self._join_segments(["…", leaf])
            if fm.horizontalAdvance(leaf_with_ellipsis) <= avail:
                super().setText(leaf_with_ellipsis)
                return

            if fm.horizontalAdvance(leaf) <= avail:
                super().setText(leaf)
                return

            super().setText(fm.elidedText(leaf, Qt.TextElideMode.ElideRight, avail))
            return

        if len(parts) == 2:
            leaf = parts[-1]
            leaf_with_ellipsis = self._join_segments(["…", leaf])
            if fm.horizontalAdvance(leaf_with_ellipsis) <= avail:
                super().setText(leaf_with_ellipsis)
                return
            if fm.horizontalAdvance(leaf) <= avail:
                super().setText(leaf)
                return
            super().setText(fm.elidedText(leaf, Qt.TextElideMode.ElideRight, avail))
            return

        super().setText(fm.elidedText(text, Qt.TextElideMode.ElideRight, avail))


class _PreviewThumbnailLabel(QLabel):
    """Document Preview frame supporting double-click and drag-and-drop into Preview / Edit."""

    double_clicked = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._file_path: str = ""
        self._drag_start: Optional[QPoint] = None

    def set_file_path(self, path: str) -> None:
        self._file_path = str(path) if path else ""
        if self._file_path:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip("Double-click or drag to Preview / Edit to open this document")
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.setToolTip("")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._file_path:
            self._drag_start = event.position().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._drag_start is not None
            and self._file_path
            and (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            dist = (event.position().toPoint() - self._drag_start).manhattanLength()
            if dist >= QApplication.startDragDistance():
                self._drag_start = None
                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(self._file_path)])
                drag = QDrag(self)
                drag.setMimeData(mime)
                pm = self.pixmap()
                if pm is not None and not pm.isNull():
                    drag.setPixmap(
                        pm.scaled(96, 96, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    )
                drag.exec(Qt.DropAction.CopyAction)
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_start = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._file_path:
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class _SmoothTreeWheelFilter(QObject):
    """Slows down mousewheel scrolling in QTreeView for comfortable, controlled browsing."""

    def __init__(self, tree: QTreeView, px_per_step: int = 18) -> None:
        super().__init__(tree)
        self._tree = tree
        self._px_per_step = px_per_step

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel:
            delta_y = event.angleDelta().y()
            if delta_y != 0:
                sb = self._tree.verticalScrollBar()
                steps = delta_y / 120.0
                sb.setValue(int(round(sb.value() - steps * self._px_per_step)))
                return True
        return super().eventFilter(obj, event)


class _ArchivalIconProvider(QFileIconProvider):
    """Provides a subtle monochromatic folder icon only on folders; image files use no icon."""

    def __init__(self) -> None:
        super().__init__()
        folder_svg = ASSETS_DIR / "folder_mono.svg"
        self._folder_icon = QIcon(str(folder_svg)) if folder_svg.is_file() else QIcon()

    def icon(self, item) -> QIcon:  # type: ignore[override]
        if isinstance(item, QFileInfo):
            if item.isDir() and not self._folder_icon.isNull():
                return self._folder_icon
            return QIcon()
        if item == QFileIconProvider.IconType.Folder and not self._folder_icon.isNull():
            return self._folder_icon
        return QIcon()


class _LoadedFileDelegate(QStyledItemDelegate):
    """Styles the active/loaded scan row with the secondary cobalt tint and an editing pen icon."""

    def __init__(self, fs_model: QFileSystemModel, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._fs_model = fs_model
        self._active_path: str = ""
        pen_path = ASSETS_DIR / "editing_pen.svg"
        self._edit_icon = QIcon(str(pen_path)) if pen_path.is_file() else QIcon()

    def set_active_path(self, path: str) -> None:
        self._active_path = str(Path(path).resolve()) if path else ""

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        if self._active_path and not self._fs_model.isDir(index):
            try:
                item_path = str(Path(self._fs_model.filePath(index)).resolve())
            except OSError:
                item_path = ""
            if item_path == self._active_path:
                self._paint_active_row(painter, option, index)
                return

        super().paint(painter, option, index)

    def _paint_active_row(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r: QRect = option.rect

        # Clear base surface behind the rounded active pill
        painter.fillRect(r, DARKROOM_BG)

        # Cobalt-tinted secondary highlight matching RESTORE DOCUMENT and PRINT...
        pill_rect = QRectF(r).adjusted(2.5, 1.5, -3.5, -1.5)
        painter.setBrush(COBALT_TINT_BG)
        painter.setPen(QPen(COBALT, 1.0))
        painter.drawRoundedRect(pill_rect, 3.5, 3.5)

        # Match exact horizontal text position of unselected rows so loading never shifts text
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        text_sr = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, opt.widget)
        focus_margin = style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, opt, opt.widget) + 1
        left_x = text_sr.left() + focus_margin

        right_pad = 24
        center_y = pill_rect.center().y()
        deco = opt.icon
        if isinstance(deco, QIcon) and not deco.isNull():
            deco_sr = style.subElementRect(QStyle.SubElement.SE_ItemViewItemDecoration, opt, opt.widget)
            deco_size = 16
            deco_rect = QRect(
                deco_sr.left(), int(round(center_y - deco_size / 2.0)), deco_size, deco_size
            )
            painter.setOpacity(0.85)
            deco.paint(painter, deco_rect, Qt.AlignmentFlag.AlignCenter)
            painter.setOpacity(1.0)

        # Filename text (elided neatly without overlapping the editing pen icon)
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        text_rect = QRect(left_x, r.top(), max(20, r.right() - right_pad - left_x), r.height())
        painter.setPen(TEXT_TINT_LIGHT)
        painter.setFont(opt.font)
        elided_name = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(
            text_rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            elided_name,
        )

        # Small editing symbol vertically centered inside the cobalt pill
        if not self._edit_icon.isNull():
            pen_size = 13
            pen_rect = QRect(
                int(pill_rect.right()) - pen_size - 5,
                int(round(center_y - pen_size / 2.0)),
                pen_size,
                pen_size,
            )
            self._edit_icon.paint(painter, pen_rect, Qt.AlignmentFlag.AlignCenter)
        painter.restore()


class ExplorerPanel(QWidget):
    """Left darkroom browser divided into Choose Folder, Choose Document, and Preview subsections."""

    file_selected = Signal(str)
    panel_collapse_requested = Signal(bool)
    preview_collapse_changed = Signal(bool)

    def __init__(self, initial_dir: Optional[Path] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("ExplorerPanel")
        self.setMinimumWidth(238)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)

        self._history: List[Path] = []
        self._current_dir: Path = Path.home()
        self._active_file: str = ""
        self._peeked_file: str = ""
        self._panel_collapsed: bool = False
        self._preview_collapsed: bool = False
        self._preview_dirty: bool = False
        self._settings = QSettings(APP_NAME, APP_NAME)
        quill_path = ASSETS_DIR / "quill_inkwell.svg"
        self._empty_quill_pixmap = (
            QIcon(str(quill_path)).pixmap(QSize(84, 68)) if quill_path.is_file() else QPixmap()
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Unified 44px Header Bar with compact strip-collapse button
        self._header = make_panel_header(
            "FILE EXPLORER", object_name="ExplorerHeader", fixed_height=44
        )
        self.btn_collapse_panel = QPushButton("«")
        self.btn_collapse_panel.setObjectName("ExplorerStripBtn")
        self.btn_collapse_panel.setFixedSize(22, 22)
        self.btn_collapse_panel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_collapse_panel.setToolTip("Open a document before hiding File Explorer")
        self.btn_collapse_panel.setEnabled(False)
        self.btn_collapse_panel.clicked.connect(lambda: self.panel_collapse_requested.emit(True))
        hdr_lay_top = self._header.layout()
        if hdr_lay_top is not None:
            hdr_lay_top.addWidget(self.btn_collapse_panel, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._header)

        # Compact 36px vertical strip shown when Explorer is collapsed (Ctrl+B)
        self._collapsed_strip = QWidget()
        self._collapsed_strip.setObjectName("ExplorerCollapsedStrip")
        self._collapsed_strip.setFixedWidth(36)
        strip_lay = QVBoxLayout(self._collapsed_strip)
        strip_lay.setContentsMargins(0, 0, 0, 0)
        strip_lay.setSpacing(0)

        strip_hdr = QWidget()
        strip_hdr.setObjectName("ExplorerHeader")
        strip_hdr.setFixedHeight(44)
        strip_hdr_lay = QHBoxLayout(strip_hdr)
        strip_hdr_lay.setContentsMargins(0, 0, 0, 0)
        self.btn_expand_panel = QPushButton("»")
        self.btn_expand_panel.setObjectName("ExplorerStripBtn")
        self.btn_expand_panel.setFixedSize(24, 24)
        self.btn_expand_panel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_expand_panel.setToolTip("Show File Explorer (Ctrl+B)")
        self.btn_expand_panel.clicked.connect(lambda: self.panel_collapse_requested.emit(False))
        strip_hdr_lay.addWidget(self.btn_expand_panel, 0, Qt.AlignmentFlag.AlignCenter)
        strip_lay.addWidget(strip_hdr)

        strip_body = QWidget()
        strip_body.setObjectName("ExplorerTray")
        strip_lay.addWidget(strip_body, 1)

        self._collapsed_strip.setVisible(False)
        layout.addWidget(self._collapsed_strip, 1)

        # Tray holding 3 unified elevated Cards: CHOOSE FOLDER, CHOOSE DOCUMENT, DOCUMENT PREVIEW
        tray = QWidget()
        self._tray = tray
        tray.setObjectName("ExplorerTray")
        tray_layout = QVBoxLayout(tray)
        tray_layout.setContentsMargins(8, 8, 8, 8)
        tray_layout.setSpacing(8)

        # --- Card 1: CHOOSE FOLDER ---
        folder_card, folder_layout = make_ui_card("CHOOSE FOLDER", body_stretch=1)

        # Current folder path bar (middle-elided, full path on tooltip)
        path_bar = QWidget()
        path_bar.setObjectName("ExplorerPathBar")
        path_layout = QHBoxLayout(path_bar)
        path_layout.setContentsMargins(8, 5, 8, 5)
        self.path_label = ElidedPathLabel()
        path_layout.addWidget(self.path_label)
        folder_layout.addWidget(path_bar)

        # Navigation buttons below the current folder path
        nav_row = QHBoxLayout()
        nav_row.setSpacing(4)

        self.btn_back = self._make_nav_btn("nav_back.svg", "←", "Back to previous folder")
        self.btn_back.setEnabled(False)
        self.btn_back.clicked.connect(self.go_back)

        self.btn_up = self._make_nav_btn("nav_up.svg", "↑", "Up to parent folder")
        self.btn_up.clicked.connect(self.go_up)

        self.btn_docs = self._make_nav_btn("nav_home.svg", "⌂", "Go to Documents folder")
        self.btn_docs.clicked.connect(self.go_documents)

        self.folder_btn = QPushButton("Open Folder...")
        self.folder_btn.setObjectName("FolderButton")
        self.folder_btn.setFixedHeight(26)
        self.folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_btn.setToolTip("Browse for your archival scans folder")
        self.folder_btn.clicked.connect(self.choose_folder)

        nav_row.addWidget(self.btn_back)
        nav_row.addWidget(self.btn_up)
        nav_row.addWidget(self.btn_docs)
        nav_row.addWidget(self.folder_btn, 1)
        folder_layout.addLayout(nav_row)
        tray_layout.addWidget(folder_card, 0)

        # --- Card 2: CHOOSE FILE ---
        doc_card, doc_card_layout = make_ui_card(
            "CHOOSE FILE", body_margins=(4, 6, 4, 6), body_stretch=1
        )

        self.fs_model = QFileSystemModel(self)
        self._icon_provider = _ArchivalIconProvider()
        self.fs_model.setIconProvider(self._icon_provider)
        self.fs_model.setFilter(QDir.Filter.AllDirs | QDir.Filter.Files | QDir.Filter.NoDotAndDotDot)
        self.fs_model.setNameFilters(NAME_FILTERS)
        self.fs_model.setNameFilterDisables(False)

        self.tree = QTreeView(self)
        self.tree.setObjectName("FileTree")
        self.tree.viewport().setObjectName("FileTreeViewport")
        self.tree.setFrameShape(QFrame.Shape.NoFrame)
        self.tree.setModel(self.fs_model)
        self.tree.setHeaderHidden(True)
        self.tree.setAnimated(False)
        self.tree.setItemsExpandable(False)
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(8)
        self.tree.setAlternatingRowColors(False)
        self.tree.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.tree.verticalScrollBar().setSingleStep(14)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, Qt.SortOrder.AscendingOrder)

        for col in (1, 2, 3):
            self.tree.hideColumn(col)

        self._delegate = _LoadedFileDelegate(self.fs_model, self.tree)
        self.tree.setItemDelegate(self._delegate)

        # Slow smooth wheel scrolling + Enter/Return activation
        self._wheel_filter = _SmoothTreeWheelFilter(self.tree, px_per_step=18)
        self.tree.viewport().installEventFilter(self._wheel_filter)

        self.tree.setDragEnabled(True)
        self.tree.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.viewport().setMouseTracking(True)
        self.tree.viewport().installEventFilter(self)
        self.tree.installEventFilter(self)

        self.tree.doubleClicked.connect(self._on_index_activated)
        self.tree.selectionModel().currentChanged.connect(self._on_selection_peek)
        doc_card_layout.addWidget(self.tree, 1)
        tray_layout.addWidget(doc_card, 1)

        # --- Card 3: FILE PREVIEW (collapsible drawer above pinned BEGIN RESTORATION button) ---
        preview_card, peek_layout, peek_hdr, _peek_title = make_ui_card_with_header(
            "FILE PREVIEW", body_stretch=1
        )
        self._peek_card = preview_card
        self._peek_hdr = peek_hdr
        self._peek_body = peek_layout.parentWidget()
        self._peek_hdr.setProperty("collapsible", True)
        self._peek_hdr.setProperty("collapsed", False)
        self._peek_hdr.setCursor(Qt.CursorShape.PointingHandCursor)
        self._peek_hdr.installEventFilter(self)

        chev_path = ASSETS_DIR / "chevron_down.svg"
        if chev_path.is_file():
            pm_down = QIcon(str(chev_path)).pixmap(QSize(11, 11))
            self._chev_down_icon = QIcon(pm_down)
            pm_right = pm_down.transformed(
                QTransform().rotate(-90), Qt.TransformationMode.SmoothTransformation
            )
            self._chev_right_icon = QIcon(pm_right)
        else:
            self._chev_down_icon = QIcon()
            self._chev_right_icon = QIcon()

        self.btn_toggle_preview = QPushButton()
        self.btn_toggle_preview.setObjectName("CardCollapseBtn")
        self.btn_toggle_preview.setFixedSize(18, 18)
        self.btn_toggle_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_preview.clicked.connect(self.toggle_preview_collapsed)
        hdr_lay = self._peek_hdr.layout()
        if hdr_lay is not None:
            hdr_lay.addStretch(1)
            hdr_lay.addWidget(self.btn_toggle_preview, 0, Qt.AlignmentFlag.AlignVCenter)

        self.thumb_label = _PreviewThumbnailLabel()
        self.thumb_label.setObjectName("ThumbnailFrame")
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setFixedHeight(118)
        self.thumb_label.setWordWrap(True)
        self.thumb_label.double_clicked.connect(self.load_selected_into_preview)

        thumb_overlay = QHBoxLayout(self.thumb_label)
        thumb_overlay.setContentsMargins(6, 6, 6, 6)
        thumb_overlay.addStretch()

        self.btn_clear_peek = QPushButton("✕")
        self.btn_clear_peek.setObjectName("ClearPeekButton")
        self.btn_clear_peek.setFixedSize(20, 20)
        self.btn_clear_peek.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_peek.setToolTip("Dismiss preview and return to empty state")
        self.btn_clear_peek.clicked.connect(self.clear_preview)
        thumb_overlay.addWidget(
            self.btn_clear_peek, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight
        )

        peek_layout.addWidget(self.thumb_label)

        self.meta_label = QLabel()
        self.meta_label.setObjectName("PeekMetaLabel")
        self.meta_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.meta_label.setFixedHeight(16)
        self.meta_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        peek_layout.addWidget(self.meta_label)

        # Primary CTA pinned at the bottom of ExplorerTray (decoupled from collapsible preview)
        self.btn_load = QPushButton("BEGIN RESTORATION")
        self.btn_load.setObjectName("LoadPreviewButton")
        self.btn_load.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_load.setEnabled(False)
        self.btn_load.setToolTip("Open the selected file in the workspace for restoration")
        self.btn_load.clicked.connect(self.load_selected_into_preview)

        self._clear_peek()

        tray_layout.addWidget(self._peek_card, 0)
        tray_layout.addWidget(self.btn_load, 0)
        layout.addWidget(tray, 1)

        saved_collapsed = str(self._settings.value("explorer/preview_collapsed", "false")).lower() == "true"
        self.set_preview_collapsed(saved_collapsed, persist=False)

        root_dir = self._resolve_default_dir(initial_dir)
        self.set_root_directory(root_dir, record_history=False)

    @staticmethod
    def _make_nav_btn(svg_name: str, fallback_text: str, tooltip: str) -> QPushButton:
        btn = QPushButton()
        btn.setProperty("class", "navBtn")
        btn.setFixedSize(28, 26)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(tooltip)
        svg_path = ASSETS_DIR / svg_name
        if svg_path.is_file():
            btn.setIcon(QIcon(str(svg_path)))
            btn.setIconSize(QSize(16, 16))
        else:
            btn.setText(fallback_text)
        return btn

    # --- Directory resolution & navigation ---

    def _resolve_default_dir(self, initial_dir: Optional[Path]) -> Path:
        if initial_dir is not None and Path(initial_dir).is_dir():
            return Path(initial_dir)
        saved = self._settings.value("explorer/last_dir", "", type=str)
        if saved and Path(saved).is_dir():
            return Path(saved)
        docs = self._documents_dir()
        if docs.is_dir():
            return docs
        return Path.home()

    @staticmethod
    def _documents_dir() -> Path:
        docs_str = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        if docs_str and Path(docs_str).is_dir():
            return Path(docs_str)
        fallback = Path.home() / "Documents"
        return fallback if fallback.is_dir() else Path.home()

    @staticmethod
    def _format_friendly_path(directory: Path) -> str:
        """Display standard Windows/macOS special folders cleanly while preserving full path in tooltips."""
        try:
            resolved = directory.resolve()
        except OSError:
            resolved = directory

        candidates: List[tuple[Path, str]] = []
        specials = (
            (QStandardPaths.StandardLocation.DocumentsLocation, "Documents"),
            (QStandardPaths.StandardLocation.DesktopLocation, "Desktop"),
            (QStandardPaths.StandardLocation.PicturesLocation, "Pictures"),
            (QStandardPaths.StandardLocation.DownloadLocation, "Downloads"),
        )
        for loc, label in specials:
            raw = QStandardPaths.writableLocation(loc)
            if raw:
                try:
                    candidates.append((Path(raw).resolve(), label))
                except OSError:
                    pass
        try:
            home = Path.home().resolve()
            candidates.append((home, home.name or str(home)))
        except OSError:
            pass

        # Longest prefix first so e.g. Documents beats User home folder
        candidates.sort(key=lambda item: len(str(item[0])), reverse=True)
        for base, label in candidates:
            if resolved == base:
                return label
            if base in resolved.parents:
                rel = resolved.relative_to(base)
                return str(Path(label) / rel)
        return str(resolved)

    def set_root_directory(
        self, directory: Path, record_history: bool = True, persist: bool = True
    ) -> None:
        resolved = Path(directory).resolve()
        if not resolved.is_dir():
            return
        if record_history and self._current_dir != resolved and self._current_dir.is_dir():
            self._history.append(self._current_dir)
        self._current_dir = resolved
        if persist:
            self._settings.setValue("explorer/last_dir", str(resolved))

        root_index = self.fs_model.setRootPath(str(resolved))
        self.tree.setRootIndex(root_index)
        self.tree.clearSelection()
        self._clear_peek()
        self.btn_back.setEnabled(len(self._history) > 0)
        has_parent = resolved.parent != resolved
        self.btn_up.setEnabled(has_parent)
        if has_parent:
            parent_label = resolved.parent.name or str(resolved.parent)
            self.btn_up.setToolTip(f'Up to "{parent_label}"')
        else:
            self.btn_up.setToolTip("Already at root folder")
        self.path_label.set_full_path(self._format_friendly_path(resolved), str(resolved))

    def go_back(self) -> None:
        while self._history:
            prev = self._history.pop()
            if prev.is_dir() and prev != self._current_dir:
                self.set_root_directory(prev, record_history=False)
                return
        self.btn_back.setEnabled(False)

    def go_up(self) -> None:
        parent = self._current_dir.parent
        if parent != self._current_dir and parent.is_dir():
            self.set_root_directory(parent, record_history=True)

    def go_documents(self) -> None:
        self.set_root_directory(self._documents_dir(), record_history=True)

    def current_directory(self) -> Path:
        return self._current_dir if self._current_dir.is_dir() else self._documents_dir()

    def choose_folder(self) -> None:
        current = str(self._current_dir) if self._current_dir.is_dir() else str(self._documents_dir())
        chosen = QFileDialog.getExistingDirectory(self, "Open Document Folder", current)
        if chosen:
            self.set_root_directory(Path(chosen), record_history=True)

    # --- Selection vs Intentional Load ---

    def set_document_loaded(self, loaded: bool) -> None:
        has_doc = bool(loaded)
        self.btn_collapse_panel.setEnabled(has_doc)
        self.btn_collapse_panel.setToolTip(
            "Collapse File Explorer to strip (Ctrl+B)"
            if has_doc
            else "Open a document before hiding File Explorer"
        )

    def is_panel_collapsed(self) -> bool:
        return self._panel_collapsed

    def set_panel_collapsed(self, collapsed: bool) -> None:
        state = bool(collapsed)
        self._panel_collapsed = state
        self._header.setVisible(not state)
        self._tray.setVisible(not state)
        self._collapsed_strip.setVisible(state)
        if state:
            self.setMinimumWidth(36)
            self.setMaximumWidth(36)
        else:
            self.setMinimumWidth(238)
            self.setMaximumWidth(16777215)
        self.updateGeometry()

    def toggle_preview_collapsed(self) -> None:
        self.set_preview_collapsed(not self._preview_collapsed, persist=True)

    def set_preview_collapsed(self, collapsed: bool, persist: bool = True) -> None:
        state = bool(collapsed)
        self._preview_collapsed = state
        self._peek_body.setVisible(not state)
        set_dynamic_property(self._peek_hdr, "collapsed", state)
        self._peek_card.updateGeometry()
        if self._peek_card.parentWidget() is not None and self._peek_card.parentWidget().layout() is not None:
            self._peek_card.parentWidget().layout().activate()

        icon = self._chev_right_icon if state else self._chev_down_icon
        if not icon.isNull():
            self.btn_toggle_preview.setIcon(icon)
            self.btn_toggle_preview.setIconSize(QSize(11, 11))
            self.btn_toggle_preview.setText("")
        else:
            self.btn_toggle_preview.setText("▸" if state else "▾")

        tip = (
            "Expand File Preview thumbnail"
            if state
            else "Collapse File Preview to show more files"
        )
        self._peek_hdr.setToolTip(tip)
        self.btn_toggle_preview.setToolTip(tip)

        if persist:
            self._settings.setValue("explorer/preview_collapsed", state)

        if not state and self._preview_dirty:
            self._preview_dirty = False
            if self._peeked_file:
                p = Path(self._peeked_file)
                if p.is_file():
                    self._update_thumbnail_preview(p)
        self.preview_collapse_changed.emit(state)

    def _is_active_index(self, index: QModelIndex) -> bool:
        if not index.isValid() or not self._active_file or self.fs_model.isDir(index):
            return False
        try:
            return str(Path(self.fs_model.filePath(index)).resolve()) == self._active_file
        except OSError:
            return False

    def eventFilter(self, obj, event: QEvent) -> bool:
        if obj is self.tree.viewport():
            etype = event.type()
            if etype in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonRelease,
                QEvent.Type.MouseButtonDblClick,
                QEvent.Type.MouseMove,
            ):
                idx = self.tree.indexAt(event.position().toPoint())
                if self._is_active_index(idx):
                    return True
            elif etype == QEvent.Type.ToolTip:
                idx = self.tree.indexAt(event.pos())
                if self._is_active_index(idx):
                    QToolTip.showText(
                        event.globalPos(),
                        "Currently open for editing — click ✕ beside the filename above to close first",
                        self.tree.viewport(),
                    )
                    return True
                QToolTip.hideText()
        elif obj is getattr(self, "_peek_hdr", None) and event.type() == QEvent.Type.MouseButtonRelease:
            if event.button() == Qt.MouseButton.LeftButton:
                self.toggle_preview_collapsed()
                return True
        elif obj is self.tree and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                cur = self.tree.currentIndex()
                if not self._is_active_index(cur):
                    self._on_index_activated(cur)
                return True
        return super().eventFilter(obj, event)

    def _on_selection_peek(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if not current.isValid():
            self._clear_peek()
            return
        if self._is_active_index(current):
            self.clear_preview()
            return
        path = Path(self.fs_model.filePath(current))
        if self.fs_model.isDir(current):
            self._peeked_file = ""
            self.thumb_label.set_file_path("")
            self.thumb_label.setPixmap(QPixmap())
            self.thumb_label.setText(f"Folder: {path.name}\n\nDouble-click to open")
            self.meta_label.setText("Folder")
            self.btn_load.setEnabled(False)
            self.btn_clear_peek.setVisible(True)
            return

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.is_file():
            self._clear_peek()
            return

        self._peeked_file = str(path)
        self.thumb_label.set_file_path(str(path))
        self.btn_load.setEnabled(True)
        self.btn_clear_peek.setVisible(True)
        if self._preview_collapsed:
            self._preview_dirty = True
        else:
            self._preview_dirty = False
            self._update_thumbnail_preview(path)

    def clear_preview(self) -> None:
        """Dismiss the staged Document Preview and clear file list selection."""
        self.tree.clearSelection()
        self.tree.selectionModel().setCurrentIndex(
            QModelIndex(), QItemSelectionModel.SelectionFlag.NoUpdate
        )
        self._clear_peek()

    def _clear_peek(self) -> None:
        self._peeked_file = ""
        self._preview_dirty = False
        self.thumb_label.set_file_path("")
        self.thumb_label.setText("")
        self.thumb_label.setPixmap(self._empty_quill_pixmap)
        self.meta_label.setText("Click a file above to preview")
        self.btn_load.setEnabled(False)
        self.btn_clear_peek.setVisible(False)

    def _update_thumbnail_preview(self, path: Path) -> None:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        orig_size = reader.size()

        ext_label = path.suffix.lstrip(".").upper()
        if ext_label == "JPEG":
            ext_label = "JPG"
        elif ext_label == "TIFF":
            ext_label = "TIF"

        size_bytes = path.stat().st_size if path.is_file() else 0
        size_mb = size_bytes / (1024.0 * 1024.0)
        size_str = f"{size_mb:.1f} MB" if size_mb >= 0.1 else f"{max(1, size_bytes // 1024)} KB"

        if orig_size.isValid() and orig_size.width() > 0 and orig_size.height() > 0:
            self.meta_label.setText(
                f"{ext_label}  •  {orig_size.width()}×{orig_size.height()} px  •  {size_str}"
            )
            max_w = max(140, self.thumb_label.width() - 12)
            max_h = max(90, self.thumb_label.height() - 10)
            scaled = orig_size.scaled(max_w, max_h, Qt.AspectRatioMode.KeepAspectRatio)
            reader.setScaledSize(scaled)
        else:
            self.meta_label.setText(f"{ext_label}  •  {size_str}")

        qimg = reader.read()
        if not qimg.isNull():
            self.thumb_label.setText("")
            self.thumb_label.setPixmap(QPixmap.fromImage(qimg))
        else:
            self.thumb_label.setPixmap(QPixmap())
            self.thumb_label.setText(path.name)

    def _on_index_activated(self, index: QModelIndex) -> None:
        if not index.isValid() or self._is_active_index(index):
            return
        target = Path(self.fs_model.filePath(index))
        if self.fs_model.isDir(index):
            self.set_root_directory(target, record_history=True)
            return
        if target.suffix.lower() in SUPPORTED_EXTENSIONS and target.is_file():
            self.file_selected.emit(str(target))

    def load_selected_into_preview(self) -> None:
        if self._peeked_file and Path(self._peeked_file).is_file():
            if self._active_file and str(Path(self._peeked_file).resolve()) == self._active_file:
                return
            self.file_selected.emit(self._peeked_file)

    def set_active_file(self, file_path: str | Path) -> None:
        """Mark the loaded document in the list (or clear mark when empty) and reset Document Preview."""
        if file_path:
            self._active_file = str(Path(file_path).resolve())
            self.clear_preview()
        else:
            self._active_file = ""
        self._delegate.set_active_path(self._active_file)
        self.tree.viewport().update()
