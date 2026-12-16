"""Darkroom Export Settings dialog with quality presets (Archival, High, Sharing) & output path."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from pipeline import EXPORT_PRESETS
from widgets.common import make_divider, make_panel_header, make_ui_card


class KempisInkExportDialog(QDialog):
    """Modal Export Settings dialog selecting Quality Preset, File Name, and Destination Folder."""

    def __init__(
        self,
        default_dir: Path,
        default_stem: str,
        has_highlights: bool = False,
        include_highlights: bool = True,
        output_dims: Optional[Tuple[int, int]] = None,
        app_icon: Optional[QIcon] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Restored Document")
        if app_icon is not None:
            self.setWindowIcon(app_icon)
        self.setModal(True)
        self.setMinimumWidth(470)
        self.resize(500, 380 if has_highlights else 345)

        self._output_dir = Path(default_dir) if default_dir else Path.home()
        self._preset_key = "archival"
        self._has_highlights = bool(has_highlights)
        self._include_highlights = bool(include_highlights)
        self._output_dims: Optional[Tuple[int, int]] = (
            (int(output_dims[0]), int(output_dims[1])) if output_dims is not None else None
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        root.addWidget(
            make_panel_header("EXPORT SETTINGS", margins=(16, 10, 16, 10), fixed_height=None)
        )

        body = QWidget()
        body.setObjectName("ToolsTray")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(12, 12, 12, 12)
        body_layout.setSpacing(10)

        # --- Card 1: QUALITY PRESET ---
        preset_card, pc_layout = make_ui_card(
            "QUALITY PRESET",
            header_margins=(12, 7, 12, 7),
            body_margins=(12, 10, 12, 12),
            body_spacing=8,
        )

        self._preset_group = QButtonGroup(self)
        self._preset_group.setExclusive(True)
        self.preset_radios: Dict[str, QRadioButton] = {}
        self.preset_desc_labels: Dict[str, QLabel] = {}

        for key in ("archival", "high", "sharing"):
            meta = EXPORT_PRESETS[key]
            row_col = QVBoxLayout()
            row_col.setSpacing(2)
            rb = QRadioButton(str(meta["label"]))
            rb.setObjectName("ExportPresetRadio")
            self._preset_group.addButton(rb)
            row_col.addWidget(rb)

            dims = self._preset_dimensions(key)
            desc_text = (
                f"{dims[0]} × {dims[1]} px  •  {meta['description']}"
                if dims is not None
                else str(meta["description"])
            )
            desc = QLabel(desc_text)
            desc.setObjectName("ExportPresetDesc")
            row_col.addWidget(desc)
            pc_layout.addLayout(row_col)
            self.preset_radios[key] = rb
            self.preset_desc_labels[key] = desc

        self.preset_radios[self._preset_key].setChecked(True)
        for key, rb in self.preset_radios.items():
            rb.toggled.connect(lambda checked, k=key: checked and self._set_preset(k))

        if self._has_highlights:
            pc_layout.addWidget(make_divider())
            self.cb_include_highlights = QCheckBox("Include Highlights (Colour)")
            self.cb_include_highlights.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self.cb_include_highlights.setChecked(self._include_highlights)
            self.cb_include_highlights.setToolTip(
                "Include translucent colour highlights in the exported file (uncheck for clean black & white)"
            )
            self.cb_include_highlights.toggled.connect(self._on_include_hl_toggled)
            pc_layout.addWidget(self.cb_include_highlights)

        body_layout.addWidget(preset_card)

        # --- Card 2: SAVE LOCATION & FILE NAME ---
        dest_card, dest_layout = make_ui_card(
            "SAVE LOCATION & FILE NAME",
            header_margins=(12, 7, 12, 7),
            body_margins=(12, 10, 12, 12),
            body_spacing=8,
        )

        name_row = QHBoxLayout()
        name_row.setSpacing(8)
        name_lbl = QLabel("Base Name:")
        name_lbl.setFixedWidth(78)
        self.edit_stem = QLineEdit(default_stem or "kempisink_export")
        self.edit_stem.setPlaceholderText("Enter file name...")
        self.edit_stem.textChanged.connect(self._update_output_summary)
        name_row.addWidget(name_lbl)
        name_row.addWidget(self.edit_stem, 1)
        dest_layout.addLayout(name_row)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(8)
        folder_lbl = QLabel("Folder:")
        folder_lbl.setFixedWidth(78)
        self.edit_dir = QLineEdit(str(self._output_dir))
        self.edit_dir.setReadOnly(True)
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse.clicked.connect(self._browse_folder)
        folder_row.addWidget(folder_lbl)
        folder_row.addWidget(self.edit_dir, 1)
        folder_row.addWidget(self.btn_browse)
        dest_layout.addLayout(folder_row)

        self.lbl_output_files = QLabel("")
        self.lbl_output_files.setObjectName("MutedLabel")
        self.lbl_output_files.setWordWrap(True)
        dest_layout.addWidget(self.lbl_output_files)

        body_layout.addWidget(dest_card)

        body_layout.addStretch(1)
        root.addWidget(body, 1)

        # Bottom action footer
        footer = QWidget()
        footer.setObjectName("ExportFooter")
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(16, 10, 16, 12)
        f_layout.setSpacing(8)
        f_layout.addStretch()

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setMinimumWidth(84)
        self.btn_cancel.clicked.connect(self.reject)

        self.btn_confirm_export = QPushButton("Export")
        self.btn_confirm_export.setObjectName("ExportButton")
        self.btn_confirm_export.setMinimumWidth(130)
        self.btn_confirm_export.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_confirm_export.clicked.connect(self.accept)

        f_layout.addWidget(self.btn_cancel)
        f_layout.addWidget(self.btn_confirm_export)
        root.addWidget(footer)

        self._update_output_summary()

    def _preset_dimensions(self, key: str) -> Optional[Tuple[int, int]]:
        if self._output_dims is None:
            return None
        w, h = self._output_dims
        scale = float(EXPORT_PRESETS[key]["scale"])
        if scale < 0.999:
            return max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        return int(w), int(h)

    def _set_preset(self, key: str) -> None:
        self._preset_key = key
        self._update_output_summary()

    def _browse_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Export Destination Folder", str(self._output_dir)
        )
        if chosen:
            self._output_dir = Path(chosen)
            self.edit_dir.setText(str(self._output_dir))

    def _on_include_hl_toggled(self, checked: bool) -> None:
        self._include_highlights = bool(checked)
        self._update_output_summary()

    def _update_output_summary(self) -> None:
        stem = self.base_stem()
        ext = str(EXPORT_PRESETS[self._preset_key]["ext"])
        hl_note = ""
        if self._has_highlights:
            hl_note = "  •  Colour highlights" if self._include_highlights else "  •  Black & white"
        self.lbl_output_files.setText(f"Output:  {stem}_restored.{ext}{hl_note}")

    def selected_dir(self) -> Path:
        return self._output_dir

    def base_stem(self) -> str:
        return self.edit_stem.text().strip() or "kempisink_export"

    def selected_preset_key(self) -> str:
        return self._preset_key

    def include_highlights(self) -> bool:
        return self._include_highlights
