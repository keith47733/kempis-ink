"""Modal Manage Tonal Presets dialog for renaming and deleting saved presets."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from state import PresetManager
from widgets.common import make_panel_header


class ManagePresetsDialog(QDialog):
    """Calm modal dialog allowing users to inspect, rename, and delete tonal presets."""

    def __init__(
        self,
        presets: PresetManager,
        active_preset_name: str,
        app_icon: Optional[QIcon] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manage Tonal Presets")
        if app_icon is not None:
            self.setWindowIcon(app_icon)
        self.setModal(True)
        self.setMinimumSize(460, 340)
        self.resize(490, 360)

        self._presets = presets
        self._active_name = active_preset_name

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        root.addWidget(
            make_panel_header("MANAGE TONAL PRESETS", margins=(16, 10, 16, 10), fixed_height=None)
        )

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(16, 14, 16, 14)
        body_layout.setSpacing(10)

        hint = QLabel(
            "Rename or remove custom tonal presets. Default (Auto) and Last Used are managed automatically."
        )
        hint.setObjectName("MutedLabel")
        hint.setWordWrap(True)
        body_layout.addWidget(hint)

        mid_row = QHBoxLayout()
        mid_row.setSpacing(12)

        self.list_presets = QListWidget()
        self.list_presets.setObjectName("PresetListWidget")
        self.list_presets.currentItemChanged.connect(self._on_selection_changed)
        mid_row.addWidget(self.list_presets, 1)

        btn_col = QVBoxLayout()
        btn_col.setSpacing(8)
        self.btn_rename = QPushButton("Rename...")
        self.btn_rename.setMinimumWidth(96)
        self.btn_rename.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rename.clicked.connect(self._on_rename)

        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setMinimumWidth(96)
        self.btn_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete.clicked.connect(self._on_delete)

        btn_col.addWidget(self.btn_rename)
        btn_col.addWidget(self.btn_delete)
        btn_col.addStretch(1)
        mid_row.addLayout(btn_col)
        body_layout.addLayout(mid_row, 1)

        # Details strip for selected preset
        self.lbl_summary = QLabel("")
        self.lbl_summary.setObjectName("MutedLabel")
        self.lbl_summary.setWordWrap(True)
        body_layout.addWidget(self.lbl_summary)

        root.addWidget(body, 1)

        # Footer
        footer = QWidget()
        footer.setObjectName("ExportFooter")
        f_layout = QHBoxLayout(footer)
        f_layout.setContentsMargins(16, 10, 16, 12)
        f_layout.addStretch()
        self.btn_close = QPushButton("Close")
        self.btn_close.setObjectName("ExportButton")
        self.btn_close.setMinimumWidth(100)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.accept)
        f_layout.addWidget(self.btn_close)
        root.addWidget(footer)

        self._populate_list(select_name=self._active_name)

    def _populate_list(self, select_name: Optional[str] = None) -> None:
        self.list_presets.blockSignals(True)
        self.list_presets.clear()
        target_row = 0
        for idx, name in enumerate(self._presets.list_names()):
            display = f"{name}  (Built-in)" if self._presets.is_protected(name) else name
            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.list_presets.addItem(item)
            if name == select_name:
                target_row = idx
        self.list_presets.blockSignals(False)
        if self.list_presets.count() > 0:
            self.list_presets.setCurrentRow(target_row)
        self._on_selection_changed(self.list_presets.currentItem(), None)

    def _selected_preset_name(self) -> str:
        item = self.list_presets.currentItem()
        if item is None:
            return ""
        return str(item.data(Qt.ItemDataRole.UserRole) or "")

    def _on_selection_changed(self, current: Optional[QListWidgetItem], _prev) -> None:
        if current is None:
            self.btn_rename.setEnabled(False)
            self.btn_delete.setEnabled(False)
            self.lbl_summary.setText("")
            return
        name = str(current.data(Qt.ItemDataRole.UserRole) or "")
        protected = self._presets.is_protected(name)
        self.btn_rename.setEnabled(not protected)
        self.btn_delete.setEnabled(not protected)

        tonal = self._presets.get_preset(name)
        pts = tonal.curve_points
        darken = int(round(min(1.0, max(0.0, pts[0][0] * 2.0)) * 100)) if pts else 0
        lighten = int(round(min(1.0, max(0.0, (1.0 - pts[-1][0]) * 2.0)) * 100)) if pts else 0
        even_pct = int(round(tonal.flatten_strength * 100)) if tonal.flatten_illumination else 0
        self.lbl_summary.setText(
            f"Even Paper Tone {even_pct}%  •  Lighten Paper {lighten}%  •  Darken Text {darken}%  •  Sharpen Ink {tonal.clarity}%"
        )

    def _on_rename(self) -> None:
        old_name = self._selected_preset_name()
        if not old_name or self._presets.is_protected(old_name):
            return
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Tonal Preset",
            f"New name for '{old_name}':",
            text=old_name,
        )
        if not ok:
            return
        try:
            saved_name = self._presets.rename_preset(old_name, new_name)
        except ValueError as exc:
            QMessageBox.warning(self, "Cannot Rename Preset", str(exc))
            return
        if self._active_name == old_name:
            self._active_name = saved_name
        self._populate_list(select_name=saved_name)

    def _on_delete(self) -> None:
        name = self._selected_preset_name()
        if not name or self._presets.is_protected(name):
            return
        ans = QMessageBox.question(
            self,
            "Delete Tonal Preset",
            f"Delete preset '{name}' permanently?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        if self._presets.delete_preset(name):
            if self._active_name == name:
                self._active_name = PresetManager.DEFAULT_PRESET_NAME
            self._populate_list(select_name=self._active_name)

    def resulting_active_name(self) -> str:
        return self._active_name
