"""Automated verification & visual benchmark script for Kempis Ink."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(
    os.environ.get("KEMPIS_TEST_OUT") or (Path(tempfile.gettempdir()) / "kempisink_verify")
)
ARTIFACTS.mkdir(parents=True, exist_ok=True)
SCRATCH = ARTIFACTS / "scratch"
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from PySide6.QtCore import QEvent, QFileInfo, QPoint, QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QKeyEvent, QMouseEvent, QPageLayout
from PySide6.QtTest import QTest

from main import AboutKempisInkDialog, create_application
from pipeline import (
    PipelineEngine,
    apply_deskew_and_perspective,
    apply_highlight_strokes,
    apply_inpaint_strokes,
    auto_detect_half_page_crop,
    detect_spine_x,
)
from state import (
    DEFAULT_PERSPECTIVE_QUAD,
    PANEL_IDS,
    TOOL_STEP_DEFS,
    PageState,
    PresetManager,
    ProjectState,
)
from widgets.export_dialog import KempisInkExportDialog
from widgets.manage_presets_dialog import ManagePresetsDialog
from widgets.print_dialog import KempisInkPrintDialog, compute_print_placement


def main() -> None:
    app, window = create_application(["main.py"])
    shutil.rmtree(SCRATCH / "app_presets", ignore_errors=True)
    window.presets = PresetManager(SCRATCH / "app_presets")
    window._refresh_preset_ui()
    window.show()
    app.processEvents()

    # 1. Verify SVG icons render cleanly
    icon = QIcon(str(ROOT / "assets" / "kempis_icon.svg"))
    pm = icon.pixmap(QSize(256, 256))
    assert not pm.isNull() and pm.width() == 256
    pm.save(str(ARTIFACTS / "kempis_icon_render.png"))

    reset_icon = QIcon(str(ROOT / "assets" / "reset_tool.svg"))
    assert not reset_icon.pixmap(QSize(32, 32)).isNull()
    print("[PASS] Stained-glass SVG icon & subtle tool reset icon rendered")

    # 2. Verify About dialog
    about = AboutKempisInkDialog(icon, window)
    about.show()
    app.processEvents()
    about.grab().save(str(ARTIFACTS / "kempis_about_dialog.png"))
    about.close()
    print("[PASS] About dialog rendered")

    # 3. Verify empty state lock, embedded top bar brand corner, & Ink Usage readout
    marriage_path = ROOT / "test-scans" / "george and elizabeth marriage ORIG.jpg"
    banns_path = ROOT / "test-scans" / "george and elizabeth banns ORIG.jpeg"
    assert marriage_path.is_file() and banns_path.is_file(), "Missing test-scans files"

    window.explorer.set_root_directory(ROOT / "test-scans", record_history=False, persist=False)
    QTest.qWait(80)
    app.processEvents()
    assert window.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is not None
    assert not window._menu_doc_chip.isVisible()
    assert window.canvas.preview_title.text() == "EDIT DOCUMENT"
    assert not hasattr(window.canvas, "doc_name_label")
    assert not hasattr(window.canvas, "btn_close_doc")
    assert window.canvas.btn_toggle_highlights.isVisible() and not window.canvas.btn_toggle_highlights.isEnabled()
    assert window.canvas.btn_toggle_highlights.text() == ""
    assert window.canvas.btn_toggle_highlights.size() == QSize(26, 26)
    assert window.canvas.btn_hold_preview.isVisible() and not window.canvas.btn_hold_preview.isEnabled()
    assert "Hold Backspace" in window.canvas.btn_hold_preview.toolTip()
    assert not hasattr(window.canvas, "btn_done")
    assert window.canvas.btn_fit.isVisible() and not window.canvas.btn_fit.isEnabled()
    assert window.canvas.btn_actual.isVisible() and not window.canvas.btn_actual.isEnabled()
    assert all(sec.done_btn.text() == "Done" for sec in window.inspector.sections.values())
    assert window.inspector._preview_hdr_lbl.text() == "VIEW"
    assert tuple(window.inspector.sections.keys()) == PANEL_IDS
    assert tuple(window._tool_actions.keys()) == PANEL_IDS
    assert tuple(window.inspector._overview_labels.keys()) == PANEL_IDS
    for pid, step_lbl, _shortcut in TOOL_STEP_DEFS:
        assert window.inspector.rail_rows[pid].title_btn.text() == step_lbl
        assert window.inspector.sections[pid]._title == step_lbl
        assert window._tool_actions[pid].text() == step_lbl
    assert not hasattr(window.inspector, "cb_auto_border")
    assert not hasattr(window.inspector, "bar_ink_usage")
    assert not window.explorer.path_label._full_text.startswith(str(Path.home()))
    assert not window.explorer.tree.alternatingRowColors()
    assert not window.explorer._icon_provider._folder_icon.isNull()
    assert window.explorer.folder_btn.width() >= window.explorer.folder_btn.fontMetrics().horizontalAdvance("Open Folder...") + 12, (
        f"Open Folder... button too narrow: {window.explorer.folder_btn.width()}"
    )
    assert not window.inspector.btn_before_after.isEnabled()
    assert not window.inspector.btn_before_after.isChecked()
    assert not bool(window.inspector._preview_row.property("active"))
    assert window.explorer._icon_provider.icon(QFileInfo(str(marriage_path))).isNull()
    assert (
        window.explorer.btn_load.mapTo(window.explorer, QPoint(0, 0)).y()
        + window.explorer.btn_load.height()
        >= window.explorer.height() - 12
    ), "BEGIN RESTORATION must be anchored at bottom of ExplorerPanel"
    assert window.canvas.hint_label.text() == "Wheel: Zoom  •  Drag: Pan"
    assert window.inspector.lbl_ink_title.text() == "Est. Ink:"
    assert window.inspector.lbl_ink_pct.text() == "--"
    assert not window.inspector.output_footer.isEnabled()
    assert window.explorer.meta_label.text() == "Click a file above to preview"

    # Peek marriage file in Explorer and verify thumbnail double-click / drag tooltip
    idx_marriage = window.explorer.fs_model.index(str(marriage_path))
    window.explorer.tree.setCurrentIndex(idx_marriage)
    app.processEvents()
    assert window.explorer.thumb_label._file_path == str(marriage_path)
    assert "Double-click or drag" in window.explorer.thumb_label.toolTip()
    window.explorer.thumb_label.mouseDoubleClickEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            QPointF(20.0, 20.0),
            window.explorer.thumb_label.mapToGlobal(QPoint(20, 20)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    app.processEvents()
    assert Path(window.state.source_file).resolve() == marriage_path.resolve()
    assert window._menu_doc_chip.isVisible() and window._menu_close_btn.isVisible()
    window._menu_close_btn.click()
    window.explorer.clear_preview()
    app.processEvents()
    assert not window.state.source_file and not window._menu_doc_chip.isVisible()
    window.grab().save(str(ARTIFACTS / "kempis_ui_empty_preview.png"))

    # 4. Verify Default (Auto) startup, 0px default margin, blank/✓/Default badges, Done button, & Backspace
    window.load_scan(marriage_path)
    window._render_preview_now()
    app.processEvents()
    gv = window.canvas.graphics_view
    assert window._menu_doc_chip.isVisible() and marriage_path.name in window._menu_doc_label.text()
    long_name = "1819 - george showler and elizabeth prunsier - marriage banns (st luke church of ireland).jpeg"
    window._set_menu_doc_name(long_name)
    app.processEvents()
    chip_cap = min(460, max(240, int(window.menuBar().width() * 0.32)))
    assert window._menu_doc_chip.width() <= chip_cap, (
        f"Menu chip exceeded cap: {window._menu_doc_chip.width()} > {chip_cap}"
    )
    chip_text = window._menu_doc_label.text()
    assert ("\u2026" in chip_text or "..." in chip_text) and chip_text.endswith(".jpeg"), (
        f"Expected middle ellipsis on long filename, got: {chip_text!r}"
    )
    assert window._menu_doc_chip.toolTip() == long_name
    window._set_menu_doc_name(marriage_path.name)
    app.processEvents()
    assert window.state.preset_name == PresetManager.DEFAULT_PRESET_NAME
    assert window.state.page.margin_px == 0
    assert window.inspector.sections["rotate"].status_lbl.text() == ""
    assert window.inspector.sections["deskew"].status_lbl.text() == ""
    assert window.inspector.sections["crop"].status_lbl.text() == ""
    assert window.inspector.sections["margins"].status_lbl.text() == ""
    assert window.inspector.sections["light"].status_lbl.text() == "Default"
    assert window.inspector.sections["touchup"].status_lbl.text() == ""
    assert abs(gv._wipe_x - 0.10) < 1e-3, f"Expected initial wipe at 10%, got {gv._wipe_x}"
    assert [pid for pid, sec in window.inspector.sections.items() if sec._expanded] == []
    assert window.inspector.btn_before_after.isChecked()

    # Verify Option 3 Workflow Rail landmarks (LAYOUT & CLEANUP) never shift vertically across tool switches
    layout_y0 = window.inspector._layout_card.mapTo(window, QPoint(0, 0)).y()
    cleanup_y0 = window.inspector._cleanup_card.mapTo(window, QPoint(0, 0)).y()
    for pid in ("rotate", "deskew", "light", "touchup"):
        window.inspector.expand_section(pid, emit=True)
        app.processEvents()
        assert window.inspector._layout_card.mapTo(window, QPoint(0, 0)).y() == layout_y0, (
            f"LAYOUT rail card moved when opening {pid}"
        )
        assert window.inspector._cleanup_card.mapTo(window, QPoint(0, 0)).y() == cleanup_y0, (
            f"CLEANUP rail card moved when opening {pid}"
        )
    window.inspector.collapse_all(emit=True)
    app.processEvents()

    # Dragging wipe to 0.70, opening tool, and clicking card footer Done returns to 0.10 wipe
    gv._wipe_x = 0.70
    window.inspector.expand_section("rotate", emit=True)
    app.processEvents()
    assert window.inspector.sections["rotate"].done_btn.isVisible()
    assert window.canvas.rotate_bar.isVisible()
    assert window.canvas.btn_fit.isEnabled() and window.canvas.btn_actual.isEnabled()
    window.inspector.sections["rotate"].done_btn.click()
    app.processEvents()
    assert window.inspector.active_panel() == ""
    assert not window.canvas.rotate_bar.isVisible()
    assert abs(gv._wipe_x - 0.10) < 1e-3, "Clicking Done must return to wipe view at 10%"

    # Test 3. Margins Default (20 px) button -> ✓ badge, and in-place header Reset -> 0 px without switching tool
    window.inspector.expand_section("margins", emit=True)
    app.processEvents()
    window.inspector.btn_margin_default.click()
    app.processEvents()
    assert window.state.page.margin_px == 20
    assert window.inspector.sections["margins"].status_lbl.text() == "✓"
    window.grab().save(str(ARTIFACTS / "kempis_ui_margins.png"))
    window.inspector.expand_section("light", emit=True)
    app.processEvents()
    window.inspector.sections["margins"].reset_btn.click()
    app.processEvents()
    assert window.state.page.margin_px == 0
    assert window.inspector.sections["margins"].status_lbl.text() == ""
    assert window.inspector.active_panel() == "light", "Header reset must not switch away from current tool"
    window.inspector.collapse_all(emit=True)

    bs_press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)
    bs_rel = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Backspace, Qt.KeyboardModifier.NoModifier)
    app.sendEvent(window, bs_press)
    assert gv._flash_original is True
    app.sendEvent(window, bs_rel)
    assert gv._flash_original is False

    window.inspector.expand_section("rotate", emit=True)
    app.processEvents()
    grid_cb = window.inspector.cb_rotate_grid
    grid_cb.setFocus()
    app.sendEvent(grid_cb, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " "))
    app.sendEvent(grid_cb, QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " "))
    assert grid_cb.isChecked() is False
    assert window.inspector.cb_deskew_grid.isChecked() is False
    grid_cb.setChecked(True)
    window.inspector.collapse_all(emit=True)
    print("[PASS] 10% wipe reset, Default (Auto) startup & Backspace/Space shortcuts verified")

    # 5. Verify plain Left-Drag Pan across tools + dynamic Touch-Up hint
    gv.set_zoom_100()
    app.processEvents()
    h_start = gv.horizontalScrollBar().value()
    p0 = QPointF(220.0, 220.0)
    p1 = QPointF(160.0, 190.0)
    gv.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            p0,
            gv.viewport().mapToGlobal(p0.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert gv._pan_active is True, "Plain Left-Drag on non-control area must pan"
    gv.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove,
            p1,
            gv.viewport().mapToGlobal(p1.toPoint()),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    gv.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            p1,
            gv.viewport().mapToGlobal(p1.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert gv.horizontalScrollBar().value() != h_start
    gv.fit_to_window()

    window.inspector.expand_section("touchup", emit=True)
    app.processEvents()
    assert window.canvas.hint_label.text() == "Wheel: Zoom  •  Ctrl+Wheel: Brush  •  Middle or Shift+Drag: Pan"
    window.inspector.collapse_all(emit=True)
    assert window.canvas.hint_label.text() == "Wheel: Zoom  •  Drag: Pan"
    print("[PASS] Plain Left-Drag Pan & Touch-Up dynamic hint verified")

    # 6. Verify Est. Extra Ink (> 100% usage) displays cleanly
    raw_test = np.full((100, 100), 220, dtype=np.uint8)
    dark_test = np.full((100, 100), 150, dtype=np.uint8)
    over_pct = PipelineEngine.estimate_ink_usage(float(np.sum(255.0 - raw_test)), dark_test)
    assert over_pct > 200
    window.inspector.set_ink_usage(over_pct)
    assert window.inspector.lbl_ink_title.text() == "Est. Extra Ink:"
    assert window.inspector.lbl_ink_pct.text() == f"{over_pct - 100}%"
    assert window.inspector.lbl_ink_pct.property("increased") is True

    # 7. Verify automatic 'Last Used' preset
    window._on_curve_points_changed([[0.28, 0.0], [0.66, 1.0]])
    window._on_sharpen_ink_changed(46)
    window.load_scan(banns_path)
    window._render_preview_now()
    app.processEvents()
    assert window.state.preset_name == PresetManager.DEFAULT_PRESET_NAME
    assert PresetManager.LAST_USED_PRESET_NAME in window.presets.list_names()
    manage_dlg = ManagePresetsDialog(
        window.presets, PresetManager.LAST_USED_PRESET_NAME, app_icon=icon, parent=window
    )
    manage_dlg.show()
    app.processEvents()
    assert not manage_dlg.btn_rename.isEnabled() and not manage_dlg.btn_delete.isEnabled()
    manage_dlg.grab().save(str(ARTIFACTS / "kempis_manage_presets_dialog.png"))
    manage_dlg.close()

    # Reload Marriage scan freshly
    window._session_states.clear()
    window.load_scan(marriage_path)
    window._on_preset_selected("Sepia Parish Register")
    window._render_preview_now()
    app.processEvents()
    window.grab().save(str(ARTIFACTS / "kempis_ui_collapsed_wipe.png"))

    # 8. Verify 1. Rotate (in-canvas Rotate bar + 90° L/R buttons, static grid) and 2. Deskew (warping corners)
    window.inspector.expand_section("rotate", emit=True)
    window._render_preview_now()
    app.processEvents()
    assert window.canvas.rotate_bar.isVisible()
    assert hasattr(window.canvas, "btn_rot_left") and hasattr(window.canvas, "btn_rot_right")
    assert hasattr(window.canvas, "dial_deskew") and not hasattr(window.inspector, "spin_deskew")
    assert not hasattr(gv, "_rotate_bar_geometry")
    fh_orig, fw_orig = window.engine.full_bgr.shape[:2]
    assert f"{fw_orig} × {fh_orig} px" in window.canvas.dim_label.text()
    assert "@ 300 PPI" in window.canvas.dim_label.text()

    # Fine rotation dial drag + double-click reset inside 1. Rotate
    dial = window.canvas.dial_deskew
    c_pt = QPointF(dial.width() * 0.5, dial.height() * 0.5)
    l_pt = QPointF(c_pt.x() - 16.0, c_pt.y())
    dial.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, c_pt, dial.mapToGlobal(c_pt.toPoint()), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    dial.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, l_pt, dial.mapToGlobal(l_pt.toPoint()), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    dial.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, l_pt, dial.mapToGlobal(l_pt.toPoint()), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    window._render_preview_now()
    app.processEvents()
    assert window.state.page.deskew_angle < -1.0
    assert window.state.page.deskew_angle == float(dial.value())
    dial.mouseDoubleClickEvent(QMouseEvent(QEvent.Type.MouseButtonDblClick, c_pt, dial.mapToGlobal(c_pt.toPoint()), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert abs(window.state.page.deskew_angle) < 1e-4, "Double-click on rotate dial must reset to 0°"
    # Re-apply a crisp -1.5° tilt for the Deskew screenshot
    dial.setValue(-1.5)
    dial.angle_changed.emit(-1.5)
    window._render_preview_now()
    app.processEvents()
    assert window.inspector.sections["rotate"].status_lbl.text() == "✓"
    window.grab().save(str(ARTIFACTS / "kempis_ui_rotate.png"))

    # Switch to 2. Deskew: canvas rotate bar hides, 4 corner pins + warping grid appear
    window.inspector.expand_section("deskew", emit=True)
    window._render_preview_now()
    app.processEvents()
    assert not window.canvas.rotate_bar.isVisible()

    # Move corner pins and test double-click reset on pin 0
    skewed_inner_quad = [[0.20, 0.18], [0.84, 0.19], [0.81, 0.86], [0.16, 0.84]]
    window._on_perspective_changed(skewed_inner_quad)
    window._render_preview_now()
    app.processEvents()
    pin0_vp = gv._norm_to_vp(*skewed_inner_quad[0])
    gv.mouseDoubleClickEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            pin0_vp,
            gv.viewport().mapToGlobal(pin0_vp.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert window.state.page.perspective_quad[0] == DEFAULT_PERSPECTIVE_QUAD[0], "Double-click must reset corner pin"

    # Re-apply skewed quad + crop to capture dashed purple outline in Deskew & verify ✓ badge
    window._on_perspective_changed(skewed_inner_quad)
    window._on_crop_changed([0.12, 0.10, 0.88, 0.90])
    window._render_preview_now()
    app.processEvents()
    assert window.inspector.sections["deskew"].status_lbl.text() == "✓"
    assert window.inspector.sections["crop"].status_lbl.text() == "✓"
    window.grab().save(str(ARTIFACTS / "kempis_ui_deskew.png"))

    # Returning to 1. Rotate keeps Deskew perspective warp active on screen
    window.inspector.expand_section("rotate", emit=True)
    window._render_preview_now()
    app.processEvents()
    assert window.canvas.rotate_bar.isVisible()

    # Hold Preview check
    window._on_hold_preview_changed(True)
    app.processEvents()
    window.grab().save(str(ARTIFACTS / "kempis_ui_hold_preview.png"))
    window._on_hold_preview_changed(False)
    app.processEvents()

    # 90° Right & Left buttons in 1. Rotate canvas bar (updating live dimensions too)
    window._on_reset_rotate()
    window._on_reset_corners()
    window._on_reset_crop()
    window._render_preview_now()
    app.processEvents()
    h_before, w_before = gv._doc_item.image_size()
    window.canvas.btn_rot_right.click()
    window._render_preview_now()
    app.processEvents()
    h_rot, w_rot = gv._doc_item.image_size()
    assert (w_rot > h_rot) != (w_before > h_before)
    assert f"{fh_orig} × {fw_orig} px" in window.canvas.dim_label.text()
    window.canvas.btn_rot_left.click()
    window._render_preview_now()
    app.processEvents()
    assert window.state.page.rotate_quadrants == 0
    assert f"{fw_orig} × {fh_orig} px" in window.canvas.dim_label.text()
    window.inspector.sections["deskew"].reset_btn.click()
    window.inspector.sections["rotate"].reset_btn.click()
    print("[PASS] 1. Rotate (in-canvas bar) & 2. Deskew (corners, purple crop box, live 300 PPI dimensions) verified")

    # 9. Verify simplified 2. Crop, live Ink Usage & live 300 PPI dimensions while editing
    assert not hasattr(window.inspector, "btn_auto_crop")
    assert not hasattr(window.inspector, "crop_readout")
    assert not hasattr(window.inspector, "btn_reset_crop")

    window.inspector.expand_section("crop", emit=True)
    window._on_crop_changed([0.12, 0.10, 0.88, 0.90])
    window._render_preview_now()
    app.processEvents()
    saved_cropped = 100 - int(window.inspector._last_ink_usage_pct or 100)
    window._on_crop_changed([0.25, 0.25, 0.75, 0.75])
    app.processEvents()
    saved_tighter = 100 - int(window.inspector._last_ink_usage_pct or 100)
    assert saved_tighter > saved_cropped, (
        f"Expected live Ink Savings increase on tighter crop ({saved_tighter}% vs {saved_cropped}%)"
    )
    exp_dims = window.engine.estimate_output_dimensions(window.state)
    assert exp_dims == (int(round(0.75 * fw_orig)) - int(round(0.25 * fw_orig)), int(round(0.75 * fh_orig)) - int(round(0.25 * fh_orig)))
    assert f"{exp_dims[0]} × {exp_dims[1]} px" in window.canvas.dim_label.text()
    window._on_margin_changed(40)
    app.processEvents()
    assert f"{exp_dims[0] + 80} × {exp_dims[1] + 80} px" in window.canvas.dim_label.text()
    window._on_reset_margins()
    app.processEvents()
    window.grab().save(str(ARTIFACTS / "kempis_ui_crop.png"))

    # Click floating Reset Crop pill on Preview canvas
    rc_pt = gv._crop_reset_pill_rect().center()
    gv.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, rc_pt, gv.viewport().mapToGlobal(rc_pt.toPoint()), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    gv.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, rc_pt, gv.viewport().mapToGlobal(rc_pt.toPoint()), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    app.processEvents()
    assert window.state.page.crop_box == [0.0, 0.0, 1.0, 1.0], "Floating Reset Crop pill must reset crop"

    # Aspect Ratio presets (Square 1:1, Letter 8.5:11 + Landscape flip, locked corner/edge drags)
    sq_idx = window.inspector.combo_crop_aspect.findData("square")
    assert sq_idx >= 0
    window.inspector.combo_crop_aspect.setCurrentIndex(sq_idx)
    app.processEvents()
    assert not window.inspector.btn_flip_crop_aspect.isEnabled()
    lw, lh = gv._doc_item.image_size()
    x0, y0, x1, y1 = window.state.page.crop_box
    px_ratio_sq = ((x1 - x0) * lw) / max(1.0, (y1 - y0) * lh)
    assert abs(px_ratio_sq - 1.0) < 0.015, f"Square crop must yield 1:1 pixels, got {px_ratio_sq}"

    lt_idx = window.inspector.combo_crop_aspect.findData("letter")
    window.inspector.combo_crop_aspect.setCurrentIndex(lt_idx)
    app.processEvents()
    assert window.inspector.btn_flip_crop_aspect.isEnabled()
    window.inspector.btn_flip_crop_aspect.click()
    app.processEvents()
    assert window.state.page.crop_aspect_landscape is True
    assert window.inspector.combo_crop_aspect.currentText() == "Letter (11:8.5)"
    x0, y0, x1, y1 = window.state.page.crop_box
    px_ratio_lt = ((x1 - x0) * lw) / max(1.0, (y1 - y0) * lh)
    assert abs(px_ratio_lt - (11.0 / 8.5)) < 0.02, f"Landscape Letter expected ~1.294, got {px_ratio_lt}"

    # Dragging bottom-right crop corner handle keeps 11:8.5 ratio locked
    gv._drag_kind = "crop"
    gv._drag_target = "br"
    br_vp = gv._norm_to_vp(x0 + 0.45, y0 + 0.55)
    gv.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove,
            br_vp,
            gv.viewport().mapToGlobal(br_vp.toPoint()),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    app.processEvents()
    gv._drag_kind = None
    gv._drag_target = None
    nx0, ny0, nx1, ny1 = window.state.page.crop_box
    px_ratio_drag = ((nx1 - nx0) * lw) / max(1.0, (ny1 - ny0) * lh)
    assert abs(px_ratio_drag - (11.0 / 8.5)) < 0.02, f"Dragged ratio drifted: {px_ratio_drag}"
    window._on_reset_crop()
    assert window.state.page.crop_aspect == "free" and not window.state.page.crop_aspect_landscape
    app.processEvents()

    # Clicking the Tool Rail row switches directly from Crop to 4. Adjust Paper & Ink
    light_rail = window.inspector.rail_rows["light"]
    assert light_rail.isVisible()
    b_pos = light_rail.rect().center()
    app.sendEvent(
        light_rail,
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(b_pos),
            light_rail.mapToGlobal(b_pos),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    app.processEvents()
    assert window.inspector.active_panel() == "light", "Clicking Tool Rail row must open tool"
    assert window.inspector.sections["light"]._title == "5. Paper / Ink"
    assert not window.inspector.curve_frame.isVisible(), "Tone Curve must be hidden by default"

    # Test 4 sliders & per-slider reset buttons + 2-way sync with Tone Curve & Edited* badge
    window._on_lighten_paper_changed(50)  # WP = 0.75
    window._on_darken_text_changed(30)    # BP = 0.15
    window._render_preview_now()
    app.processEvents()
    assert window.inspector.sections["light"].status_lbl.text() == "Edited*"
    assert abs(window.state.shared_tonal.curve_points[-1][0] - 0.75) < 1e-3
    assert abs(window.state.shared_tonal.curve_points[0][0] - 0.15) < 1e-3
    window.grab().save(str(ARTIFACTS / "kempis_ui_light_wipe.png"))

    window.inspector.btn_toggle_curve.setChecked(True)
    window._render_preview_now()
    QTest.qWait(260)
    app.processEvents()
    assert window.inspector.curve_frame.isVisible()
    window.grab().save(str(ARTIFACTS / "kempis_ui_light_curve.png"))

    window.inspector.btn_reset_lighten.click()
    window.inspector.btn_reset_darken.click()
    assert window.inspector.slider_lighten_paper.value() == 28
    assert window.inspector.slider_darken_text.value() == 20
    window.inspector.btn_toggle_curve.setChecked(False)
    window._on_preset_selected("Sepia Parish Register")

    # Spine-valley Left/Right quick crop test
    synth_spread = np.full((600, 900), 235, dtype=np.uint8)
    synth_spread[:24, :] = 18
    synth_spread[-24:, :] = 18
    synth_spread[:, :30] = 18
    synth_spread[:, -30:] = 18
    for row in range(80, 520, 28):
        synth_spread[row : row + 4, 80:400] = 45
        synth_spread[row : row + 4, 460:820] = 45
    for dx in range(-6, 7):
        synth_spread[24:-24, 423 + dx] = 85 + abs(dx) * 18
    est_spine = detect_spine_x(synth_spread)
    left_box = auto_detect_half_page_crop(synth_spread, synth_spread, "left")
    right_box = auto_detect_half_page_crop(synth_spread, synth_spread, "right")
    assert 0.02 <= left_box[0] <= 0.06 and abs(left_box[2] - est_spine) < 0.01
    assert abs(right_box[0] - est_spine) < 0.01 and 0.94 <= right_box[2] <= 0.98
    print("[PASS] Simplified 2. Crop, live Ink Usage during drag & floating Reset Crop pill verified")

    # 10. Non-cropping homography, Export, Border Sweep, Print & Benchmarks
    synth_page = np.full((500, 400), 245, dtype=np.uint8)
    synth_page[18:28, 120:280] = 20
    synth_page[472:482, 120:280] = 20
    test_pstate = PageState(perspective_quad=[[0.24, 0.22], [0.77, 0.24], [0.75, 0.78], [0.22, 0.76]])
    straightened_full = apply_deskew_and_perspective(synth_page, test_pstate, apply_perspective=True)
    assert straightened_full.shape[1] >= 395 and straightened_full.shape[0] >= 495

    exp_dlg = KempisInkExportDialog(SCRATCH / "exp_dlg", "marriage_right", app_icon=icon, parent=window)
    exp_dlg.show()
    app.processEvents()
    assert "marriage_right_restored.png" in exp_dlg.lbl_output_files.text()
    exp_dlg.close()

    window._session_states.clear()
    window.load_scan(marriage_path)
    window._on_preset_selected("Default (Auto)")
    m_paths = window.engine.export_document(
        window.state, ARTIFACTS, base_stem="benchmark_marriage", preset_key="archival"
    )
    with Image.open(m_paths[0]) as im:
        dpi = im.info.get("dpi")
        arr = np.array(im)
        white_pct = float(np.mean(arr >= 250) * 100.0)
        print(f"[BENCHMARK 1 - Marriage] size={im.width}x{im.height}, dpi={dpi}, pure-white={white_pct:.1f}%")
        assert abs(dpi[0] - 300.0) < 0.5 and white_pct >= 72.0

    window.load_scan(banns_path)
    window._on_preset_selected("Sepia Parish Register")
    b_paths = window.engine.export_document(
        window.state, ARTIFACTS, base_stem="benchmark_banns", preset_key="archival"
    )
    with Image.open(b_paths[0]) as im:
        dpi = im.info.get("dpi")
        arr = np.array(im)
        white_pct = float(np.mean(arr >= 250) * 100.0)
        print(f"[BENCHMARK 2 - Banns]    size={im.width}x{im.height}, dpi={dpi}, pure-white={white_pct:.1f}%")
        assert abs(dpi[0] - 300.0) < 0.5

    letter_rect = QRectF(0, 0, 2400, 3150)
    _, pct_fit, _ = compute_print_placement(1200, 1800, letter_rect, 300.0, 300.0, "fit", 100, True)
    assert abs(pct_fit - 175.0) < 0.5
    pages_for_print = window.engine.render_full_resolution_pages(window.state)
    print_dlg = KempisInkPrintDialog(
        pages_for_print, banns_path.name, source_path=str(banns_path), app_icon=icon, parent=window
    )
    print_dlg.show()
    app.processEvents()
    print_dlg.close()

    json_path = SCRATCH / "state_roundtrip.json"
    window.state.save_json(json_path)
    reloaded = ProjectState.load_json(json_path)
    assert reloaded.to_dict() == window.state.to_dict()
    assert reloaded.to_dict()["schema_version"] == 1
    try:
        ProjectState.from_dict({**reloaded.to_dict(), "schema_version": 99})
        raise AssertionError("Expected unsupported schema_version to fail")
    except ValueError:
        pass

    # 11. Verify 5. Touch-Up: Clean Paper (no black smudge), Enhance Ink, & Highlight (Line / Box / Fill / Export)
    clean_sheet = np.full((300, 300), 252, dtype=np.uint8)
    clean_sheet[92:100, 60:240] = 15   # black ledger line right above smudge
    clean_sheet[106:124, 120:175] = 25  # hole punch / smudge below line
    cleaned = apply_inpaint_strokes(
        clean_sheet, [{"points": [[0.40, 0.38], [0.58, 0.38]], "radius": 0.035}]
    )
    assert int(cleaned[114, 148]) >= 235, f"Clean Paper failed to lift smudge: {cleaned[114, 148]}"
    assert int(cleaned[96, 150]) <= 25, "Clean Paper altered intact black line"

    hl_base = np.full((240, 320), 255, dtype=np.uint8)
    hl_base[110:130, 80:220] = 0  # black text underneath highlight
    hl_out = apply_highlight_strokes(
        hl_base,
        [
            {"shape": "line", "p0": [0.20, 0.50], "p1": [0.75, 0.50], "radius": 0.05, "color": "yellow"},
            {"shape": "box", "box": [0.10, 0.15, 0.45, 0.35], "fill": True, "radius": 0.02, "color": "orange"},
        ],
    )
    assert hl_out.ndim == 3 and hl_out.shape[2] == 3
    # Yellow highlight over white paper keeps bright warm yellow; black ink stays dark (~0)
    assert hl_out[112, 235, 2] >= 245 and hl_out[112, 235, 0] < 210
    assert int(np.max(hl_out[120, 150])) <= 10, "Multiply highlight must keep black ink crisp"

    window.load_scan(marriage_path)
    window._on_preset_selected("Sepia Parish Register")
    window.inspector.expand_section("touchup", emit=True)
    QTest.qWait(240)
    app.processEvents()
    vp = window.inspector.tools_scroll.viewport()
    undo_bottom = window.inspector.btn_undo_stroke.mapTo(
        vp, window.inspector.btn_undo_stroke.rect().bottomLeft()
    ).y()
    assert undo_bottom <= vp.height()
    assert not hasattr(window.inspector, "lbl_stroke_count")
    assert not hasattr(window.inspector, "btn_clear_strokes")

    # Clean Paper tool active by default: icon-only button + caption outside, Radius only
    assert window.inspector.btn_brush_inpaint.isChecked()
    assert window.inspector.btn_brush_inpaint.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert bool(window.inspector.lbl_brush_inpaint.property("active")) is True
    assert bool(window.inspector.lbl_brush_ink.property("active")) is False
    assert window.inspector.brush_controls_box.isVisible()
    assert not window.inspector.strength_box.isVisible()
    assert not window.inspector.highlight_controls_box.isVisible()
    assert window.canvas.btn_toggle_highlights.isVisible() and not window.canvas.btn_toggle_highlights.isEnabled()

    # Clicking outside paper edge in Touch-Up must start stroke cleanly rather than accidentally panning
    outside_pt = QPointF(2.0, 2.0)
    gv.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            outside_pt,
            gv.viewport().mapToGlobal(outside_pt.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert gv._pan_active is False and gv._drag_kind == "brush", (
        "Touch-Up edge click outside paper must not enter pan mode"
    )
    assert window.canvas.btn_hold_preview.isVisible() and window.canvas.btn_hold_preview.isEnabled(), (
        "Preview button must be enabled in Touch-Up"
    )
    gv._drag_kind = None
    gv._active_stroke = []

    # Test off-edge brush overhang cleans leftmost pixels completely
    edge_sheet = np.full((200, 200), 252, dtype=np.uint8)
    edge_sheet[:, :5] = 20
    edge_cleaned = apply_inpaint_strokes(
        edge_sheet, [{"points": [[-0.01, 0.2], [-0.01, 0.8]], "radius": 0.04}]
    )
    assert int(edge_cleaned[100, 0]) >= 235, "Off-edge brush overhang must clean border column 0"
    window.grab().save(str(ARTIFACTS / "kempis_ui_touchup_clean.png"))

    # Switch to Enhance Ink: separate radius + Strength visible, and zig-zag cumulative outline
    window.inspector.btn_brush_ink.click()
    QTest.qWait(240)
    app.processEvents()
    strength_bottom = window.inspector.slider_ink_strength.mapTo(
        vp, window.inspector.slider_ink_strength.rect().bottomLeft()
    ).y()
    assert strength_bottom <= vp.height(), (
        f"Touch-Up Enhance Ink bottom clipped: {strength_bottom} > {vp.height()}"
    )
    assert window.inspector.strength_box.isVisible()
    assert window.inspector.spin_brush_size.text().endswith(" px")
    assert window.inspector.slider_brush_size.value() == 40
    window.inspector.slider_brush_size.setValue(120)
    assert window.inspector.spin_brush_size.text() == "120 px"
    window._on_brush_stroke_added(
        "ink_boost",
        {
            "points": [
                [0.42, 0.25], [0.46, 0.26], [0.43, 0.27], [0.48, 0.25], [0.44, 0.28], [0.50, 0.26]
            ],
            "radius": 0.022,
            "strength": 0.55,
        },
    )
    window._render_preview_now()
    app.processEvents()
    window.grab().save(str(ARTIFACTS / "kempis_ui_touchup_ink.png"))
    window._on_clear_strokes()

    window.inspector.btn_brush_inpaint.click()
    app.processEvents()
    assert window.inspector.slider_brush_size.value() == 75, (
        "Clean Paper size must default to 75 px and stay saved independently"
    )
    window.inspector.btn_brush_ink.click()
    app.processEvents()
    assert window.inspector.slider_brush_size.value() == 120, (
        "Enhance Ink size must be saved independently"
    )

    # Switch to Highlight: Line Size first (default 30 px) + circle cursor + Line/Rectangle radio buttons
    window.inspector.btn_brush_highlight.click()
    QTest.qWait(240)
    app.processEvents()
    hl_bottom = window.inspector.highlight_controls_box.mapTo(
        vp, window.inspector.highlight_controls_box.rect().bottomLeft()
    ).y()
    assert hl_bottom <= vp.height(), (
        f"Touch-Up Highlight controls clipped: {hl_bottom} > {vp.height()}"
    )
    assert not window.inspector.brush_controls_box.isVisible()
    assert window.inspector.highlight_controls_box.isVisible()
    assert window.inspector.slider_hl_thickness.value() == 30
    assert not window.inspector.cb_hl_fill.isEnabled()
    assert window.inspector.hl_thickness_box.isVisible() and window.inspector.hl_thickness_box.isEnabled()
    assert window.inspector.btn_hl_box.text() == "Rectangle"
    assert set(window.inspector._hl_color_buttons.keys()) == {"yellow", "orange", "red"}
    assert gv.viewport().cursor().shape() == Qt.CursorShape.BlankCursor

    # Apply a straight yellow Highlight Line + orange Box Fill and verify live render, Preview/Print/Export toggles
    window._on_brush_stroke_added(
        "highlight",
        {"shape": "line", "p0": [0.35, 0.25], "p1": [0.68, 0.25], "radius": 0.016, "color": "yellow"},
    )
    window.inspector.btn_hl_box.click()
    app.processEvents()
    assert window.inspector.cb_hl_fill.isEnabled()
    window.inspector.cb_hl_fill.setChecked(True)
    app.processEvents()
    assert window.inspector.hl_thickness_box.isVisible() and not window.inspector.hl_thickness_box.isEnabled(), (
        "Fill Rectangle must disable (without hiding) Line Size"
    )
    window.inspector._hl_color_buttons["orange"].click()
    app.processEvents()
    window._on_brush_stroke_added(
        "highlight",
        {"shape": "box", "box": [0.36, 0.36, 0.65, 0.44], "fill": True, "radius": 0.016, "color": "orange"},
    )
    window._render_preview_now()
    app.processEvents()
    assert window.inspector.sections["touchup"].status_lbl.text() == "✓"
    assert window.canvas.btn_toggle_highlights.isEnabled() and window.canvas.btn_toggle_highlights.isChecked()

    # Hover & left-click existing highlight line #0 -> PointingHandCursor, selects mark, live-edits color without altering defaults
    hl0_vp = gv._content_norm_to_vp(0.50, 0.25)
    gv.mouseMoveEvent(
        QMouseEvent(
            QEvent.Type.MouseMove,
            hl0_vp,
            gv.viewport().mapToGlobal(hl0_vp.toPoint()),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    assert gv._hover_touchup_idx == 0
    assert gv.viewport().cursor().shape() == Qt.CursorShape.PointingHandCursor
    gv.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            hl0_vp,
            gv.viewport().mapToGlobal(hl0_vp.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    app.processEvents()
    assert window._selected_touchup == ("highlight", 0)
    assert window.inspector._editing_selected_mark is True
    assert window.inspector._hl_color_buttons["yellow"].isChecked()
    window.inspector._hl_color_buttons["red"].click()
    window._render_preview_now()
    app.processEvents()
    assert window.state.page.highlight_strokes[0]["color"] == "red"
    assert window.inspector._hl_color == "orange", "Editing selected mark must preserve user default color"
    window.grab().save(str(ARTIFACTS / "kempis_ui_touchup_highlight.png"))

    # Esc deselects & restores saved default color ("orange"); Ctrl+Z undoes live color edit back to "yellow"
    app.sendEvent(window, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    app.processEvents()
    assert window._selected_touchup is None
    assert window.inspector._hl_color_buttons["orange"].isChecked()
    app.sendEvent(window, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier))
    app.processEvents()
    assert window.state.page.highlight_strokes[0]["color"] == "yellow", "Ctrl+Z must undo selected mark edit"

    # Right-click deletes highlight #0 specifically; Ctrl+Z restores it at index 0
    gv.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            hl0_vp,
            gv.viewport().mapToGlobal(hl0_vp.toPoint()),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    app.processEvents()
    assert len(window.state.page.highlight_strokes) == 1
    assert window.state.page.highlight_strokes[0]["shape"] == "box"
    app.sendEvent(window, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier))
    app.processEvents()
    assert len(window.state.page.highlight_strokes) == 2
    assert window.state.page.highlight_strokes[0]["shape"] == "line"

    # Toggle Highlights OFF in Preview header -> keeps strokes saved while rendering clean grayscale
    window.canvas.btn_toggle_highlights.click()
    window._render_preview_now()
    app.processEvents()
    assert not window.canvas.btn_toggle_highlights.isChecked()
    assert len(window.state.page.highlight_strokes) == 2
    assert window.engine.render_preview(window.state).after_gray.ndim == 2
    window.canvas.btn_toggle_highlights.click()
    app.processEvents()

    # Compact window height (~680px): verify 5. Touch-Up and Enhance Ink scroll cleanly without clipping
    prev_size = window.size()
    window.resize(1200, 680)
    window.inspector.expand_section("rotate", emit=True)
    QTest.qWait(240)
    window.inspector.btn_brush_inpaint.click()
    window.inspector.expand_section("touchup", emit=True)
    QTest.qWait(260)
    app.processEvents()
    vp_short = window.inspector.tools_scroll.viewport()
    bottom_clean_short = window.inspector.slider_brush_size.mapTo(
        vp_short, window.inspector.slider_brush_size.rect().bottomLeft()
    ).y()
    assert bottom_clean_short <= vp_short.height(), (
        f"Compact height clipped Touch-Up clean bottom: {bottom_clean_short} > {vp_short.height()}"
    )
    window.inspector.btn_brush_ink.click()
    QTest.qWait(260)
    app.processEvents()
    bottom_ink_short = window.inspector.slider_ink_strength.mapTo(
        vp_short, window.inspector.slider_ink_strength.rect().bottomLeft()
    ).y()
    assert bottom_ink_short <= vp_short.height(), (
        f"Compact height clipped Touch-Up ink bottom: {bottom_ink_short} > {vp_short.height()}"
    )
    window.resize(prev_size)
    app.processEvents()

    # Export dialog Include Highlights toggle (ON -> RGB, OFF -> L) & per-preset pixel sizes
    out_dims = window.engine.estimate_output_dimensions(window.state)
    exp_hl_dlg = KempisInkExportDialog(
        SCRATCH / "hl_exp",
        "hl_toggle",
        has_highlights=True,
        include_highlights=True,
        output_dims=out_dims,
        app_icon=icon,
        parent=window,
    )
    assert out_dims is not None
    assert f"{out_dims[0]} × {out_dims[1]} px" in exp_hl_dlg.preset_desc_labels["archival"].text()
    assert f"{out_dims[0]} × {out_dims[1]} px" in exp_hl_dlg.preset_desc_labels["high"].text()
    sh_w = max(16, int(round(out_dims[0] * 0.5)))
    sh_h = max(16, int(round(out_dims[1] * 0.5)))
    assert f"{sh_w} × {sh_h} px" in exp_hl_dlg.preset_desc_labels["sharing"].text()
    assert exp_hl_dlg.cb_include_highlights.text() == "Include Highlights (Colour)"
    assert exp_hl_dlg.include_highlights() is True
    exp_hl_dlg.cb_include_highlights.setChecked(False)
    assert exp_hl_dlg.include_highlights() is False
    assert "Colour" not in exp_hl_dlg.lbl_output_files.text()
    exp_hl_dlg.show()
    app.processEvents()
    assert exp_hl_dlg.cb_include_highlights.width() >= (
        exp_hl_dlg.cb_include_highlights.fontMetrics().horizontalAdvance("Include Highlights (Colour)") + 26
    ), f"Include Highlights checkbox too narrow: {exp_hl_dlg.cb_include_highlights.width()}"
    exp_hl_dlg.grab().save(str(ARTIFACTS / "kempis_export_dialog.png"))
    exp_hl_dlg.close()

    hl_export = window.engine.export_document(
        window.state, SCRATCH / "hl_exp", base_stem="hl_test", include_highlights=True
    )
    with Image.open(hl_export[0]) as im_hl:
        assert im_hl.mode == "RGB", f"Expected RGB export when highlights included, got {im_hl.mode}"
    bw_export = window.engine.export_document(
        window.state, SCRATCH / "hl_exp", base_stem="bw_test", include_highlights=False
    )
    with Image.open(bw_export[0]) as im_bw:
        assert im_bw.mode == "L", f"Expected Grayscale export when highlights excluded, got {im_bw.mode}"

    # Print dialog Include Highlights toggle
    p_with_hl = window.engine.render_full_resolution_pages(window.state, include_highlights=True)
    p_no_hl = window.engine.render_full_resolution_pages(window.state, include_highlights=False)
    pr_hl_dlg = KempisInkPrintDialog(
        p_with_hl,
        marriage_path.name,
        source_path=str(marriage_path),
        pages_no_highlights=p_no_hl,
        include_highlights=True,
        app_icon=icon,
        parent=window,
    )
    assert pr_hl_dlg.cb_include_highlights.text() == "Include Highlights (Colour)"
    assert pr_hl_dlg.sidebar.isAncestorOf(pr_hl_dlg.cb_include_highlights)
    assert pr_hl_dlg._pages[0][1].format() == pr_hl_dlg._pages_with_hl[0][1].format()
    pr_hl_dlg.cb_include_highlights.setChecked(False)
    assert pr_hl_dlg._pages[0][1].format() == pr_hl_dlg._pages_no_hl[0][1].format()
    # Verify default 0.50" margins + 0.20" binding gutter (left in Portrait, top in Landscape)
    assert abs(pr_hl_dlg._margin_in - 0.50) < 1e-6
    assert pr_hl_dlg.cb_gutter.isChecked() is True
    assert "(left)" in pr_hl_dlg.cb_gutter.text()
    assert pr_hl_dlg._gutter_insets_in() == (0.20, 0.0)
    pr_hl_dlg._set_orientation(QPageLayout.Orientation.Landscape)
    assert "(top)" in pr_hl_dlg.cb_gutter.text()
    assert pr_hl_dlg._gutter_insets_in() == (0.0, 0.20)
    pr_hl_dlg.cb_gutter.setChecked(False)
    assert pr_hl_dlg._gutter_insets_in() == (0.0, 0.0)
    pr_hl_dlg.cb_gutter.setChecked(True)
    pr_hl_dlg._set_orientation(QPageLayout.Orientation.Portrait)
    pr_hl_dlg.show()
    app.processEvents()
    pr_hl_dlg.grab().save(str(ARTIFACTS / "kempis_print_dialog.png"))
    pr_hl_dlg.close()

    window._on_undo_stroke()
    assert len(window.state.page.highlight_strokes) == 1
    window._on_clear_strokes()
    assert len(window.state.page.highlight_strokes) == 0
    assert window.canvas.btn_toggle_highlights.isVisible() and not window.canvas.btn_toggle_highlights.isEnabled()

    # Verify Touch-Up strokes stay anchored in pre-crop paper space when cropping/uncropping
    crop_eng = PipelineEngine()
    synth_leaf = np.full((400, 400), 255, dtype=np.uint8)
    synth_leaf[76:84, 76:84] = 15      # leaf (0.20, 0.20)
    synth_leaf[156:164, 156:164] = 15  # leaf (0.40, 0.40) -> crop (0.20, 0.20) under [0.28..0.88]
    synth_leaf[140:148, 140:148] = 15  # leaf (0.36, 0.36) -> crop (104, 104) under [0.10..0.50]
    crop_eng.full_bgr = np.repeat(synth_leaf[:, :, None], 3, axis=2)
    crop_eng.proxy_bgr = crop_eng.full_bgr.copy()
    crop_st = ProjectState()
    crop_st.shared_tonal.flatten_illumination = False
    crop_st.shared_tonal.curve_points = [[0.0, 0.0], [1.0, 1.0]]
    crop_st.shared_tonal.clarity = 0
    crop_st.page.inpaint_strokes = [{"points": [[0.20, 0.20]], "radius": 0.04}]

    uncropped_out = crop_eng.render_full_resolution_page(crop_st)
    assert int(uncropped_out[80, 80]) >= 235, "Expected uncropped Touch-Up stroke to clean (80, 80)"
    assert int(uncropped_out[144, 144]) <= 40, "Expected untouched spot (144, 144) to remain ink"

    # Crop [0.10, 0.10, 0.60, 0.60] (10%..60%): leaf (0.20, 0.20) maps to (0.20, 0.20) of? -> (40, 40) in 200px;
    # Use [0.10, 0.10, 0.50, 0.50] (160x160): leaf (0.20, 0.20) is cropped (0.25, 0.25) = px (40, 40),
    # while cropped (0.20, 0.20) is px (32, 32) = leaf (0.18, 0.18).
    # Or crop [0.12, 0.12, 0.62, 0.62] -> (80, 80) in 400px is at (32, 32) in 200px, and (144, 144) is untouched.
    # Test [0.10, 0.10, 0.50, 0.50] and also [0.28, 0.28, 0.88, 0.88] (outside stroke).
    crop_st.page.crop_box = [0.10, 0.10, 0.50, 0.50]
    cropped_out = crop_eng.render_full_resolution_page(crop_st)
    assert cropped_out.shape == (160, 160)
    assert int(cropped_out[40, 40]) >= 235, "Stroke must stay anchored to paper pixel (40, 40) after crop"
    assert int(cropped_out[104, 104]) <= 40, "Untouched ink at cropped (104, 104) must stay dark"

    # When cropped region [0.28, 0.28, 0.88, 0.88] is far from stroke at (0.20, 0.20), crop (0.20, 0.20) at px (48, 48)
    # maps to leaf (0.40, 0.40) and must NOT inherit the cleaned stroke or leave a border smear!
    crop_st.page.crop_box = [0.28, 0.28, 0.88, 0.88]
    far_out = crop_eng.render_full_resolution_page(crop_st)
    assert int(far_out[48, 48]) <= 40, "Stroke must NOT relocate to crop-relative (0.20, 0.20)"
    assert int(np.min(far_out[:, 0])) >= 250, "Off-crop stroke must not bleed onto left border"

    # UI drawing while cropped emits leaf-space coordinates and re-projects across subsequent crop changes
    window.inspector.expand_section("touchup", emit=True)
    window.inspector.btn_brush_inpaint.click()
    window._apply_crop_box([0.10, 0.10, 0.60, 0.60])
    window._render_preview_now()
    app.processEvents()
    center_vp = gv._content_norm_to_vp(0.50, 0.50)
    gv.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            center_vp,
            gv.viewport().mapToGlobal(center_vp.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    gv.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            center_vp,
            gv.viewport().mapToGlobal(center_vp.toPoint()),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    app.processEvents()
    assert len(window.state.page.inpaint_strokes) == 1
    sx, sy = window.state.page.inpaint_strokes[0]["points"][0]
    assert abs(sx - 0.35) < 0.02 and abs(sy - 0.35) < 0.02, (
        f"Cropped center draw must map to leaf (0.35, 0.35), got ({sx}, {sy})"
    )
    # Re-crop and verify overlay hit-test follows the physical point (sx, sy)
    window._apply_crop_box([0.20, 0.20, 0.80, 0.80])
    window._render_preview_now()
    app.processEvents()
    reprojected_vp = gv._leaf_norm_to_vp(sx, sy)
    assert gv._hit_test_touchup_mark(reprojected_vp) == 0, (
        "Touch-Up dashed outline hit-test must follow mark after re-cropping"
    )
    window._on_clear_strokes()
    window._on_reset_crop()
    assert window._dirty_geometry is False, "Clearing all geometry & touch-up marks must clear dirty flag"

    # Verify downstream stage caching & before_bgr reuse
    r_base = window.engine.render_preview(window.state, active_panel="light")
    assert r_base is not None
    window.state.page.inpaint_strokes.append({"points": [[0.5, 0.5]], "radius": 0.02})
    r_touch = window.engine.render_preview(window.state, active_panel="touchup")
    assert r_touch is not None
    assert r_touch.stage_cache_hits == {"s1": True, "s2": True, "s3": True}
    assert r_touch.before_bgr is r_base.before_bgr
    window.state.page.margin_px = 24
    r_pad = window.engine.render_preview(window.state, active_panel="margins")
    assert r_pad is not None
    assert r_pad.stage_cache_hits == {"s1": True, "s2": True, "s3": True}
    window._on_clear_strokes()
    window._on_reset_margins()
    print("[PASS] 5. Touch-Up (Clean Paper, Enhance Ink, Highlight Line/Box/Fill & RGB Export) verified")
    print("[PASS] Export, Print, 300 PPI benchmarks & JSON round-trip verified")
    print("\nALL AUTOMATED VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
