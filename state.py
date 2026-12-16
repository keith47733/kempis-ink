"""Non-destructive normalized JSON state model and Preset manager for Kempis Ink."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


APP_NAME = "Kempis Ink"
SCHEMA_VERSION = 1


def resource_path(relative_path: str | Path) -> Path:
    """Return absolute path to a bundled resource (PyInstaller _MEIPASS, macOS .app, or source root)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        root = Path(meipass)
    elif getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        macos_res = exe_dir.parent / "Resources"
        root = macos_res if (sys.platform == "darwin" and macos_res.is_dir()) else exe_dir
    else:
        root = Path(__file__).resolve().parent
    return root / Path(relative_path)


def get_user_data_dir() -> Path:
    """Return the per-user KempisInk data directory (AppData / Application Support)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "KempisInk"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "KempisInk"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "KempisInk"


DEFAULT_CURVE_POINTS: List[List[float]] = [[0.08, 0.0], [0.84, 1.0]]
DEFAULT_PERSPECTIVE_QUAD: List[List[float]] = [
    [0.10, 0.10],
    [0.90, 0.10],
    [0.90, 0.90],
    [0.10, 0.90],
]
DEFAULT_CROP_BOX: List[float] = [0.0, 0.0, 1.0, 1.0]

CROP_ASPECT_RATIOS: List[Tuple[str, str, str, Optional[Tuple[float, float]]]] = [
    ("free", "Free", "Free", None),
    ("original", "Original", "Original (Flipped)", (0.0, 0.0)),
    ("letter", "Letter (8.5:11)", "Letter (11:8.5)", (8.5, 11.0)),
    ("legal", "Legal (8.5:14)", "Legal (14:8.5)", (8.5, 14.0)),
    ("a4", "A4 (1:1.41)", "A4 (1.41:1)", (210.0, 297.0)),
    ("square", "Square (1:1)", "Square (1:1)", (1.0, 1.0)),
    ("2_3", "2:3", "3:2", (2.0, 3.0)),
    ("3_4", "3:4", "4:3", (3.0, 4.0)),
    ("4_5", "4:5", "5:4", (4.0, 5.0)),
]
_CROP_ASPECT_MAP: Dict[str, Optional[Tuple[float, float]]] = {
    key: ratio for key, _p_lbl, _l_lbl, ratio in CROP_ASPECT_RATIOS
}

TOOL_STEP_DEFS: Tuple[Tuple[str, str, str], ...] = (
    ("rotate", "1. Rotate", "Alt+1"),
    ("deskew", "2. Deskew", "Alt+2"),
    ("crop", "3. Crop", "Alt+3"),
    ("margins", "4. Padding", "Alt+4"),
    ("light", "5. Paper / Ink", "Alt+5"),
    ("touchup", "6. Touch-Up", "Alt+6"),
)
PANEL_IDS: Tuple[str, ...] = tuple(pid for pid, _label, _shortcut in TOOL_STEP_DEFS)


def resolve_crop_aspect_ratio(
    aspect_key: str,
    landscape: bool,
    leaf_w: float,
    leaf_h: float,
) -> Optional[float]:
    """Return target pixel width / height ratio for a crop preset, or None when Free."""
    ratio = _CROP_ASPECT_MAP.get(str(aspect_key or "free").lower())
    if ratio is None:
        return None
    if ratio == (0.0, 0.0):
        w = max(1.0, float(leaf_w))
        h = max(1.0, float(leaf_h))
        return (h / w) if landscape else (w / h)
    rw, rh = ratio
    if abs(rw - rh) < 1e-6:
        return 1.0
    return (rh / rw) if landscape else (rw / rh)


def fit_crop_box_to_aspect(
    crop_box: List[float],
    target_px_ratio: Optional[float],
    leaf_w: float,
    leaf_h: float,
) -> List[float]:
    """Fit a crop box to target_px_ratio centered near the existing crop box."""
    if target_px_ratio is None or leaf_w <= 1 or leaf_h <= 1 or target_px_ratio <= 0:
        return [round(float(v), 4) for v in crop_box[:4]]

    w = float(leaf_w)
    h = float(leaf_h)
    x0, y0, x1, y1 = [float(v) for v in crop_box[:4]]
    is_full = x0 <= 0.002 and y0 <= 0.002 and x1 >= 0.998 and y1 >= 0.998

    if is_full:
        cx, cy = 0.5 * w, 0.5 * h
        if (w / h) >= target_px_ratio:
            new_h = h
            new_w = new_h * target_px_ratio
        else:
            new_w = w
            new_h = new_w / target_px_ratio
    else:
        cw_px = max(12.0, (x1 - x0) * w)
        ch_px = max(12.0, (y1 - y0) * h)
        cx = 0.5 * (x0 + x1) * w
        cy = 0.5 * (y0 + y1) * h
        area = cw_px * ch_px
        new_w = math.sqrt(area * target_px_ratio)
        new_h = math.sqrt(area / target_px_ratio)
        if new_w > w:
            new_w = w
            new_h = new_w / target_px_ratio
        if new_h > h:
            new_h = h
            new_w = new_h * target_px_ratio

    min_px = max(12.0, 0.03 * max(w, h))
    if new_w < min_px:
        new_w = min(w, min_px)
        new_h = new_w / target_px_ratio
    if new_h < min_px:
        new_h = min(h, min_px)
        new_w = new_h * target_px_ratio

    nx0 = clamp(cx - 0.5 * new_w, 0.0, max(0.0, w - new_w))
    ny0 = clamp(cy - 0.5 * new_h, 0.0, max(0.0, h - new_h))
    return [
        round(nx0 / w, 4),
        round(ny0 / h, 4),
        round(min(1.0, (nx0 + new_w) / w), 4),
        round(min(1.0, (ny0 + new_h) / h), 4),
    ]


def resize_crop_box_with_aspect(
    crop_box: List[float],
    handle: str,
    nx: float,
    ny: float,
    target_px_ratio: Optional[float],
    leaf_w: float,
    leaf_h: float,
) -> List[float]:
    """Resize normalized crop_box by dragging a corner/edge handle, optionally locked to pixel ratio."""
    x0, y0, x1, y1 = [float(v) for v in crop_box[:4]]
    min_gap = 0.03
    if target_px_ratio is None or leaf_w <= 1 or leaf_h <= 1 or target_px_ratio <= 0:
        if "l" in handle:
            x0 = min(x1 - min_gap, nx)
        if "r" in handle:
            x1 = max(x0 + min_gap, nx)
        if "t" in handle:
            y0 = min(y1 - min_gap, ny)
        if "b" in handle:
            y1 = max(y0 + min_gap, ny)
        return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]

    w = float(leaf_w)
    h = float(leaf_h)
    r = float(target_px_ratio)
    px0, py0, px1, py1 = x0 * w, y0 * h, x1 * w, y1 * h
    mx, my = float(nx) * w, float(ny) * h
    min_px = max(12.0, min_gap * max(w, h))

    if handle in ("tl", "tr", "br", "bl"):
        ax = px1 if "l" in handle else px0
        ay = py1 if "t" in handle else py0
        sx = -1.0 if "l" in handle else 1.0
        sy = -1.0 if "t" in handle else 1.0

        max_w = ax if sx < 0 else (w - ax)
        max_h = ay if sy < 0 else (h - ay)
        lim_w = max(1.0, min(max_w, max_h * r))
        min_w = min(lim_w, max(min_px, min_px * r))

        dx = max(0.0, sx * (mx - ax))
        dy = max(0.0, sy * (my - ay))
        rw = dx if (dx / r >= dy) else (dy * r)
        rw = clamp(rw, min_w, lim_w)
        rh = rw / r

        nx0, nx1 = sorted((ax, ax + sx * rw))
        ny0, ny1 = sorted((ay, ay + sy * rh))
    elif handle in ("l", "r"):
        cy = 0.5 * (py0 + py1)
        ax = px1 if handle == "l" else px0
        sx = -1.0 if handle == "l" else 1.0
        max_w = ax if sx < 0 else (w - ax)
        max_h = 2.0 * min(cy, h - cy)
        lim_w = max(1.0, min(max_w, max_h * r))
        min_w = min(lim_w, max(min_px, min_px * r))
        rw = clamp(sx * (mx - ax), min_w, lim_w)
        rh = rw / r
        nx0, nx1 = sorted((ax, ax + sx * rw))
        ny0, ny1 = cy - 0.5 * rh, cy + 0.5 * rh
    elif handle in ("t", "b"):
        cx = 0.5 * (px0 + px1)
        ay = py1 if handle == "t" else py0
        sy = -1.0 if handle == "t" else 1.0
        max_h = ay if sy < 0 else (h - ay)
        max_w = 2.0 * min(cx, w - cx)
        lim_h = max(1.0, min(max_h, max_w / r))
        min_h = min(lim_h, max(min_px, min_px / r))
        rh = clamp(sy * (my - ay), min_h, lim_h)
        rw = rh * r
        ny0, ny1 = sorted((ay, ay + sy * rh))
        nx0, nx1 = cx - 0.5 * rw, cx + 0.5 * rw
    else:
        return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]

    return [
        round(clamp(nx0 / w, 0.0, 1.0), 4),
        round(clamp(ny0 / h, 0.0, 1.0), 4),
        round(clamp(nx1 / w, 0.0, 1.0), 4),
        round(clamp(ny1 / h, 0.0, 1.0), 4),
    ]


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def normalize_curve_points(points: List[List[float]]) -> List[List[float]]:
    """Ensure curve control points are clamped to [0, 1] and strictly ordered in X."""
    if not points or len(points) < 2:
        return copy.deepcopy(DEFAULT_CURVE_POINTS)
    cleaned: List[List[float]] = []
    for pt in points:
        if len(pt) >= 2:
            cleaned.append([round(clamp(pt[0], 0.0, 1.0), 4), round(clamp(pt[1], 0.0, 1.0), 4)])
    cleaned.sort(key=lambda p: p[0])
    # Deduplicate overlapping x coordinates slightly so LUT interpolation stays well-posed
    result: List[List[float]] = []
    for x, y in cleaned:
        if result and abs(x - result[-1][0]) < 1e-3:
            x = min(1.0, result[-1][0] + 1e-3)
        result.append([round(x, 4), round(y, 4)])
    return result if len(result) >= 2 else copy.deepcopy(DEFAULT_CURVE_POINTS)


def _is_axis_aligned_rect(quad: List[List[float]], tol: float = 1e-3) -> bool:
    """Return True if [TL, TR, BR, BL] forms a pure axis-aligned rectangle (identity perspective)."""
    if len(quad) < 4:
        return True
    tl, tr, br, bl = quad[:4]
    return (
        abs(tl[1] - tr[1]) <= tol
        and abs(bl[1] - br[1]) <= tol
        and abs(tl[0] - bl[0]) <= tol
        and abs(tr[0] - br[0]) <= tol
        and (tr[0] - tl[0]) > 0.02
        and (bl[1] - tl[1]) > 0.02
    )


def _map_stroke_coords(
    stroke: Dict[str, Any],
    point_fn,
    r_scale: float = 1.0,
) -> Dict[str, Any]:
    """Return a deep copy of a Touch-Up mark dict with transformed coordinates and radius."""
    out = copy.deepcopy(stroke)
    if "radius" in out:
        out["radius"] = round(max(0.0005, float(out["radius"]) * r_scale), 5)
    if "points" in out and isinstance(out["points"], list):
        out["points"] = [list(point_fn(float(p[0]), float(p[1]))) for p in out["points"]]
    if "p0" in out and out["p0"]:
        out["p0"] = list(point_fn(float(out["p0"][0]), float(out["p0"][1])))
    if "p1" in out and out["p1"]:
        out["p1"] = list(point_fn(float(out["p1"][0]), float(out["p1"][1])))
    if "box" in out and out["box"] and len(out["box"]) >= 4:
        bx0, by0, bx1, by1 = out["box"][:4]
        ax0, ay0 = point_fn(float(bx0), float(by0))
        ax1, ay1 = point_fn(float(bx1), float(by1))
        out["box"] = [min(ax0, ax1), min(ay0, ay1), max(ax0, ax1), max(ay0, ay1)]
    return out


def stroke_crop_to_leaf(
    stroke: Dict[str, Any],
    crop_box: List[float],
    r_crop_to_leaf: float = 1.0,
) -> Dict[str, Any]:
    """Convert a Touch-Up mark drawn in cropped-canvas [0, 1] coords to pre-crop sheet [0, 1] coords."""
    cx0, cy0, cx1, cy1 = [float(v) for v in crop_box[:4]]
    bw = max(1e-5, cx1 - cx0)
    bh = max(1e-5, cy1 - cy0)
    return _map_stroke_coords(
        stroke,
        lambda ux, uy: (round(cx0 + ux * bw, 5), round(cy0 + uy * bh, 5)),
        r_scale=r_crop_to_leaf,
    )


def project_strokes_to_crop(
    strokes: List[Dict[str, Any]],
    crop_box: List[float],
    r_leaf_to_crop: float = 1.0,
) -> List[Dict[str, Any]]:
    """Project pre-crop sheet Touch-Up marks into cropped-image [0, 1] coordinates."""
    if not strokes:
        return strokes
    cx0, cy0, cx1, cy1 = [float(v) for v in crop_box[:4]]
    if (
        abs(cx0) < 1e-5
        and abs(cy0) < 1e-5
        and abs(cx1 - 1.0) < 1e-5
        and abs(cy1 - 1.0) < 1e-5
        and abs(r_leaf_to_crop - 1.0) < 1e-4
    ):
        return strokes
    bw = max(1e-5, cx1 - cx0)
    bh = max(1e-5, cy1 - cy0)
    return [
        _map_stroke_coords(
            st,
            lambda sx, sy: ((sx - cx0) / bw, (sy - cy0) / bh),
            r_scale=r_leaf_to_crop,
        )
        for st in strokes
    ]


def _rotate_strokes_90(strokes: List[Dict[str, Any]], clockwise: bool) -> List[Dict[str, Any]]:
    if not strokes:
        return strokes
    point_fn = (
        (lambda x, y: (round(1.0 - y, 5), round(x, 5)))
        if clockwise
        else (lambda x, y: (round(y, 5), round(1.0 - x, 5)))
    )
    return [_map_stroke_coords(st, point_fn, r_scale=1.0) for st in strokes]


@dataclass
class SharedTonalState:
    flatten_illumination: bool = True
    flatten_strength: float = 1.0
    curve_points: List[List[float]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_CURVE_POINTS)
    )
    clarity: int = 15

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flatten_illumination": bool(self.flatten_illumination),
            "flatten_strength": round(clamp(self.flatten_strength, 0.0, 1.0), 4),
            "curve_points": normalize_curve_points(self.curve_points),
            "clarity": int(clamp(self.clarity, 0, 100)),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SharedTonalState":
        return cls(
            flatten_illumination=bool(data.get("flatten_illumination", True)),
            flatten_strength=float(data.get("flatten_strength", 1.0)),
            curve_points=normalize_curve_points(
                data.get("curve_points", copy.deepcopy(DEFAULT_CURVE_POINTS))
            ),
            clarity=int(data.get("clarity", 15)),
        )

    def matches(self, other: "SharedTonalState") -> bool:
        a = self.to_dict()
        b = other.to_dict()
        if (
            a["flatten_illumination"] != b["flatten_illumination"]
            or abs(a["flatten_strength"] - b["flatten_strength"]) > 1e-3
            or a["clarity"] != b["clarity"]
            or len(a["curve_points"]) != len(b["curve_points"])
        ):
            return False
        for pa, pb in zip(a["curve_points"], b["curve_points"]):
            if abs(pa[0] - pb[0]) > 2e-3 or abs(pa[1] - pb[1]) > 2e-3:
                return False
        return True


@dataclass
class PageState:
    rotate_quadrants: int = 0  # 0=0°, 1=90° CW, 2=180°, 3=270° CW (90° CCW)
    deskew_angle: float = 0.0
    perspective_quad: List[List[float]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_PERSPECTIVE_QUAD)
    )
    crop_box: List[float] = field(default_factory=lambda: list(DEFAULT_CROP_BOX))
    crop_aspect: str = "free"
    crop_aspect_landscape: bool = False
    margin_px: int = 0
    inpaint_strokes: List[Dict[str, Any]] = field(default_factory=list)
    ink_boost_strokes: List[Dict[str, Any]] = field(default_factory=list)
    highlight_strokes: List[Dict[str, Any]] = field(default_factory=list)
    show_highlights: bool = True

    def to_dict(self) -> Dict[str, Any]:
        quad = [
            [round(clamp(pt[0], 0.0, 1.0), 4), round(clamp(pt[1], 0.0, 1.0), 4)]
            for pt in self.perspective_quad[:4]
        ]
        while len(quad) < 4:
            quad.append(list(DEFAULT_PERSPECTIVE_QUAD[len(quad)]))
        x0, y0, x1, y1 = self.crop_box
        x0, x1 = sorted((clamp(x0, 0.0, 1.0), clamp(x1, 0.0, 1.0)))
        y0, y1 = sorted((clamp(y0, 0.0, 1.0), clamp(y1, 0.0, 1.0)))
        if x1 - x0 < 0.02:
            x1 = min(1.0, x0 + 0.02)
        if y1 - y0 < 0.02:
            y1 = min(1.0, y0 + 0.02)
        return {
            "rotate_quadrants": int(self.rotate_quadrants) % 4,
            "deskew_angle": round(clamp(self.deskew_angle, -15.0, 15.0), 3),
            "perspective_quad": quad,
            "crop_box": [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)],
            "crop_aspect": str(self.crop_aspect or "free"),
            "crop_aspect_landscape": bool(self.crop_aspect_landscape),
            "margin_px": int(clamp(self.margin_px, 0, 400)),
            "inpaint_strokes": copy.deepcopy(self.inpaint_strokes),
            "ink_boost_strokes": copy.deepcopy(self.ink_boost_strokes),
            "highlight_strokes": copy.deepcopy(self.highlight_strokes),
            "show_highlights": bool(self.show_highlights),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PageState":
        raw_quad = copy.deepcopy(data.get("perspective_quad", DEFAULT_PERSPECTIVE_QUAD))
        crop_box = list(data.get("crop_box", DEFAULT_CROP_BOX))
        inp = copy.deepcopy(data.get("inpaint_strokes", []))
        ink = copy.deepcopy(data.get("ink_boost_strokes", []))
        hl = copy.deepcopy(data.get("highlight_strokes", []))

        raw_aspect = str(data.get("crop_aspect", "free")).lower()
        if raw_aspect not in _CROP_ASPECT_MAP:
            raw_aspect = "free"

        return cls(
            rotate_quadrants=int(data.get("rotate_quadrants", 0)) % 4,
            deskew_angle=float(data.get("deskew_angle", 0.0)),
            perspective_quad=raw_quad,
            crop_box=crop_box,
            crop_aspect=raw_aspect,
            crop_aspect_landscape=bool(data.get("crop_aspect_landscape", False)),
            margin_px=int(data.get("margin_px", 0)),
            inpaint_strokes=inp,
            ink_boost_strokes=ink,
            highlight_strokes=hl,
            show_highlights=bool(data.get("show_highlights", True)),
        )

    def rotate_90(self, clockwise: bool) -> None:
        """Rotate document 90° CW or CCW and transform reference quad & crop box to match."""
        step = 1 if clockwise else -1
        self.rotate_quadrants = (int(self.rotate_quadrants) + step) % 4

        # Transform crop_box in normalized [0, 1]^2
        x0, y0, x1, y1 = self.crop_box
        if clockwise:
            self.crop_box = [
                round(1.0 - y1, 4),
                round(x0, 4),
                round(1.0 - y0, 4),
                round(x1, 4),
            ]
        else:
            self.crop_box = [
                round(y0, 4),
                round(1.0 - x1, 4),
                round(y1, 4),
                round(1.0 - x0, 4),
            ]

        # Transform 4-corner perspective quad while keeping [TL, TR, BR, BL] cyclic order
        if self.has_custom_perspective():
            pts = self.perspective_quad[:4]
            if clockwise:
                rot = [[round(1.0 - p[1], 4), round(p[0], 4)] for p in pts]
                self.perspective_quad = [rot[3], rot[0], rot[1], rot[2]]
            else:
                rot = [[round(p[1], 4), round(1.0 - p[0], 4)] for p in pts]
                self.perspective_quad = [rot[1], rot[2], rot[3], rot[0]]
        else:
            self.reset_perspective()

        self.inpaint_strokes = _rotate_strokes_90(self.inpaint_strokes, clockwise)
        self.ink_boost_strokes = _rotate_strokes_90(self.ink_boost_strokes, clockwise)
        self.highlight_strokes = _rotate_strokes_90(self.highlight_strokes, clockwise)
        if self.crop_aspect not in ("free", "square"):
            self.crop_aspect_landscape = not self.crop_aspect_landscape

    def reset_rotate(self) -> None:
        while (int(self.rotate_quadrants) % 4) != 0:
            self.rotate_90(clockwise=False)
        self.rotate_quadrants = 0
        self.deskew_angle = 0.0

    def reset_perspective(self) -> None:
        self.perspective_quad = copy.deepcopy(DEFAULT_PERSPECTIVE_QUAD)

    def reset_deskew(self) -> None:
        self.rotate_quadrants = 0
        self.deskew_angle = 0.0
        self.perspective_quad = copy.deepcopy(DEFAULT_PERSPECTIVE_QUAD)

    def reset_crop(self) -> None:
        self.crop_box = list(DEFAULT_CROP_BOX)
        self.crop_aspect = "free"
        self.crop_aspect_landscape = False

    def has_custom_rotate(self) -> bool:
        return (self.rotate_quadrants % 4) != 0 or abs(self.deskew_angle) > 1e-2

    def has_custom_perspective(self) -> bool:
        if _is_axis_aligned_rect(self.perspective_quad):
            return False
        for cur, ident in zip(self.perspective_quad, DEFAULT_PERSPECTIVE_QUAD):
            if abs(cur[0] - ident[0]) > 1e-3 or abs(cur[1] - ident[1]) > 1e-3:
                return True
        return False

    def has_custom_deskew(self) -> bool:
        return self.has_custom_rotate() or self.has_custom_perspective()

    def has_custom_crop(self) -> bool:
        for cur, ident in zip(self.crop_box, DEFAULT_CROP_BOX):
            if abs(cur - ident) > 1e-3:
                return True
        return False

    def has_any_adjustments(self) -> bool:
        return (
            self.has_custom_deskew()
            or self.has_custom_crop()
            or self.margin_px != 0
            or bool(self.inpaint_strokes or self.ink_boost_strokes or self.highlight_strokes)
        )

    def inferred_crop_half(self) -> Optional[str]:
        """Return 'left' or 'right' when crop_box frames one side of a two-page spread."""
        x0, _, x1, _ = self.crop_box
        if x0 <= 0.15 and 0.36 <= x1 <= 0.64:
            return "left"
        if 0.36 <= x0 <= 0.64 and x1 >= 0.85:
            return "right"
        return None


@dataclass
class ProjectState:
    schema_version: int = SCHEMA_VERSION
    source_file: str = ""
    preset_name: str = "Default (Auto)"
    shared_tonal: SharedTonalState = field(default_factory=SharedTonalState)
    page: PageState = field(default_factory=PageState)

    def apply_new_source_file(
        self,
        path: str | Path,
        default_tonal: Optional[SharedTonalState] = None,
        default_preset_name: str = "Default (Auto)",
    ) -> None:
        """Load a new scan starting cleanly on Default (Auto) and fresh page geometry."""
        self.source_file = str(Path(path)) if path else ""
        self.page = PageState()
        if default_tonal is not None:
            self.preset_name = default_preset_name
            self.shared_tonal = copy.deepcopy(default_tonal)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "source_file": self.source_file,
            "preset_name": self.preset_name,
            "shared_tonal": self.shared_tonal.to_dict(),
            "page": self.page.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectState":
        version = int(data.get("schema_version", SCHEMA_VERSION))
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported project schema version: {version}")

        page_data = data.get("page")
        if not isinstance(page_data, dict):
            page_data = {}

        return cls(
            schema_version=version,
            source_file=str(data.get("source_file", "")),
            preset_name=str(data.get("preset_name", "Default (Auto)")),
            shared_tonal=SharedTonalState.from_dict(data.get("shared_tonal", {})),
            page=PageState.from_dict(page_data),
        )

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "ProjectState":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


class PresetManager:
    """Loads and saves reusable tonal preset JSON files inside presets/."""

    DEFAULT_PRESET_NAME = "Default (Auto)"
    LAST_USED_PRESET_NAME = "Last Used"
    PROTECTED_PRESETS = {DEFAULT_PRESET_NAME, LAST_USED_PRESET_NAME}

    BUILTIN_DEFAULTS: Dict[str, Dict[str, Any]] = {
        DEFAULT_PRESET_NAME: {
            "name": DEFAULT_PRESET_NAME,
            "flatten_illumination": True,
            "flatten_strength": 1.0,
            "curve_points": [[0.10, 0.0], [0.86, 1.0]],
            "clarity": 12,
        },
        "Sepia Parish Register": {
            "name": "Sepia Parish Register",
            "flatten_illumination": True,
            "flatten_strength": 1.0,
            "curve_points": [[0.10, 0.0], [0.925, 1.0]],
            "clarity": 34,
        },
    }

    def __init__(self, presets_dir: Optional[Path] = None) -> None:
        if presets_dir is not None:
            self.presets_dir = Path(presets_dir)
        elif getattr(sys, "frozen", False):
            self.presets_dir = get_user_data_dir() / "presets"
        else:
            self.presets_dir = Path(__file__).resolve().parent / "presets"
        self.presets_dir.mkdir(parents=True, exist_ok=True)
        self._presets: Dict[str, SharedTonalState] = {}
        self._preset_paths: Dict[str, Path] = {}
        self.reload()

    def reload(self) -> None:
        self._presets.clear()
        self._preset_paths.clear()

        existing_files = list(self.presets_dir.glob("*.json"))
        # Seed sample preset(s) only on first run when the presets directory is empty
        if not existing_files:
            for name, payload in self.BUILTIN_DEFAULTS.items():
                fpath = self.presets_dir / f"{self._slugify(name)}.json"
                fpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            # Always keep built-in Default (Auto) baseline present on disk
            def_payload = self.BUILTIN_DEFAULTS[self.DEFAULT_PRESET_NAME]
            def_path = self.presets_dir / f"{self._slugify(self.DEFAULT_PRESET_NAME)}.json"
            if not def_path.exists():
                def_path.write_text(json.dumps(def_payload, indent=2), encoding="utf-8")

        for json_file in sorted(self.presets_dir.glob("*.json")):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                name = str(data.get("name") or json_file.stem)
                self._presets[name] = SharedTonalState.from_dict(data)
                self._preset_paths[name] = json_file
            except (OSError, ValueError, TypeError):
                continue

        # Fallback safeguard for protected Default (Auto) baseline
        default_payload = self.BUILTIN_DEFAULTS[self.DEFAULT_PRESET_NAME]
        self._presets[self.DEFAULT_PRESET_NAME] = SharedTonalState.from_dict(default_payload)
        self._preset_paths[self.DEFAULT_PRESET_NAME] = (
            self.presets_dir / f"{self._slugify(self.DEFAULT_PRESET_NAME)}.json"
        )

    @staticmethod
    def _slugify(name: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
        return slug or "preset"

    def is_protected(self, name: str) -> bool:
        return name in self.PROTECTED_PRESETS

    def list_names(self) -> List[str]:
        preferred = [
            self.DEFAULT_PRESET_NAME,
            self.LAST_USED_PRESET_NAME,
        ]
        ordered = [n for n in preferred if n in self._presets]
        others = sorted(n for n in self._presets if n not in ordered)
        return ordered + others

    def get_default_preset(self) -> SharedTonalState:
        return SharedTonalState.from_dict(self.BUILTIN_DEFAULTS[self.DEFAULT_PRESET_NAME])

    def get_preset(self, name: str) -> SharedTonalState:
        if name in self._presets:
            return copy.deepcopy(self._presets[name])
        return self.get_default_preset()

    def update_last_used(self, tonal: SharedTonalState) -> Path:
        """Automatically persist the user's most recent non-default tonal state into 'Last Used'."""
        fpath = self._preset_paths.get(self.LAST_USED_PRESET_NAME) or (
            self.presets_dir / f"{self._slugify(self.LAST_USED_PRESET_NAME)}.json"
        )
        payload = {"name": self.LAST_USED_PRESET_NAME, **tonal.to_dict()}
        fpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._presets[self.LAST_USED_PRESET_NAME] = SharedTonalState.from_dict(payload)
        self._preset_paths[self.LAST_USED_PRESET_NAME] = fpath
        return fpath

    def save_preset(self, name: str, tonal: SharedTonalState) -> Path:
        clean_name = name.strip() or "Untitled Preset"
        if self.is_protected(clean_name):
            raise ValueError(f"'{clean_name}' is a built-in preset and cannot be overwritten.")
        fpath = self._preset_paths.get(clean_name) or (
            self.presets_dir / f"{self._slugify(clean_name)}.json"
        )
        payload = {"name": clean_name, **tonal.to_dict()}
        fpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._presets[clean_name] = SharedTonalState.from_dict(payload)
        self._preset_paths[clean_name] = fpath
        return fpath

    def rename_preset(self, old_name: str, new_name: str) -> str:
        clean_new = new_name.strip()
        if self.is_protected(old_name):
            raise ValueError(f"'{old_name}' cannot be renamed.")
        if old_name not in self._presets:
            raise ValueError(f"Preset '{old_name}' does not exist.")
        if not clean_new:
            raise ValueError("Preset name cannot be empty.")
        if self.is_protected(clean_new):
            raise ValueError(f"'{clean_new}' is reserved.")
        if clean_new != old_name and clean_new in self._presets:
            raise ValueError(f"A preset named '{clean_new}' already exists.")

        tonal = self._presets.pop(old_name)
        old_path = self._preset_paths.pop(old_name, None)
        new_path = self.presets_dir / f"{self._slugify(clean_new)}.json"
        if old_path is not None and old_path.exists() and old_path != new_path:
            old_path.unlink(missing_ok=True)
        payload = {"name": clean_new, **tonal.to_dict()}
        new_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._presets[clean_new] = SharedTonalState.from_dict(payload)
        self._preset_paths[clean_new] = new_path
        return clean_new

    def delete_preset(self, name: str) -> bool:
        if self.is_protected(name) or name not in self._presets:
            return False
        self._presets.pop(name, None)
        fpath = self._preset_paths.pop(name, None)
        if fpath is not None and fpath.exists():
            fpath.unlink(missing_ok=True)
        return True

    def is_modified(self, name: str, tonal: SharedTonalState) -> bool:
        saved = self._presets.get(name)
        if saved is None:
            return True
        return not saved.matches(tonal)
