"""Deterministic Zero-AI OpenCV / NumPy archival restoration pipeline for Kempis Ink.

Evaluation sequence (matching the 6-step LAYOUT -> CLEANUP workflow):
  Stage 1 (5. Paper / Ink — Base):  Grayscale + large-kernel illumination flattening (cached)
  Stage 2 (5. Paper / Ink — Curve): 256-entry cv2.LUT Point Curve + clarity micro-contrast (cached)
  Stage 3 (1. Rotate / 2. Deskew):  90° quadrant turn + fine rotation + non-cropping 4-point
                                    cv2.warpPerspective straightening (cached)
  Stage 4 (3. Crop -> 6. Touch-Up -> 4. Padding):
                                    Crop + ring-sampled paper cleaning + ROI Ink-Boost +
                                    Multiply highlights + uniform pure-white padding (cached)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from state import PageState, ProjectState, normalize_curve_points, project_strokes_to_crop


PROXY_MAX_DIM = 1600

EXPORT_PRESETS: Dict[str, Dict[str, object]] = {
    "archival": {
        "label": "Archival (PNG · 300 PPI)",
        "description": "Lossless archival master",
        "format": "PNG",
        "ext": "png",
        "dpi": 300,
        "scale": 1.0,
        "quality": 100,
    },
    "high": {
        "label": "High (JPG · 300 PPI)",
        "description": "Compact print-ready JPEG",
        "format": "JPEG",
        "ext": "jpg",
        "dpi": 300,
        "scale": 1.0,
        "quality": 92,
    },
    "sharing": {
        "label": "Sharing (JPG · 150 PPI)",
        "description": "50% scaled for web & email",
        "format": "JPEG",
        "ext": "jpg",
        "dpi": 150,
        "scale": 0.5,
        "quality": 88,
    },
}


def load_image_bgr(path: str | Path) -> np.ndarray:
    """Load an image into uint8 BGR safely across Windows/macOS Unicode paths."""
    file_path = Path(path)
    raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
    img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img is not None:
        return img
    # Pillow fallback for unusual TIFF subformats or 16-bit archival scans
    with Image.open(file_path) as pil_img:
        rgb = pil_img.convert("RGB")
        arr = np.array(rgb, dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def build_proxy(img: np.ndarray, max_dim: int = PROXY_MAX_DIM) -> Tuple[np.ndarray, float]:
    """Downscale image to a fast ~1,600px viewport proxy, returning (proxy, scale)."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img.copy(), 1.0
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    proxy = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return proxy, scale


def compute_histogram(gray: np.ndarray) -> np.ndarray:
    """Return smoothed normalized 256-bin luminance histogram in [0.0, 1.0] for the CurveWidget."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float32)
    hist = cv2.GaussianBlur(hist.reshape(1, -1), (5, 1), 0).ravel()
    # Cap at 99.2nd percentile so pure-white paper spikes don't crush ink bars
    cap = float(np.percentile(hist, 99.2))
    if cap <= 0.0:
        cap = float(hist.max()) if hist.max() > 0 else 1.0
    return np.clip(hist / cap, 0.0, 1.0)


def flatten_illumination(gray: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Neutralize uneven sepia aging, corner oxidation stains, and gutter vignettes.

    Uses morphological closing + large-kernel Gaussian background estimation at a
    downsampled scale for O(1) speed at both 1,600px proxy and full archival resolution,
    then divides luminance by the estimated local paper illumination.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return gray.copy()

    h, w = gray.shape[:2]
    work_max = 420
    longest = max(h, w)
    if longest > work_max:
        ds_scale = work_max / float(longest)
        sw = max(16, int(round(w * ds_scale)))
        sh = max(16, int(round(h * ds_scale)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = gray
        sh, sw = small.shape[:2]

    # Morphological closing removes dark ink lines/rules from the background estimate
    close_k = max(5, int(round(max(sh, sw) * 0.032)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    paper_est = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)

    # Large-kernel Gaussian blur smooths across local paper fibers and blotches
    sigma = max(4.0, max(sh, sw) * 0.045)
    bg_small = cv2.GaussianBlur(paper_est.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Floor denominator to prevent pitch-black scanner bed noise from blowing out to white
    np.maximum(bg, 42.0, out=bg)
    gray_f = gray.astype(np.float32)
    divided = np.divide(gray_f, bg, out=bg)
    divided *= 246.0
    np.clip(divided, 0.0, 255.0, out=divided)

    if strength < 0.999:
        gray_f *= 1.0 - strength
        divided *= strength
        gray_f += divided
        np.clip(gray_f, 0.0, 255.0, out=gray_f)
        return gray_f.astype(np.uint8)
    return divided.astype(np.uint8)


def build_curve_lut(curve_points: List[List[float]]) -> np.ndarray:
    """Build a 256-entry uint8 LUT from normalized control points via monotone Hermite spline."""
    pts = normalize_curve_points(curve_points)
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)

    grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    out = np.empty_like(grid)

    out[grid <= xs[0]] = ys[0]
    out[grid >= xs[-1]] = ys[-1]

    mask = (grid > xs[0]) & (grid < xs[-1])
    x_eval = grid[mask]

    if len(xs) == 2:
        dx = max(xs[1] - xs[0], 1e-6)
        t = (x_eval - xs[0]) / dx
        out[mask] = ys[0] + t * (ys[1] - ys[0])
    else:
        # Fritsch-Carlson monotone cubic Hermite interpolation (pure NumPy, zero overshoot)
        n = len(xs)
        h = np.diff(xs)
        delta = np.diff(ys) / np.maximum(h, 1e-6)
        m = np.zeros(n, dtype=np.float64)
        m[0] = delta[0]
        m[-1] = delta[-1]
        for i in range(1, n - 1):
            if delta[i - 1] * delta[i] <= 0.0:
                m[i] = 0.0
            else:
                w1 = 2.0 * h[i] + h[i - 1]
                w2 = h[i] + 2.0 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

        for i in range(n - 1):
            if abs(delta[i]) < 1e-8:
                m[i] = 0.0
                m[i + 1] = 0.0
            else:
                alpha = m[i] / delta[i]
                beta = m[i + 1] / delta[i]
                norm = alpha * alpha + beta * beta
                if norm > 9.0:
                    tau = 3.0 / np.sqrt(norm)
                    m[i] = tau * alpha * delta[i]
                    m[i + 1] = tau * beta * delta[i]

        idx = np.clip(np.searchsorted(xs, x_eval, side="right") - 1, 0, n - 2)
        hi = np.maximum(h[idx], 1e-6)
        t = (x_eval - xs[idx]) / hi
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        out[mask] = (
            h00 * ys[idx]
            + h10 * hi * m[idx]
            + h01 * ys[idx + 1]
            + h11 * hi * m[idx + 1]
        )

    lut = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return lut


def apply_clarity(gray: np.ndarray, clarity: int) -> np.ndarray:
    """Apply resolution-scaled local micro-contrast without tainting pure #FFFFFF paper."""
    if clarity <= 0:
        return gray
    h, w = gray.shape[:2]
    sigma = max(1.0, max(h, w) * 0.0055)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    amount = (float(clarity) / 100.0) * 1.35
    gray_f = gray.astype(np.float32)
    diff = blur.astype(np.float32)
    np.subtract(gray_f, diff, out=diff)
    diff *= amount
    gray_f += diff
    np.clip(gray_f, 0.0, 255.0, out=gray_f)
    return gray_f.astype(np.uint8)


def detect_spine_x(raw_bgr_or_gray: np.ndarray) -> float:
    """Locate the center binding valley X coordinate in [0.38, 0.62] for Left/Right Page auto-crop."""
    if raw_bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(raw_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = raw_bgr_or_gray
    h, w = gray.shape[:2]
    if w < 16 or h < 16:
        return 0.50

    x_start = int(round(w * 0.38))
    x_end = max(x_start + 2, int(round(w * 0.62)))
    y_start = int(round(h * 0.10))
    y_end = max(y_start + 2, int(round(h * 0.90)))
    roi = gray[y_start:y_end, x_start:x_end]

    # 70th-percentile along columns ignores horizontal lines of handwriting while locking onto
    # full-height vertical spine shadows/creases; blended with mean luminance for smooth valleys.
    p70 = np.percentile(roi, 70, axis=0).astype(np.float32)
    mean_col = roi.mean(axis=0).astype(np.float32)
    profile = 0.65 * p70 + 0.35 * mean_col

    k = max(5, int(round(len(profile) * 0.06)) | 1)
    smooth = cv2.GaussianBlur(profile.reshape(1, -1), (k, 1), 0).ravel()

    xs_norm = (x_start + np.arange(len(smooth), dtype=np.float32)) / float(w)
    # Gentle tie-breaker toward 0.50 so uniform single-page scans default cleanly to center
    penalized = smooth + 6.0 * np.square((xs_norm - 0.50) / 0.12)
    rel_idx = int(np.argmin(penalized))
    return round(float(xs_norm[rel_idx]), 4)


def auto_detect_crop_box(gray: np.ndarray) -> List[float]:
    """Detect the paper leaf bounding box inside dark scanner borders (normalized [x0,y0,x1,y1])."""
    h, w = gray.shape[:2]
    # Paper is bright after flattening/tonal curve; dark scanner edges are < 60
    paper_mask = (gray > 75).astype(np.uint8) * 255
    k = max(5, int(round(min(h, w) * 0.015)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    cleaned = cv2.morphologyEx(paper_mask, cv2.MORPH_OPEN, kernel)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if num_labels <= 1:
        return [0.02, 0.02, 0.98, 0.98]

    # Pick largest bright paper component
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    x = stats[best, cv2.CC_STAT_LEFT]
    y = stats[best, cv2.CC_STAT_TOP]
    bw = stats[best, cv2.CC_STAT_WIDTH]
    bh = stats[best, cv2.CC_STAT_HEIGHT]

    # Slight 0.5% inset to drop residual dark edge fringe
    x0 = max(0.0, (x / float(w)) + 0.005)
    y0 = max(0.0, (y / float(h)) + 0.005)
    x1 = min(1.0, ((x + bw) / float(w)) - 0.005)
    y1 = min(1.0, ((y + bh) / float(h)) - 0.005)
    if x1 - x0 < 0.1 or y1 - y0 < 0.1:
        return [0.02, 0.02, 0.98, 0.98]
    return [round(float(x0), 4), round(float(y0), 4), round(float(x1), 4), round(float(y1), 4)]


def auto_detect_half_page_crop(
    tonal_gray: np.ndarray,
    raw_bgr_or_gray: np.ndarray,
    side: str,
) -> List[float]:
    """Detect a Left Page or Right Page crop box snapping cleanly to the spine valley and outer paper bounds."""
    _h, w = tonal_gray.shape[:2]
    spine_x = detect_spine_x(raw_bgr_or_gray)
    spine_col = int(np.clip(round(spine_x * w), 8, max(9, w - 8)))

    if side == "left":
        half_gray = tonal_gray[:, :spine_col]
        hx0, hy0, _, hy1 = auto_detect_crop_box(half_gray)
        x0 = round(float(hx0 * spine_x), 4)
        x1 = round(float(spine_x), 4)
    else:
        half_gray = tonal_gray[:, spine_col:]
        _, hy0, hx1, hy1 = auto_detect_crop_box(half_gray)
        span = 1.0 - spine_x
        x0 = round(float(spine_x), 4)
        x1 = round(float(spine_x + hx1 * span), 4)

    if x1 - x0 < 0.08:
        return [0.0, 0.0, 0.50, 1.0] if side == "left" else [0.50, 0.0, 1.0, 1.0]
    return [x0, round(float(hy0), 4), x1, round(float(hy1), 4)]


def is_valid_perspective_quad(quad: List[List[float]]) -> bool:
    """Return True if [TL, TR, BR, BL] forms a non-self-intersecting clockwise convex quad."""
    if len(quad) < 4:
        return False
    pts = np.array(quad[:4], dtype=np.float32)
    if not cv2.isContourConvex(pts):
        return False
    # Signed shoelace area in screen coordinates (+Y down): clockwise TL->TR->BR->BL is positive
    x = pts[:, 0]
    y = pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return signed_area > 0.004


def compute_perspective_transform(
    w: int,
    h: int,
    page: PageState,
) -> Optional[Tuple[np.ndarray, int, int]]:
    """Compute non-cropping homography matrix & (out_w, out_h) matching apply_deskew_and_perspective."""
    if not (page.has_custom_perspective() and is_valid_perspective_quad(page.perspective_quad)):
        return None
    pts_src = np.array(
        [[pt[0] * w, pt[1] * h] for pt in page.perspective_quad[:4]], dtype=np.float32
    )
    cx = float(np.mean(pts_src[:, 0]))
    cy = float(np.mean(pts_src[:, 1]))
    top_w = float(np.linalg.norm(pts_src[1] - pts_src[0]))
    bot_w = float(np.linalg.norm(pts_src[2] - pts_src[3]))
    left_h = float(np.linalg.norm(pts_src[3] - pts_src[0]))
    right_h = float(np.linalg.norm(pts_src[2] - pts_src[1]))
    rect_w = max(16.0, 0.5 * (top_w + bot_w))
    rect_h = max(16.0, 0.5 * (left_h + right_h))

    pts_dst = np.array(
        [
            [cx - 0.5 * rect_w, cy - 0.5 * rect_h],
            [cx + 0.5 * rect_w, cy - 0.5 * rect_h],
            [cx + 0.5 * rect_w, cy + 0.5 * rect_h],
            [cx - 0.5 * rect_w, cy + 0.5 * rect_h],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(pts_src, pts_dst)

    img_corners = np.array(
        [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
        dtype=np.float64,
    )
    denoms = homography[2, 0] * img_corners[:, 0] + homography[2, 1] * img_corners[:, 1] + homography[2, 2]
    if bool(np.all(denoms > 0.22)):
        warped_corners = cv2.perspectiveTransform(
            img_corners.reshape(1, 4, 2).astype(np.float32), homography
        ).reshape(4, 2)
        min_x = float(np.clip(np.min(warped_corners[:, 0]), -0.25 * w, 0.0))
        min_y = float(np.clip(np.min(warped_corners[:, 1]), -0.25 * h, 0.0))
        max_x = float(np.clip(np.max(warped_corners[:, 0]), float(w), 1.25 * w))
        max_y = float(np.clip(np.max(warped_corners[:, 1]), float(h), 1.25 * h))
        out_w = max(32, int(round(max_x - min_x)))
        out_h = max(32, int(round(max_y - min_y)))
        shift = np.array(
            [[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        full_h_mat = shift @ homography
    else:
        out_w, out_h = w, h
        full_h_mat = homography
    return full_h_mat, out_w, out_h


def compute_fine_rotation_transform(
    w: int,
    h: int,
    angle_deg: float,
) -> Optional[Tuple[np.ndarray, int, int]]:
    """Compute non-cropping affine rotation matrix & expanded (out_w, out_h) for fine deskew."""
    if abs(angle_deg) <= 1e-3 or w <= 0 or h <= 0:
        return None
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle_deg), 1.0)
    cos_a = abs(float(mat[0, 0]))
    sin_a = abs(float(mat[0, 1]))
    out_w = max(1, int(round(w * cos_a + h * sin_a)))
    out_h = max(1, int(round(w * sin_a + h * cos_a)))
    mat[0, 2] += (out_w - w) * 0.5
    mat[1, 2] += (out_h - h) * 0.5
    return mat, out_w, out_h


def apply_deskew_and_perspective(
    leaf: np.ndarray,
    page: PageState,
    apply_perspective: bool = True,
) -> np.ndarray:
    """Apply 90° quadrant turn, non-cropping fine rotation, and non-cropping 4-point perspective warp."""
    out = leaf

    # 1. Exact lossless 90° quadrant turn
    quad_rot = int(page.rotate_quadrants) % 4
    if quad_rot == 1:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif quad_rot == 2:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif quad_rot == 3:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    h, w = out.shape[:2]
    border_val = (255, 255, 255) if out.ndim == 3 else 255

    # 2. Non-cropping fine rotation (-15°..+15°) around image center
    rot = compute_fine_rotation_transform(w, h, page.deskew_angle)
    if rot is not None:
        mat, out_w, out_h = rot
        out = cv2.warpAffine(
            out,
            mat,
            (out_w, out_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )
        h, w = out.shape[:2]

    # 3. Non-cropping 4-point reference quad perspective straightening
    if apply_perspective:
        persp = compute_perspective_transform(w, h, page)
        if persp is not None:
            full_h_mat, out_w, out_h = persp
            out = cv2.warpPerspective(
                out,
                full_h_mat,
                (out_w, out_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_val,
            )

    return out


def apply_crop(leaf: np.ndarray, crop_box: List[float]) -> np.ndarray:
    h, w = leaf.shape[:2]
    x0 = int(round(np.clip(crop_box[0], 0.0, 1.0) * w))
    y0 = int(round(np.clip(crop_box[1], 0.0, 1.0) * h))
    x1 = int(round(np.clip(crop_box[2], 0.0, 1.0) * w))
    y1 = int(round(np.clip(crop_box[3], 0.0, 1.0) * h))
    if x1 - x0 < 8 or y1 - y0 < 8 or (x0 == 0 and y0 == 0 and x1 == w and y1 == h):
        return leaf
    return leaf[y0:y1, x0:x1].copy()


def _rasterize_strokes(shape: Tuple[int, int], strokes: List[Dict]) -> Tuple[np.ndarray, int]:
    """Rasterize normalized brush strokes onto a uint8 mask matching shape (h, w)."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    max_radius_px = 3
    longest = max(h, w)
    max_span = longest * 6
    for stroke in strokes:
        pts = stroke.get("points") or []
        if not pts:
            continue
        r_norm = float(stroke.get("radius", 0.015))
        r_px = max(2, int(round(r_norm * longest)))
        r_margin = (r_px / float(max(1, longest))) + 0.02
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        if (
            max(xs) < -r_margin
            or min(xs) > 1.0 + r_margin
            or max(ys) < -r_margin
            or min(ys) > 1.0 + r_margin
        ):
            continue
        max_radius_px = max(max_radius_px, r_px)
        pixel_pts = [
            (
                int(round(np.clip(float(p[0]) * (w - 1), -max_span, max_span))),
                int(round(np.clip(float(p[1]) * (h - 1), -max_span, max_span))),
            )
            for p in pts
        ]
        if len(pixel_pts) == 1:
            cv2.circle(mask, pixel_pts[0], r_px, 255, thickness=-1, lineType=cv2.LINE_AA)
        else:
            for p0, p1 in zip(pixel_pts[:-1], pixel_pts[1:]):
                cv2.line(mask, p0, p1, 255, thickness=r_px * 2, lineType=cv2.LINE_AA)
    return mask, max_radius_px


HIGHLIGHT_ALPHA = 0.30
HIGHLIGHT_PALETTE_RGB: Dict[str, Tuple[int, int, int]] = {
    "yellow": (255, 232, 20),
    "orange": (255, 148, 36),
    "red": (255, 86, 86),
}


def apply_inpaint_strokes(leaf: np.ndarray, strokes: List[Dict]) -> np.ndarray:
    """Clean Paper brush: replace blemishes/borders using bright neighboring paper without smearing dark ink."""
    if not strokes:
        return leaf
    h, w = leaf.shape[:2]
    mask, max_r = _rasterize_strokes((h, w), strokes)
    if not np.any(mask):
        return leaf

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return leaf

    out_f = leaf.astype(np.float32)
    ring_pad = max(8, int(round(max_r * 0.85)))
    dil_k = max(5, (ring_pad // 2) * 2 + 1)
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))

    for lbl in range(1, num_labels):
        rx = int(stats[lbl, cv2.CC_STAT_LEFT])
        ry = int(stats[lbl, cv2.CC_STAT_TOP])
        rw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        rh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        bx0 = max(0, rx - ring_pad)
        by0 = max(0, ry - ring_pad)
        bx1 = min(w, rx + rw + ring_pad)
        by1 = min(h, ry + rh + ring_pad)

        comp_mask = ((labels[by0:by1, bx0:bx1] == lbl).astype(np.uint8)) * 255
        dilated = cv2.dilate(comp_mask, dil_kernel)
        global_mask_roi = mask[by0:by1, bx0:bx1]
        ring_bool = (dilated > 0) & (global_mask_roi == 0)

        roi = out_f[by0:by1, bx0:bx1]
        ring_vals = roi[ring_bool]
        if ring_vals.size > 0:
            # Sample only the bright paper pixels in the surrounding ring, ignoring adjacent ink lines
            hi_cut = float(np.percentile(ring_vals, 70))
            paper_vals = ring_vals[ring_vals >= hi_cut]
            fill_val = float(np.median(paper_vals)) if paper_vals.size > 0 else float(np.percentile(ring_vals, 85))
        else:
            fill_val = 255.0

        alpha = np.clip(cv2.GaussianBlur(comp_mask.astype(np.float32), (3, 3), 0.7) / 255.0, 0.0, 1.0)
        out_f[by0:by1, bx0:bx1] = roi * (1.0 - alpha) + fill_val * alpha

    return np.clip(out_f, 0.0, 255.0).astype(np.uint8)


def apply_ink_boost_strokes(leaf: np.ndarray, strokes: List[Dict]) -> np.ndarray:
    """Locally darken faint witness signatures while leaving pure #FFFFFF paper untouched."""
    if not strokes:
        return leaf
    h, w = leaf.shape[:2]
    longest = max(h, w)
    max_span = longest * 6
    out_f: Optional[np.ndarray] = None

    for stroke in strokes:
        pts = stroke.get("points") or []
        if not pts:
            continue
        r_norm = float(stroke.get("radius", 0.015))
        r_px = max(2, int(round(r_norm * longest)))
        r_margin = (r_px / float(max(1, longest))) + 0.02
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        if (
            max(xs) < -r_margin
            or min(xs) > 1.0 + r_margin
            or max(ys) < -r_margin
            or min(ys) > 1.0 + r_margin
        ):
            continue
        feather = max(3, int(round(r_px * 0.45)) | 1)
        pad = r_px + feather + 2
        pxs = [int(round(np.clip(x * (w - 1), -max_span, max_span))) for x in xs]
        pys = [int(round(np.clip(y * (h - 1), -max_span, max_span))) for y in ys]
        x0 = max(0, min(pxs) - pad)
        y0 = max(0, min(pys) - pad)
        x1 = min(w, max(pxs) + pad + 1)
        y1 = min(h, max(pys) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue

        mask_roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        local_pts = [(px - x0, py - y0) for px, py in zip(pxs, pys)]
        if len(local_pts) == 1:
            cv2.circle(mask_roi, local_pts[0], r_px, 255, thickness=-1, lineType=cv2.LINE_AA)
        else:
            for p0, p1 in zip(local_pts[:-1], local_pts[1:]):
                cv2.line(mask_roi, p0, p1, 255, thickness=r_px * 2, lineType=cv2.LINE_AA)
        if not np.any(mask_roi):
            continue

        if out_f is None:
            out_f = leaf.astype(np.float32)
        strength = float(np.clip(stroke.get("strength", 0.55), 0.05, 1.0))
        alpha = cv2.GaussianBlur(mask_roi.astype(np.float32) / 255.0, (feather, feather), 0)
        # Gamma darkening (>1.0) preserves 1.0 (#FFFFFF) and deepens mid-grey faint ink
        gamma = 1.0 + 2.2 * strength
        roi_f = out_f[y0:y1, x0:x1]
        darkened = 255.0 * np.power(np.clip(roi_f / 255.0, 0.0, 1.0), gamma)
        out_f[y0:y1, x0:x1] = roi_f * (1.0 - alpha) + darkened * alpha

    if out_f is None:
        return leaf
    return np.clip(out_f, 0.0, 255.0).astype(np.uint8)


def apply_highlight_strokes(leaf: np.ndarray, strokes: List[Dict]) -> np.ndarray:
    """Composite translucent (30%) color highlighter lines & boxes using Multiply blending so black ink stays crisp."""
    if not strokes:
        return leaf
    h, w = leaf.shape[:2]
    longest = max(h, w)
    color_masks: Dict[str, np.ndarray] = {}

    for stroke in strokes:
        color_key = str(stroke.get("color", "yellow")).lower()
        if color_key not in HIGHLIGHT_PALETTE_RGB:
            color_key = "yellow"

        max_span = longest * 6
        shape = str(stroke.get("shape", "line")).lower()
        if shape == "box":
            bx0, by0, bx1, by1 = stroke.get("box", [0.0, 0.0, 0.0, 0.0])
            x0_n, x1_n = min(float(bx0), float(bx1)), max(float(bx0), float(bx1))
            y0_n, y1_n = min(float(by0), float(by1)), max(float(by0), float(by1))
            r_px = max(2, int(round(float(stroke.get("radius", 0.016)) * longest)))
            r_margin = 0.01 if bool(stroke.get("fill", False)) else (r_px / float(max(1, longest))) + 0.02
            if x1_n < -r_margin or x0_n > 1.0 + r_margin or y1_n < -r_margin or y0_n > 1.0 + r_margin:
                continue
            m = color_masks.get(color_key)
            if m is None:
                m = np.zeros((h, w), dtype=np.uint8)
                color_masks[color_key] = m
            px0 = int(round(np.clip(x0_n * (w - 1), -max_span, max_span)))
            py0 = int(round(np.clip(y0_n * (h - 1), -max_span, max_span)))
            px1 = int(round(np.clip(x1_n * (w - 1), -max_span, max_span)))
            py1 = int(round(np.clip(y1_n * (h - 1), -max_span, max_span)))
            if bool(stroke.get("fill", False)):
                cv2.rectangle(m, (px0, py0), (px1, py1), 255, thickness=-1)
            else:
                cv2.rectangle(m, (px0, py0), (px1, py1), 255, thickness=r_px * 2, lineType=cv2.LINE_AA)
        else:
            p0 = stroke.get("p0")
            p1 = stroke.get("p1")
            if not p0 or not p1:
                pts = stroke.get("points") or []
                if len(pts) >= 2:
                    p0, p1 = pts[0], pts[-1]
                elif len(pts) == 1:
                    p0 = p1 = pts[0]
                else:
                    continue
            x0_n, y0_n = float(p0[0]), float(p0[1])
            x1_n, y1_n = float(p1[0]), float(p1[1])
            r_px = max(2, int(round(float(stroke.get("radius", 0.016)) * longest)))
            r_margin = (r_px / float(max(1, longest))) + 0.02
            if (
                max(x0_n, x1_n) < -r_margin
                or min(x0_n, x1_n) > 1.0 + r_margin
                or max(y0_n, y1_n) < -r_margin
                or min(y0_n, y1_n) > 1.0 + r_margin
            ):
                continue
            m = color_masks.get(color_key)
            if m is None:
                m = np.zeros((h, w), dtype=np.uint8)
                color_masks[color_key] = m
            px0 = int(round(np.clip(x0_n * (w - 1), -max_span, max_span)))
            py0 = int(round(np.clip(y0_n * (h - 1), -max_span, max_span)))
            px1 = int(round(np.clip(x1_n * (w - 1), -max_span, max_span)))
            py1 = int(round(np.clip(y1_n * (h - 1), -max_span, max_span)))
            cv2.line(m, (px0, py0), (px1, py1), 255, thickness=r_px * 2, lineType=cv2.LINE_AA)

    active_masks = [(ck, m) for ck, m in color_masks.items() if np.any(m)]
    if not active_masks:
        return leaf

    base_bgr = cv2.cvtColor(leaf, cv2.COLOR_GRAY2BGR) if leaf.ndim == 2 else leaf
    out_f = base_bgr.astype(np.float32) / 255.0

    for color_key, m in active_masks:
        r_c, g_c, b_c = HIGHLIGHT_PALETTE_RGB[color_key]
        color_bgr = np.array([b_c, g_c, r_c], dtype=np.float32) / 255.0
        alpha = (m.astype(np.float32) / 255.0)[:, :, None] * HIGHLIGHT_ALPHA
        # Multiply blend tints bright paper cleanly while keeping black ink completely crisp
        out_f = out_f * (1.0 - alpha * (1.0 - color_bgr.reshape(1, 1, 3)))

    return np.clip(out_f * 255.0, 0.0, 255.0).astype(np.uint8)


def apply_white_margins(leaf: np.ndarray, margin_px: int, scale_factor: float) -> np.ndarray:
    """Add uniform pure-white (#FFFFFF) print padding around the squared leaf."""
    if margin_px <= 0:
        return leaf
    m = max(1, int(round(margin_px * scale_factor)))
    border_val = (255, 255, 255) if leaf.ndim == 3 else 255
    return cv2.copyMakeBorder(leaf, m, m, m, m, cv2.BORDER_CONSTANT, value=border_val)


@dataclass
class RenderResult:
    """Packaged viewport render output for CanvasView."""

    after_gray: np.ndarray
    before_bgr: np.ndarray
    histogram: np.ndarray
    stage_cache_hits: Dict[str, bool]
    ink_usage_pct: int = 100


class PipelineEngine:
    """Stateful multi-stage cached OpenCV engine for instant ~1,600px previews & 300 PPI export."""

    def __init__(self) -> None:
        self.source_path: str = ""
        self.full_bgr: Optional[np.ndarray] = None
        self.proxy_bgr: Optional[np.ndarray] = None
        self.proxy_scale: float = 1.0

        # Stage caches (proxy mode)
        self._proxy_gray: Optional[np.ndarray] = None
        self._s1_key: Optional[str] = None
        self._s1_gray: Optional[np.ndarray] = None
        self._s1_hist: Optional[np.ndarray] = None

        self._s2_key: Optional[str] = None
        self._s2_gray: Optional[np.ndarray] = None

        self._s3_key: Optional[str] = None
        self._s3_leaf: Optional[np.ndarray] = None
        self._s3_unwarped_key: Optional[str] = None
        self._s3_unwarped_leaf: Optional[np.ndarray] = None

        self._s4_base_key: Optional[str] = None
        self._s4_base_gray: Optional[np.ndarray] = None
        self._s4_view_key: Optional[str] = None
        self._s4_view_img: Optional[np.ndarray] = None
        self._s4_ink_pct: int = 100

        self._before_key: Optional[str] = None
        self._before_bgr: Optional[np.ndarray] = None

        self._proxy_raw_ink_sum: float = 0.0
        self._ink_integral_key: Optional[str] = None
        self._ink_integral: Optional[np.ndarray] = None
        self._ink_integral_shape: Tuple[int, int] = (0, 0)

    def load_file(self, path: str | Path) -> Tuple[int, int]:
        """Load full-resolution image and prebuild ~1,600px proxy; clears stage caches."""
        path_str = str(Path(path))
        self.full_bgr = load_image_bgr(path_str)
        self.proxy_bgr, self.proxy_scale = build_proxy(self.full_bgr, PROXY_MAX_DIM)
        raw_gray = cv2.cvtColor(self.proxy_bgr, cv2.COLOR_BGR2GRAY)
        self._proxy_raw_ink_sum = float(raw_gray.size * 255 - int(np.sum(raw_gray, dtype=np.uint64)))
        self.source_path = path_str
        self.invalidate_cache()
        self._proxy_gray = raw_gray
        h, w = self.full_bgr.shape[:2]
        return w, h

    def invalidate_cache(self) -> None:
        self._proxy_gray = None
        self._s1_key = None
        self._s1_gray = None
        self._s1_hist = None
        self._s2_key = None
        self._s2_gray = None
        self._s3_key = None
        self._s3_leaf = None
        self._s3_unwarped_key = None
        self._s3_unwarped_leaf = None
        self._s4_base_key = None
        self._s4_base_gray = None
        self._s4_view_key = None
        self._s4_view_img = None
        self._before_key = None
        self._before_bgr = None
        self._ink_integral_key = None
        self._ink_integral = None
        self._ink_integral_shape = (0, 0)

    def _run_stage1(
        self, src_bgr: np.ndarray, state: ProjectState, use_cache: bool
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        flatten_on = state.shared_tonal.flatten_illumination
        strength = state.shared_tonal.flatten_strength if flatten_on else 0.0
        key = f"{self.source_path}|s1|{flatten_on}|{strength:.4f}"

        if use_cache and self._s1_key == key and self._s1_gray is not None and self._s1_hist is not None:
            return self._s1_gray, self._s1_hist, True

        if use_cache and src_bgr is self.proxy_bgr:
            if self._proxy_gray is None:
                self._proxy_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
            gray = self._proxy_gray
        else:
            gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
        out = flatten_illumination(gray, strength) if flatten_on else gray
        hist = compute_histogram(out) if use_cache else np.empty(0, dtype=np.float32)

        if use_cache:
            self._s1_key = key
            self._s1_gray = out
            self._s1_hist = hist
            self._s2_key = None
            self._s3_key = None
            self._s3_unwarped_key = None
            self._s4_base_key = None
            self._s4_view_key = None
        return out, hist, False

    def _run_stage2(
        self, s1_gray: np.ndarray, state: ProjectState, use_cache: bool
    ) -> Tuple[np.ndarray, bool]:
        curve_pts = normalize_curve_points(state.shared_tonal.curve_points)
        clarity = state.shared_tonal.clarity
        key = json.dumps([self._s1_key, curve_pts, clarity])

        if use_cache and self._s2_key == key and self._s2_gray is not None:
            return self._s2_gray, True

        lut = build_curve_lut(curve_pts)
        out = cv2.LUT(s1_gray, lut)
        if clarity > 0:
            out = apply_clarity(out, clarity)

        if use_cache:
            self._s2_key = key
            self._s2_gray = out
            self._s3_key = None
            self._s3_unwarped_key = None
            self._s4_base_key = None
            self._s4_view_key = None
        return out, False

    def _run_stage3(
        self,
        s2_gray: np.ndarray,
        state: ProjectState,
        use_cache: bool,
        skip_perspective_warp: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        page = state.page
        key = json.dumps(
            [
                self._s2_key,
                skip_perspective_warp,
                int(page.rotate_quadrants) % 4,
                round(page.deskew_angle, 3),
                page.perspective_quad if not skip_perspective_warp else None,
            ]
        )
        if use_cache:
            if skip_perspective_warp:
                if self._s3_unwarped_key == key and self._s3_unwarped_leaf is not None:
                    return self._s3_unwarped_leaf, True
            elif self._s3_key == key and self._s3_leaf is not None:
                return self._s3_leaf, True

        warped = apply_deskew_and_perspective(
            s2_gray,
            page,
            apply_perspective=not skip_perspective_warp,
        )
        if use_cache:
            if skip_perspective_warp:
                self._s3_unwarped_key = key
                self._s3_unwarped_leaf = warped
            else:
                self._s3_key = key
                self._s3_leaf = warped
                self._s4_base_key = None
                self._s4_view_key = None
        return warped, False

    @staticmethod
    def _run_stage4_base(leaf: np.ndarray, page: PageState) -> Tuple[np.ndarray, float]:
        out = apply_crop(leaf, page.crop_box)
        lh, lw = leaf.shape[:2]
        ch, cw = out.shape[:2]
        r_scale = max(lw, lh) / max(1.0, float(max(cw, ch)))
        if page.inpaint_strokes:
            out = apply_inpaint_strokes(
                out, project_strokes_to_crop(page.inpaint_strokes, page.crop_box, r_scale)
            )
        if page.ink_boost_strokes:
            out = apply_ink_boost_strokes(
                out, project_strokes_to_crop(page.ink_boost_strokes, page.crop_box, r_scale)
            )
        return out, r_scale

    def _run_stage4(
        self,
        leaf: np.ndarray,
        state: ProjectState,
        scale_factor: float,
        add_margins: bool = True,
        apply_highlights: Optional[bool] = None,
    ) -> np.ndarray:
        page = state.page
        out, r_scale = self._run_stage4_base(leaf, page)
        want_hl = page.show_highlights if apply_highlights is None else bool(apply_highlights)
        if want_hl and page.highlight_strokes:
            out = apply_highlight_strokes(
                out, project_strokes_to_crop(page.highlight_strokes, page.crop_box, r_scale)
            )

        if add_margins:
            out = apply_white_margins(out, page.margin_px, scale_factor)
        return out

    def _run_cached_proxy_stage4_no_margins(
        self,
        s3_leaf: np.ndarray,
        state: ProjectState,
    ) -> Tuple[np.ndarray, int]:
        """Evaluate & cache proxy Stage 4 (crop + clean + ink boost + highlights + ink delta) before padding."""
        page = state.page
        base_key = json.dumps(
            [self._s3_key, page.crop_box, page.inpaint_strokes, page.ink_boost_strokes]
        )
        if self._s4_base_key == base_key and self._s4_base_gray is not None:
            base_gray = self._s4_base_gray
            lh, lw = s3_leaf.shape[:2]
            ch, cw = base_gray.shape[:2]
            r_scale = max(lw, lh) / max(1.0, float(max(cw, ch)))
        else:
            base_gray, r_scale = self._run_stage4_base(s3_leaf, page)
            self._s4_base_key = base_key
            self._s4_base_gray = base_gray
            self._s4_view_key = None

        want_hl = bool(page.show_highlights and page.highlight_strokes)
        view_key = json.dumps([base_key, want_hl, page.highlight_strokes if want_hl else None])
        if self._s4_view_key == view_key and self._s4_view_img is not None:
            return self._s4_view_img, self._s4_ink_pct

        if want_hl:
            view_img = apply_highlight_strokes(
                base_gray,
                project_strokes_to_crop(page.highlight_strokes, page.crop_box, r_scale),
            )
        else:
            view_img = base_gray
        ink_pct = self.estimate_ink_usage(self._proxy_raw_ink_sum, view_img)
        self._s4_view_key = view_key
        self._s4_view_img = view_img
        self._s4_ink_pct = ink_pct
        return view_img, ink_pct

    @staticmethod
    def estimate_ink_usage(raw_ink_sum: float, restored_no_margins: np.ndarray) -> int:
        """Estimate % printer ink usage vs. printing the unaltered original image (100% = untouched)."""
        if raw_ink_sum <= 1.0:
            return 0
        gray = (
            cv2.cvtColor(restored_no_margins, cv2.COLOR_BGR2GRAY)
            if restored_no_margins.ndim == 3
            else restored_no_margins
        )
        restored_ink = float(gray.size * 255 - int(np.sum(gray, dtype=np.uint64)))
        usage = (restored_ink / raw_ink_sum) * 100.0
        return max(0, int(round(usage)))

    def estimate_crop_ink_usage(self, state: ProjectState) -> Optional[int]:
        """O(1) live Ink Usage % estimate while dragging crop handles using cached 2D integral."""
        if self.proxy_bgr is None or self._proxy_raw_ink_sum <= 1.0:
            return None
        s1_gray, _, _ = self._run_stage1(self.proxy_bgr, state, use_cache=True)
        s2_gray, _ = self._run_stage2(s1_gray, state, use_cache=True)
        s3_leaf, _ = self._run_stage3(s2_gray, state, use_cache=True, skip_perspective_warp=False)
        integral_key = self._s3_key
        if self._ink_integral is None or self._ink_integral_key != integral_key:
            ink_map = cv2.subtract(255, s3_leaf)
            self._ink_integral = cv2.integral(ink_map, sdepth=cv2.CV_64F)
            self._ink_integral_shape = s3_leaf.shape[:2]
            self._ink_integral_key = integral_key
        h, w = self._ink_integral_shape
        x0, y0, x1, y1 = state.page.crop_box
        ix0 = int(np.clip(round(x0 * w), 0, w))
        iy0 = int(np.clip(round(y0 * h), 0, h))
        ix1 = int(np.clip(round(x1 * w), 0, w))
        iy1 = int(np.clip(round(y1 * h), 0, h))
        if ix1 - ix0 < 8 or iy1 - iy0 < 8:
            ix0, iy0, ix1, iy1 = 0, 0, w, h
        integ = self._ink_integral
        restored_ink = float(integ[iy1, ix1] - integ[iy0, ix1] - integ[iy1, ix0] + integ[iy0, ix0])
        return max(0, int(round((restored_ink / self._proxy_raw_ink_sum) * 100.0)))

    def estimate_output_dimensions(self, state: ProjectState) -> Optional[Tuple[int, int]]:
        """Return exact (width, height) pixels of the final rendered output for current geometry."""
        if self.full_bgr is None:
            return None
        fh, fw = self.full_bgr.shape[:2]
        page = state.page
        quad_rot = int(page.rotate_quadrants) % 4
        w, h = (fh, fw) if (quad_rot % 2 == 1) else (fw, fh)
        rot = compute_fine_rotation_transform(w, h, page.deskew_angle)
        if rot is not None:
            _, w, h = rot
        persp = compute_perspective_transform(w, h, page)
        if persp is not None:
            _, w, h = persp
        x0 = int(round(np.clip(page.crop_box[0], 0.0, 1.0) * w))
        y0 = int(round(np.clip(page.crop_box[1], 0.0, 1.0) * h))
        x1 = int(round(np.clip(page.crop_box[2], 0.0, 1.0) * w))
        y1 = int(round(np.clip(page.crop_box[3], 0.0, 1.0) * h))
        if (x1 - x0) >= 8 and (y1 - y0) >= 8:
            w, h = x1 - x0, y1 - y0
        if page.margin_px > 0:
            m = max(1, int(round(page.margin_px)))
            w += 2 * m
            h += 2 * m
        return w, h

    def _build_matching_before(
        self,
        src_bgr: np.ndarray,
        state: ProjectState,
        active_panel: str,
        scale_factor: float,
    ) -> np.ndarray:
        """Build & cache a geometry-aligned raw scan buffer for Before/After wipe & Backspace flash."""
        page = state.page
        if active_panel == "deskew":
            mode = "deskew"
        elif active_panel in ("rotate", "crop"):
            mode = "rotate_or_crop"
        else:
            mode = "final"

        use_cache = src_bgr is self.proxy_bgr
        key = ""
        if use_cache:
            key = json.dumps(
                [
                    self.source_path,
                    mode,
                    int(page.rotate_quadrants) % 4,
                    round(page.deskew_angle, 3),
                    None if mode == "deskew" else page.perspective_quad,
                    page.crop_box if mode == "final" else None,
                    int(page.margin_px) if mode == "final" else 0,
                    round(scale_factor, 6),
                ]
            )
            if self._before_key == key and self._before_bgr is not None:
                return self._before_bgr

        if mode == "deskew":
            out = apply_deskew_and_perspective(src_bgr, page, apply_perspective=False)
        elif mode == "rotate_or_crop":
            out = apply_deskew_and_perspective(src_bgr, page, apply_perspective=True)
        else:
            warped = apply_deskew_and_perspective(src_bgr, page, apply_perspective=True)
            cropped = apply_crop(warped, page.crop_box)
            out = apply_white_margins(cropped, page.margin_px, scale_factor)

        if use_cache:
            self._before_key = key
            self._before_bgr = out
        return out

    def detect_half_page_crop(self, state: ProjectState, side: str) -> Optional[List[float]]:
        """Compute a Left Page or Right Page crop box in the current deskewed/warped space."""
        if self.proxy_bgr is None:
            return None
        s1_gray, _, _ = self._run_stage1(self.proxy_bgr, state, use_cache=True)
        s2_gray, _ = self._run_stage2(s1_gray, state, use_cache=True)
        s3_toned, _ = self._run_stage3(s2_gray, state, use_cache=True, skip_perspective_warp=False)
        raw_warped = self._build_matching_before(self.proxy_bgr, state, "crop", self.proxy_scale)
        return auto_detect_half_page_crop(s3_toned, raw_warped, side=side)

    def render_preview(
        self,
        state: ProjectState,
        active_panel: str = "",
    ) -> Optional[RenderResult]:
        """Render the cached ~1,600px live viewport preview for the active panel."""
        if self.proxy_bgr is None:
            return None

        s1_gray, hist, hit1 = self._run_stage1(self.proxy_bgr, state, use_cache=True)
        s2_gray, hit2 = self._run_stage2(s1_gray, state, use_cache=True)

        # Context-sensitive framing previews:
        # - 1. Rotate: rotated + perspective-corrected sheet before crop/padding, against static orthogonal grid
        # - 2. Deskew: rotated sheet before 4-pin warp so reference corners & distorting grid stay anchored
        # - 3. Crop: rotated + perspective-straightened sheet so 8-handle crop box frames cleanly
        if active_panel in ("rotate", "deskew"):
            skip_warp = active_panel == "deskew"
            s3_disp, hit3 = self._run_stage3(
                s2_gray, state, use_cache=True, skip_perspective_warp=skip_warp
            )
            if skip_warp:
                s3_full, _ = self._run_stage3(
                    s2_gray, state, use_cache=True, skip_perspective_warp=False
                )
            else:
                s3_full = s3_disp
            _, ink_pct = self._run_cached_proxy_stage4_no_margins(s3_full, state)
            before_bgr = self._build_matching_before(
                self.proxy_bgr, state, active_panel, self.proxy_scale
            )
            return RenderResult(
                after_gray=s3_disp,
                before_bgr=before_bgr,
                histogram=hist,
                stage_cache_hits={"s1": hit1, "s2": hit2, "s3": hit3},
                ink_usage_pct=ink_pct,
            )

        s3_leaf, hit3 = self._run_stage3(
            s2_gray, state, use_cache=True, skip_perspective_warp=False
        )
        page = state.page
        has_strokes = bool(
            page.inpaint_strokes
            or page.ink_boost_strokes
            or (page.show_highlights and page.highlight_strokes)
        )
        if active_panel == "crop":
            if has_strokes:
                _, ink_pct = self._run_cached_proxy_stage4_no_margins(s3_leaf, state)
            else:
                est = self.estimate_crop_ink_usage(state)
                ink_pct = est if est is not None else 100
            before_bgr = self._build_matching_before(
                self.proxy_bgr, state, active_panel, self.proxy_scale
            )
            return RenderResult(
                after_gray=s3_leaf,
                before_bgr=before_bgr,
                histogram=hist,
                stage_cache_hits={"s1": hit1, "s2": hit2, "s3": hit3},
                ink_usage_pct=ink_pct,
            )

        restored_for_view, ink_pct = self._run_cached_proxy_stage4_no_margins(s3_leaf, state)
        final_leaf = apply_white_margins(restored_for_view, page.margin_px, self.proxy_scale)
        before_bgr = self._build_matching_before(
            self.proxy_bgr, state, active_panel, self.proxy_scale
        )
        return RenderResult(
            after_gray=final_leaf,
            before_bgr=before_bgr,
            histogram=hist,
            stage_cache_hits={"s1": hit1, "s2": hit2, "s3": hit3},
            ink_usage_pct=ink_pct,
        )

    def render_full_resolution_page(
        self,
        state: ProjectState,
        include_highlights: Optional[bool] = None,
    ) -> np.ndarray:
        """Evaluate the complete restoration pipeline on the full-resolution source scan."""
        if self.full_bgr is None:
            raise RuntimeError("No image loaded.")
        s1_gray, _, _ = self._run_stage1(self.full_bgr, state, use_cache=False)
        s2_gray, _ = self._run_stage2(s1_gray, state, use_cache=False)
        s3_leaf, _ = self._run_stage3(s2_gray, state, use_cache=False, skip_perspective_warp=False)
        return self._run_stage4(
            s3_leaf,
            state,
            scale_factor=1.0,
            apply_highlights=include_highlights,
        )

    def render_full_resolution_pages(
        self,
        state: ProjectState,
        include_highlights: Optional[bool] = None,
    ) -> List[Tuple[str, np.ndarray]]:
        """Return full-resolution restored page list for Print & Preview."""
        return [
            (
                "Document",
                self.render_full_resolution_page(state, include_highlights=include_highlights),
            )
        ]

    def render_full_resolution_print_pair(
        self,
        state: ProjectState,
    ) -> Tuple[List[Tuple[str, np.ndarray]], Optional[List[Tuple[str, np.ndarray]]]]:
        """Render full-resolution Print & Preview pages in a single upstream pass (with & without highlights)."""
        if self.full_bgr is None:
            raise RuntimeError("No image loaded.")
        page = state.page
        if not page.highlight_strokes:
            return self.render_full_resolution_pages(state), None

        s1_gray, _, _ = self._run_stage1(self.full_bgr, state, use_cache=False)
        s2_gray, _ = self._run_stage2(s1_gray, state, use_cache=False)
        s3_leaf, _ = self._run_stage3(s2_gray, state, use_cache=False, skip_perspective_warp=False)
        base_gray, r_scale = self._run_stage4_base(s3_leaf, page)
        hl_img = apply_highlight_strokes(
            base_gray, project_strokes_to_crop(page.highlight_strokes, page.crop_box, r_scale)
        )
        with_hl = apply_white_margins(hl_img, page.margin_px, 1.0)
        no_hl = apply_white_margins(base_gray, page.margin_px, 1.0)
        return [("Document", with_hl)], [("Document", no_hl)]

    def export_document(
        self,
        state: ProjectState,
        output_dir: str | Path,
        base_stem: Optional[str] = None,
        preset_key: str = "archival",
        include_highlights: Optional[bool] = None,
    ) -> List[Path]:
        """Export full-resolution or sharing-scaled restored page using the selected quality preset."""
        if self.full_bgr is None:
            raise RuntimeError("No source image loaded for export.")

        preset = EXPORT_PRESETS.get(preset_key, EXPORT_PRESETS["archival"])
        fmt = str(preset["format"])
        ext = str(preset["ext"])
        dpi_val = int(preset["dpi"])
        scale = float(preset["scale"])
        quality = int(preset["quality"])

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = (base_stem or Path(state.source_file).stem or "kempisink_export").strip() or "kempisink_export"

        final_img = self.render_full_resolution_page(state, include_highlights=include_highlights)
        if scale < 0.999:
            h, w = final_img.shape[:2]
            new_w = max(16, int(round(w * scale)))
            new_h = max(16, int(round(h * scale)))
            final_img = cv2.resize(final_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        out_path = out_dir / f"{stem}_restored.{ext}"
        if final_img.ndim == 3:
            rgb = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb, mode="RGB")
        else:
            pil_img = Image.fromarray(final_img, mode="L")
        if fmt == "PNG":
            pil_img.save(str(out_path), format="PNG", dpi=(dpi_val, dpi_val), optimize=True)
        else:
            pil_img.save(
                str(out_path),
                format="JPEG",
                dpi=(dpi_val, dpi_val),
                quality=quality,
                subsampling=0 if dpi_val >= 300 else 2,
                optimize=True,
            )
        return [out_path]
